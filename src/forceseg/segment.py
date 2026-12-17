"""Boundary-eroded unknown-K force-spectroscopy segmentation, Spatial Potts-MRF, and artifact-aware K_physical."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, sobel, uniform_filter
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

from . import FeatureCube, ForceVolumeCube, SegmentationResult
from .features import compute_tabor_parameter


def _robust_standardize(X: np.ndarray, clip_z: float = 5.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize features using median and IQR (robust to outlier spikes), then clip extremes."""
    med = np.nanmedian(X, axis=0)
    q75 = np.nanpercentile(X, 75, axis=0)
    q25 = np.nanpercentile(X, 25, axis=0)
    iqr = (q75 - q25) / 1.349
    std_fallback = np.nanstd(X, axis=0)
    scale = np.where(iqr > 1e-9, iqr, np.where(std_fallback > 1e-9, std_fallback, 1.0))
    Z = (X - med) / scale
    Z = np.nan_to_num(Z, nan=0.0, posinf=clip_z, neginf=-clip_z)
    Z = np.clip(Z, -clip_z, clip_z)
    return Z, med, scale


def _min_pairwise_mahalanobis(means: np.ndarray, covs: np.ndarray) -> float:
    """Compute minimum scale-invariant Mahalanobis distance between any two GMM components."""
    K, D = means.shape
    if K <= 1:
        return float("inf")
    min_d = float("inf")
    eye = np.eye(D) * 1e-4
    for i in range(K):
        for j in range(i + 1, K):
            diff = means[i] - means[j]
            cov_pool = 0.5 * (covs[i] + covs[j]) + eye
            try:
                inv_cov = np.linalg.inv(cov_pool)
                d = float(np.sqrt(max(0.0, diff @ inv_cov @ diff)))
            except np.linalg.LinAlgError:
                d = float(np.linalg.norm(diff))
            if d < min_d:
                min_d = d
    return min_d


def _destripe_and_detrend_scanlines(Z_map: np.ndarray, sigma_y: float = 6.0) -> np.ndarray:
    """Remove high-frequency horizontal AFM scan-line streaks while preserving 2D domain geometry."""
    H, W, D = Z_map.shape
    if H < 16:
        return Z_map
    out = Z_map.copy()
    for d in range(D):
        ch = out[:, :, d]
        row_med = np.median(ch, axis=1)
        smooth_row = gaussian_filter1d(row_med, sigma=sigma_y, mode="nearest")
        streak = row_med - smooth_row
        out[:, :, d] = ch - streak[:, None]
    return out


def compute_interior_mask(
    Z_map: np.ndarray,
    grad_percentile: float = 65.0,
) -> np.ndarray:
    """Identify locally homogeneous domain interiors, excluding blurred interphases while preserving small droplets."""
    H, W, D = Z_map.shape
    grad_sq = np.zeros((H, W), dtype=np.float64)
    local_var = np.zeros((H, W), dtype=np.float64)
    for d in range(D):
        sm = gaussian_filter(Z_map[:, :, d], sigma=0.8)
        gx = sobel(sm, axis=1)
        gy = sobel(sm, axis=0)
        grad_sq += gx ** 2 + gy ** 2
        # Local 3x3 variance catches interphase transition pixels without erasing 4-6 px droplets!
        m1 = uniform_filter(sm, size=3, mode="nearest")
        m2 = uniform_filter(sm ** 2, size=3, mode="nearest")
        local_var += np.maximum(0.0, m2 - m1 ** 2)

    edge_score = np.sqrt(grad_sq / max(D, 1)) + 1.5 * np.sqrt(local_var / max(D, 1))
    thresh = float(np.percentile(edge_score, grad_percentile))
    mask = edge_score <= thresh
    return mask


def _spatial_potts_mrf_refine(
    log_prob: np.ndarray,
    beta: float = 1.25,
    n_iters: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Iteratively refine per-pixel phase posteriors using a 2D Potts Markov Random Field."""
    H, W, K = log_prob.shape
    if K == 1:
        return np.zeros((H, W), dtype=int), np.ones((H, W, 1), dtype=np.float64)

    lp = log_prob - np.max(log_prob, axis=-1, keepdims=True)
    probs = np.exp(lp)
    probs /= np.sum(probs, axis=-1, keepdims=True)

    for _ in range(n_iters):
        neigh = np.empty_like(probs)
        for k in range(K):
            avg3 = uniform_filter(probs[:, :, k], size=3, mode="nearest")
            neigh[:, :, k] = np.clip((9.0 * avg3 - probs[:, :, k]) / 8.0, 0.0, 1.0)
        updated_lp = log_prob + beta * (8.0 * neigh)
        updated_lp -= np.max(updated_lp, axis=-1, keepdims=True)
        probs = np.exp(updated_lp)
        probs /= np.sum(probs, axis=-1, keepdims=True)

    labels = np.argmax(probs, axis=-1).astype(int)
    return labels, probs


def _check_artifact_guards(
    labels: np.ndarray,
    topo_nm: np.ndarray,
    K: int,
) -> List[Dict[str, Any]]:
    """Audit segmented phases for mid-scan tip contamination (horizontal banding) & slope crosstalk."""
    flags: List[Dict[str, Any]] = []
    H, W = labels.shape
    if K <= 1:
        return flags

    row_coords = np.linspace(0.0, 1.0, H)
    for k in range(K):
        mask_k = (labels == k).astype(np.float64)
        area_frac = float(np.mean(mask_k))
        if area_frac < 0.01:
            continue
        row_frac = np.mean(mask_k, axis=1)
        corr = float(np.abs(np.corrcoef(row_coords, row_frac)[0, 1])) if np.std(row_frac) > 1e-6 else 0.0
        total_var = float(np.var(row_frac)) + 1e-9
        best_r2 = 0.0
        best_row = -1
        for r in range(max(4, H // 10), min(H - 4, 9 * H // 10)):
            m1 = float(np.mean(row_frac[:r]))
            m2 = float(np.mean(row_frac[r:]))
            pred = np.where(np.arange(H) < r, m1, m2)
            r2 = 1.0 - float(np.mean((row_frac - pred) ** 2)) / total_var
            if r2 > best_r2:
                best_r2 = r2
                best_row = r
        if best_r2 > 0.88 and float(np.ptp(row_frac)) > 0.75:
            flags.append(
                {
                    "code": "TIP_JUMP_BANDING_WARNING",
                    "phase_id": int(k),
                    "severity": "HIGH",
                    "split_row": int(best_row),
                    "step_r2": round(best_r2, 3),
                    "row_corr": round(corr, 3),
                    "message": (
                        f"Phase {k} shows an abrupt horizontal step-change near row {best_row}/{H} "
                        f"(step R^2={best_r2:.2f}), consistent with mid-scan tip contamination/blunting "
                        f"rather than a distinct bulk polymer phase."
                    ),
                }
            )

    sm_topo = gaussian_filter(topo_nm, sigma=1.0)
    slope = np.hypot(sobel(sm_topo, axis=1), sobel(sm_topo, axis=0))
    med_slope = float(np.median(slope)) + 1e-9
    for k in range(K):
        mask_k = labels == k
        if np.sum(mask_k) < 15:
            continue
        slope_ratio = float(np.median(slope[mask_k])) / med_slope
        if slope_ratio > 2.4:
            flags.append(
                {
                    "code": "TOPO_SLOPE_CROSSTALK_WARNING",
                    "phase_id": int(k),
                    "severity": "MEDIUM",
                    "slope_ratio": round(slope_ratio, 2),
                    "message": (
                        f"Phase {k} is heavily concentrated on steep topographic edges "
                        f"(median slope {slope_ratio:.2f}x background), suggesting possible edge/tip-convolution artifact."
                    ),
                }
            )

    return flags


def _merge_tip_jump_phases(
    labels: np.ndarray,
    probs: np.ndarray,
    U_sub: np.ndarray,
    flags: List[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, int, List[str]]:
    """If two phases are split purely by a mid-scan horizontal tip-jump, merge the drifted pair into one physical phase."""
    H, W, K = probs.shape
    tip_flags = [f for f in flags if f["code"] == "TIP_JUMP_BANDING_WARNING"]
    if K <= 1 or len(tip_flags) < 2:
        return labels, probs, K, []

    # Group tip-jump flagged phases that share a similar split_row (within 15% of H): they are top/bottom halves of one material!
    merge_notes: List[str] = []
    parent = list(range(K))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Compute phase centroids in U_sub
    U_map = U_sub.reshape(H, W, -1)
    centroids = {}
    for k in range(K):
        mk = labels == k
        if np.any(mk):
            centroids[k] = np.mean(U_map[mk], axis=0)

    # Pair tip-jump phases that jump at the same scan row
    for i in range(len(tip_flags)):
        for j in range(i + 1, len(tip_flags)):
            fi, fj = tip_flags[i], tip_flags[j]
            pi, pj = int(fi["phase_id"]), int(fj["phase_id"])
            if abs(int(fi["split_row"]) - int(fj["split_row"])) <= max(8, int(0.18 * H)):
                ri, rj = find(pi), find(pj)
                if ri != rj:
                    parent[rj] = ri
                    merge_notes.append(
                        f"Merged raw phases {pi} & {pj} (shared horizontal tip-jump near row {fi['split_row']}/{H})"
                    )

    unique_roots = sorted(set(find(k) for k in range(K)))
    K_phys = len(unique_roots)
    if K_phys == K:
        return labels, probs, K, []

    root_to_new = {r: idx for idx, r in enumerate(unique_roots)}
    new_probs = np.zeros((H, W, K_phys), dtype=np.float64)
    for k in range(K):
        nk = root_to_new[find(k)]
        new_probs[:, :, nk] += probs[:, :, k]
    new_probs /= np.sum(new_probs, axis=-1, keepdims=True)
    new_labels = np.argmax(new_probs, axis=-1).astype(int)
    return new_labels, new_probs, K_phys, merge_notes


def compute_trace_retrace_agreement(
    res_fwd: SegmentationResult,
    res_bwd: SegmentationResult,
) -> Dict[str, Any]:
    """Zero-ground-truth self-validation comparing independent Forward vs. Backward force-volume segmentations."""
    l_f = res_fwd.labels
    l_b = res_bwd.labels
    # Nanosurf Backward scan may be stored left-to-right or flipped; check both orientations and pick physical alignment
    ari_direct = float(adjusted_rand_score(l_f.ravel(), l_b.ravel()))
    ari_flipped = float(adjusted_rand_score(l_f.ravel(), np.fliplr(l_b).ravel()))
    if ari_flipped > ari_direct:
        l_b_aligned = np.fliplr(l_b)
        ari = ari_flipped
        orientation = "horizontal_flip_aligned"
    else:
        l_b_aligned = l_b
        ari = ari_direct
        orientation = "direct_aligned"

    if res_fwd.estimated_k == 1 and res_bwd.estimated_k == 1:
        ari = 1.0
        disagree_frac = 0.0
    else:
        # Labels are sorted monotonically by modulus, so direct pixelwise equality is physically meaningful
        disagree_frac = float(np.mean(l_f != l_b_aligned))

    return {
        "k_forward": int(res_fwd.estimated_k),
        "k_backward": int(res_bwd.estimated_k),
        "k_consistent": bool(res_fwd.estimated_k == res_bwd.estimated_k),
        "trace_retrace_ARI": round(ari, 4),
        "pixel_disagreement_pct": round(100.0 * disagree_frac, 2),
        "alignment": orientation,
    }


def segment_force_volume(
    cube: ForceVolumeCube,
    feat: FeatureCube,
    k_max: int = 6,
    min_area_frac: float = 0.018,
    min_mahalanobis_sep: float = 3.25,
    min_silhouette_multiphase: float = 0.38,
    potts_beta: float = 1.25,
    merge_tip_jumps: bool = True,
    random_state: int = 42,
) -> SegmentationResult:
    """Estimate unknown material count K and segment a ForceVolumeCube with uncertainty & artifact guards."""
    H, W, D = feat.feature_stack.shape
    X_flat = feat.feature_stack.reshape(-1, D)
    Z_flat_raw, _, _ = _robust_standardize(X_flat, clip_z=5.0)
    Z_map_clean = _destripe_and_detrend_scanlines(Z_flat_raw.reshape(H, W, D), sigma_y=6.0)
    Z_flat = Z_map_clean.reshape(-1, D)

    # Orthogonal PCA subspace (retain 2..4 leading axes explaining >= 90% variance)
    pca = PCA(n_components=min(D, 4), random_state=random_state)
    U_flat = pca.fit_transform(Z_flat)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_keep = int(np.searchsorted(cum_var, 0.90) + 1)
    n_keep = max(2, min(n_keep, U_flat.shape[1]))
    U_sub = U_flat[:, :n_keep]
    U_map = U_sub.reshape(H, W, n_keep)

    # 1. Local-homogeneity interior mask (excludes blurred interphases while preserving small crisp droplets!)
    interior_mask = compute_interior_mask(U_map, grad_percentile=62.0)
    U_int = U_sub[interior_mask.ravel()]

    rng = np.random.default_rng(random_state)
    max_fit_n = min(5000, U_int.shape[0])
    if U_int.shape[0] > max_fit_n:
        idx_fit = rng.choice(U_int.shape[0], size=max_fit_n, replace=False)
        U_fit = U_int[idx_fit]
    else:
        U_fit = U_int

    # 2. Evaluate K = 1 .. k_max with scale-invariant Mahalanobis separation + BIC + ICL + Silhouette
    k_scores: Dict[int, Dict[str, Any]] = {}
    gmms: Dict[int, GaussianMixture] = {}
    valid_ks: List[int] = [1]

    for k in range(1, k_max + 1):
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=1e-3,
            n_init=3,
            max_iter=250,
            random_state=random_state,
        )
        gmm.fit(U_fit)
        gmms[k] = gmm

        bic = float(gmm.bic(U_fit))
        probs_fit = gmm.predict_proba(U_fit)
        entropy_sum = float(-np.sum(probs_fit * np.log(np.clip(probs_fit, 1e-12, 1.0))))
        icl = bic + 2.0 * entropy_sum

        min_w = float(np.min(gmm.weights_))
        if k > 1:
            min_maha = _min_pairwise_mahalanobis(gmm.means_, gmm.covariances_)
            s_n = min(2000, U_fit.shape[0])
            preds_fit = np.argmax(probs_fit[:s_n], axis=1)
            sil = float(silhouette_score(U_fit[:s_n], preds_fit)) if len(np.unique(preds_fit)) > 1 else 0.0
        else:
            min_maha = float("inf")
            sil = 0.0

        # For minority-droplet scans (e.g. 3% PS droplets in 97% LDPE matrix), Mahalanobis separation is huge (>4.5)
        # even when global silhouette is slightly moderated by class imbalance — allow strong Mahalanobis override!
        sil_ok = (sil >= min_silhouette_multiphase) or (min_maha >= 5.0 and sil >= 0.30)
        eff_maha_req = min_mahalanobis_sep if k <= 2 else max(min_mahalanobis_sep, 3.6)
        eff_area_req = min_area_frac if k <= 2 else max(min_area_frac, 0.035)
        is_valid = (k == 1) or (min_w >= eff_area_req and min_maha >= eff_maha_req and sil_ok)
        if is_valid and k > 1:
            valid_ks.append(k)

        k_scores[k] = {
            "bic": bic,
            "icl": icl,
            "silhouette": sil,
            "min_weight": min_w,
            "min_mahalanobis": float(min_maha if np.isfinite(min_maha) else 0.0),
            "physically_valid": bool(is_valid),
        }

    N_fit = float(U_fit.shape[0])
    k_bic = 1
    best_bic = k_scores[1]["bic"]
    for k in valid_ks[1:]:
        if (best_bic - k_scores[k]["bic"]) / N_fit >= 0.45:
            best_bic = k_scores[k]["bic"]
            k_bic = k

    k_icl = 1
    best_icl = k_scores[1]["icl"]
    for k in valid_ks[1:]:
        if (best_icl - k_scores[k]["icl"]) / N_fit >= 0.40:
            best_icl = k_scores[k]["icl"]
            k_icl = k

    dpgmm = BayesianGaussianMixture(
        n_components=k_max,
        covariance_type="full",
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=0.04,
        reg_covar=2e-3,
        max_iter=250,
        random_state=random_state,
    )
    dpgmm.fit(U_fit)
    active_idx = np.where(dpgmm.weights_ >= max(min_area_frac, 0.025))[0]
    kept: List[int] = []
    eye = np.eye(n_keep) * 1e-4
    for idx in active_idx[np.argsort(-dpgmm.weights_[active_idx])]:
        distinct = True
        for prev in kept:
            diff = dpgmm.means_[idx] - dpgmm.means_[prev]
            cov_p = 0.5 * (dpgmm.covariances_[idx] + dpgmm.covariances_[prev]) + eye
            d_m = float(np.sqrt(max(0.0, diff @ np.linalg.inv(cov_p) @ diff)))
            if d_m < min_mahalanobis_sep:
                distinct = False
                break
        if distinct:
            kept.append(int(idx))
    k_dpgmm = max(1, len(kept))
    if k_dpgmm > 1 and not k_scores.get(k_dpgmm, {}).get("physically_valid", False):
        k_dpgmm = max([vk for vk in valid_ks if vk <= k_dpgmm] or [1])

    votes = [k_bic, k_icl, k_dpgmm]
    k_raw = int(np.median(votes))
    if k_raw not in valid_ks:
        k_raw = max([vk for vk in valid_ks if vk <= k_raw] or [1])

    # 3. Full-map posterior prediction + Spatial Potts-MRF refinement
    best_gmm = gmms[k_raw]
    log_prob_map = best_gmm._estimate_weighted_log_prob(U_sub).reshape(H, W, k_raw)
    labels_raw, probs_raw = _spatial_potts_mrf_refine(log_prob_map, beta=potts_beta, n_iters=4)

    # 4. Artifact guards + optional tip-jump phase merging -> K_physical
    artifact_flags = _check_artifact_guards(labels_raw, cube.topography_nm, k_raw)
    merge_notes: List[str] = []
    if merge_tip_jumps and k_raw > 1:
        labels_phys, probs_phys, k_phys, merge_notes = _merge_tip_jump_phases(
            labels_raw, probs_raw, U_sub, artifact_flags
        )
    else:
        labels_phys, probs_phys, k_phys = labels_raw, probs_raw, k_raw

    # 5. Sort phase IDs monotonically by ascending median DMT modulus (0 = softest, K-1 = stiffest)
    mod_map = feat.maps["modulus_dmt_gpa"]
    phase_medians = [
        (float(np.median(mod_map[labels_phys == k])) if np.any(labels_phys == k) else 0.0, k)
        for k in range(k_phys)
    ]
    order = [old_k for _, old_k in sorted(phase_medians)]
    remap = {old_k: new_k for new_k, old_k in enumerate(order)}
    labels = np.vectorize(remap.get)(labels_phys).astype(int)
    probs = probs_phys[:, :, order]

    # 6. Normalized Shannon entropy map + interphase mask
    if k_phys > 1:
        raw_ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1)
        entropy_map = np.clip(raw_ent / np.log(k_phys), 0.0, 1.0)
    else:
        entropy_map = np.zeros((H, W), dtype=np.float64)
    interphase_mask = entropy_map > 0.45

    # 7. Per-phase nanomechanical summary + Tabor parameter audit
    phase_stats: List[Dict[str, Any]] = []
    for k in range(k_phys):
        mk = labels == k
        n_pix = int(np.sum(mk))
        if n_pix == 0:
            continue
        med_e_dmt = float(np.median(feat.maps["modulus_dmt_gpa"][mk]))
        iqr_e_dmt = float(
            np.percentile(feat.maps["modulus_dmt_gpa"][mk], 75)
            - np.percentile(feat.maps["modulus_dmt_gpa"][mk], 25)
        )
        med_e_jkr = float(np.median(feat.maps["modulus_jkr_gpa"][mk]))
        med_adh = float(np.median(feat.maps["adhesion_nN"][mk]))
        iqr_adh = float(
            np.percentile(feat.maps["adhesion_nN"][mk], 75)
            - np.percentile(feat.maps["adhesion_nN"][mk], 25)
        )
        med_diss = float(np.median(feat.maps["dissipation_aJ"][mk]))
        med_ind = float(np.median(feat.maps["indentation_nm"][mk]))
        med_topo = float(np.median(feat.maps["topography_nm"][mk]))
        med_ent = float(np.median(entropy_map[mk]))
        tabor = compute_tabor_parameter(med_e_dmt, med_adh, tip_radius_nm=cube.tip_radius_nm)
        phase_stats.append(
            {
                "phase_id": int(k),
                "n_pixels": n_pix,
                "area_pct": round(100.0 * n_pix / float(H * W), 2),
                "modulus_dmt_gpa_median": round(med_e_dmt, 4),
                "modulus_dmt_gpa_iqr": round(iqr_e_dmt, 4),
                "modulus_jkr_gpa_median": round(med_e_jkr, 4),
                "adhesion_nN_median": round(med_adh, 3),
                "adhesion_nN_iqr": round(iqr_adh, 3),
                "dissipation_aJ_median": round(med_diss, 2),
                "indentation_nm_median": round(med_ind, 2),
                "topography_nm_median": round(med_topo, 2),
                "mean_entropy": round(med_ent, 4),
                "tabor_mu": round(float(tabor["tabor_mu"]), 3),
                "work_of_adhesion_mJ_m2": round(float(tabor["work_of_adhesion_mJ_m2"]), 2),
                "contact_regime": str(tabor["recommended_model"]),
            }
        )

    return SegmentationResult(
        dataset_name=cube.name,
        estimated_k=k_phys,
        estimated_k_raw=k_raw,
        k_votes={"bic": k_bic, "icl": k_icl, "dpgmm": k_dpgmm, "raw_consensus": k_raw, "k_physical": k_phys},
        k_scores=k_scores,
        labels=labels,
        probabilities=probs,
        entropy_map=entropy_map,
        interior_mask=interior_mask,
        interphase_mask=interphase_mask,
        phase_stats=phase_stats,
        artifact_flags=artifact_flags,
        diagnostics={
            "n_pca_dims_used": n_keep,
            "pca_cum_var": round(float(cum_var[n_keep - 1]), 4),
            "interior_fraction": round(float(np.mean(interior_mask)), 4),
            "interphase_fraction": round(float(np.mean(interphase_mask)), 4),
            "silhouette_at_k": round(float(k_scores[k_raw]["silhouette"]), 4),
            "min_mahalanobis_at_k": round(float(k_scores[k_raw]["min_mahalanobis"]), 3),
            "tip_jump_merge_notes": merge_notes,
        },
    )
