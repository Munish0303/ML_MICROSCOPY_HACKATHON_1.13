"""Ideas #5 & #6: Real-Time Line-by-Line Online Streaming Early-Stopping + 0D Persistent Homology (H0) Topology."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from .. import FeatureCube, ForceVolumeCube
from ..segment import (
    _destripe_and_detrend_scanlines,
    _min_pairwise_mahalanobis,
    _robust_standardize,
    compute_interior_mask,
)


def run_streaming_early_stopping(
    cube: ForceVolumeCube,
    feat: FeatureCube,
    ref_k: int = 2,
    row_step: int = 8,
    ci_tol_pct: float = 2.5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Simulate a live line-by-line AFM WaveMode scan (row 0 -> H-1) with Bayesian Early Stopping.

    Triggers early stop once estimated K has been stable for 3 consecutive windows AND the
    bootstrap 95% confidence interval half-width on phase area fraction drops below `ci_tol_pct`!
    """
    H, W, D = feat.feature_stack.shape
    Z_raw, _, _ = _robust_standardize(feat.feature_stack.reshape(-1, D))
    Z_clean = _destripe_and_detrend_scanlines(Z_raw.reshape(H, W, D), sigma_y=6.0)
    U_map = PCA(n_components=min(3, D), random_state=random_state).fit_transform(Z_clean.reshape(-1, D)).reshape(H, W, -1)
    int_map = compute_interior_mask(U_map, grad_percentile=65.0)

    rng = np.random.default_rng(random_state)
    history: List[Dict[str, Any]] = []
    stop_row = H
    stable_streak = 0
    prev_k = -1

    for r_end in range(max(16, row_step * 2), H + 1, row_step):
        U_so_far = U_map[:r_end].reshape(-1, U_map.shape[2])
        U_int_so_far = U_so_far[int_map[:r_end].ravel()]
        if len(U_int_so_far) < 30:
            U_int_so_far = U_so_far
        sub = U_int_so_far[rng.choice(len(U_int_so_far), size=min(2500, len(U_int_so_far)), replace=False)]

        # Fast online K=1 vs K=2..3 ICL check with interior masking
        g1 = GaussianMixture(n_components=1, covariance_type="full", reg_covar=2e-3, random_state=random_state).fit(sub)
        icl1 = float(g1.bic(sub))
        best_k = 1
        best_gmm = g1
        best_icl = icl1
        for k in range(2, 4):
            gk = GaussianMixture(n_components=k, covariance_type="full", reg_covar=2e-3, n_init=2, random_state=random_state).fit(sub)
            pk = gk.predict_proba(sub)
            iclk = float(gk.bic(sub)) + 2.0 * float(-np.sum(pk * np.log(np.clip(pk, 1e-12, 1.0))))
            maha = _min_pairwise_mahalanobis(gk.means_, gk.covariances_)
            req_maha = 3.2 if k == 2 else 4.2
            req_gain = 0.40 if k == 2 else 0.70
            if float(np.min(gk.weights_)) >= 0.04 and maha >= req_maha and (best_icl - iclk) / len(sub) >= req_gain:
                best_icl = iclk
                best_k = k
                best_gmm = gk

        # Estimate minority phase fraction + row-block bootstrap 95% CI half-width
        preds_map = best_gmm.predict(U_so_far).reshape(r_end, W)
        row_fracs = np.mean(preds_map == int(np.argmin(best_gmm.weights_)), axis=1) * 100.0
        mean_frac = float(np.mean(row_fracs))
        # Bootstrap across scanned lines (accounts for within-line spatial correlation!)
        boots = [float(np.mean(rng.choice(row_fracs, size=r_end, replace=True))) for _ in range(80)]
        ci_half = float(0.5 * (np.percentile(boots, 97.5) - np.percentile(boots, 2.5)))

        if best_k == prev_k and best_k >= 1:
            stable_streak += 1
        else:
            stable_streak = 1
        prev_k = best_k

        triggered = (stop_row == H) and (stable_streak >= 3) and (ci_half <= ci_tol_pct) and (r_end >= H // 4)
        if triggered:
            stop_row = r_end

        history.append(
            {
                "rows_scanned": int(r_end),
                "scan_progress_pct": round(100.0 * r_end / float(H), 1),
                "estimated_k": int(best_k),
                "minority_phase_pct": round(mean_frac, 2),
                "ci95_half_width_pct": round(ci_half, 2),
                "early_stop_triggered": bool(triggered),
            }
        )

    time_saved_pct = round(100.0 * (1.0 - stop_row / float(H)), 1)
    return {
        "dataset": cube.name,
        "total_rows": int(H),
        "early_stop_row": int(stop_row),
        "scan_time_saved_pct": time_saved_pct,
        "final_k": history[-1]["estimated_k"] if history else ref_k,
        "stop_k": next((h["estimated_k"] for h in history if h["rows_scanned"] == stop_row), ref_k),
        "history": history,
    }


def estimate_k_persistent_homology(
    feat: FeatureCube,
    n_landmarks: int = 120,
    k_max: int = 6,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Coordinate-free 0D Persistent Homology (H0 Minimum Spanning Tree Persistence Gap) for unknown-K estimation.

    Works on arbitrary non-Gaussian / curved viscoelastic manifolds:
    - Computes the exact 0D persistence diagram (death times = MST edge lengths of high-SNR landmarks).
    - Long-lived H0 bars standing above the persistence noise gap count the exact number of topological
      connected components K_topo (1 infinite bar + number of significant finite persistence jumps).
    """
    # Density-filtered landmark compression: drop sparse outlier-spike landmarks (< 1.5% pixel support)
    # so single-pixel noise bridges cannot create spurious long H0 bars!
    H, W, D = feat.feature_stack.shape
    Z_raw, _, _ = _robust_standardize(feat.feature_stack.reshape(-1, D))
    Z_clean = _destripe_and_detrend_scanlines(Z_raw.reshape(H, W, D), sigma_y=6.0)
    U = PCA(n_components=min(4, D), random_state=random_state).fit_transform(Z_clean.reshape(-1, D))
    int_mask = compute_interior_mask(U.reshape(H, W, -1), grad_percentile=65.0)
    U_int = U[int_mask.ravel()]

    n_lm = min(n_landmarks, max(16, len(U_int) // 20))
    km = MiniBatchKMeans(n_clusters=n_lm, random_state=random_state, batch_size=2048, n_init=3).fit(U_int)
    counts = np.bincount(km.labels_, minlength=n_lm)
    min_support = max(5, int(0.015 * len(U_int)))
    keep_lm = counts >= min_support
    centers = km.cluster_centers_[keep_lm] if np.sum(keep_lm) >= 6 else km.cluster_centers_

    # Exact 0D Persistent Homology death times == sorted edge weights of the Euclidean Minimum Spanning Tree!
    dist_mat = squareform(pdist(centers, metric="euclidean"))
    mst = minimum_spanning_tree(dist_mat).toarray()
    death_times = np.sort(mst[mst > 0])[::-1]  # longest bars first

    noise_floor = float(np.median(death_times[min(k_max, len(death_times) // 4) :])) + 1e-6
    ratios = death_times[:k_max] / noise_floor

    # Significant topological gaps: edges >= 2.6x the density-filtered intra-cluster MST noise floor!
    n_splits = int(np.sum(ratios >= 2.6))
    k_topo = int(np.clip(1 + n_splits, 1, k_max))

    return {
        "k_topological_H0": k_topo,
        "n_landmarks": int(len(centers)),
        "mst_noise_floor": round(noise_floor, 4),
        "top_death_times": [round(float(x), 4) for x in death_times[:k_max]],
        "persistence_ratios": [round(float(x), 2) for x in ratios],
    }
