"""Autonomous Active Sparse Force-Spectroscopy Agent steering official DTMicroscope AFM_Microscope."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from . import FeatureCube, ForceVolumeCube, SegmentationResult
from .dt_twin import ForceSpec_DigitalTwin
from .segment import _robust_standardize, segment_force_volume


def _reconstruct_map_from_sparse_samples(
    H: int,
    W: int,
    coords: np.ndarray,         # (M, 2) int (y, x)
    Z_samples: np.ndarray,      # (M, D) standardized features at sampled pixels
    K: int,
    gmm_fit_samples: np.ndarray | None = None,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct full (H, W) phase map, probabilities, and boundary entropy from M sparse force curves.

    To avoid active-sampling selection bias (over-representing boundary/interphase points in GMM fitting),
    the GMM is fitted on unbiased/interior anchor samples (`gmm_fit_samples` when provided) and evaluated
    on all M acquired curves for high-resolution KDTree spatial boundary reconstruction.
    """
    fit_X = gmm_fit_samples if gmm_fit_samples is not None else Z_samples
    gmm = GaussianMixture(
        n_components=K,
        covariance_type="full",
        reg_covar=2e-3,
        n_init=3,
        random_state=random_state,
    )
    gmm.fit(fit_X)
    sample_probs = gmm.predict_proba(Z_samples)  # (M, K)

    # Spatial inverse-distance-weighted interpolation of soft phase probabilities (k=4 nearest curves)
    yy, xx = np.mgrid[0:H, 0:W]
    grid_pts = np.column_stack([yy.ravel(), xx.ravel()]).astype(np.float64)
    tree = cKDTree(coords.astype(np.float64))
    k_nn = min(4, len(coords))
    dists, idxs = tree.query(grid_pts, k=k_nn)
    if k_nn == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    w = 1.0 / (dists ** 2 + 0.15)
    w /= np.sum(w, axis=1, keepdims=True)
    probs_flat = np.einsum("ij,ijk->ik", w, sample_probs[idxs])  # (H*W, K)
    probs = probs_flat.reshape(H, W, K)
    labels = np.argmax(probs, axis=-1).astype(int)

    if K > 1:
        ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1) / np.log(K)
    else:
        ent = np.zeros((H, W), dtype=np.float64)
    min_dist_map = dists[:, 0].reshape(H, W)
    return labels, ent, min_dist_map


def run_active_force_mapping_benchmark(
    cube: ForceVolumeCube,
    feat: FeatureCube,
    ref_res: SegmentationResult | None = None,
    init_frac: float = 0.03,
    max_frac: float = 0.16,
    batch_size: int = 40,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare Autonomous Boundary-Entropy Active Force-Mapping vs. Random and Uniform baselines on DTMicroscope."""
    if ref_res is None:
        ref_res = segment_force_volume(cube, feat)
    ref_labels = ref_res.labels
    K = max(1, ref_res.estimated_k)
    H, W, D = feat.feature_stack.shape
    N_total = H * W

    # Pre-standardize feature tensor for clean GMM updates
    Z_all, _, _ = _robust_standardize(feat.feature_stack.reshape(-1, D))
    Z_map = Z_all.reshape(H, W, D)

    n_init = max(24, int(round(init_frac * N_total)))
    n_max = max(n_init + batch_size, int(round(max_frac * N_total)))

    # Initial coarse uniform grid seed (shared by Active agent)
    side = max(4, int(np.sqrt(n_init)))
    ys = np.linspace(1, H - 2, side, dtype=int)
    xs = np.linspace(1, W - 2, side, dtype=int)
    seed_coords = [(int(y), int(x)) for y in ys for x in xs]

    twin = ForceSpec_DigitalTwin(cube, feat, curve_time_ms=25.0)
    visited = np.zeros((H, W), dtype=bool)
    sampled_list: List[Tuple[int, int]] = []
    for y, x in seed_coords:
        if not visited[y, x]:
            twin.acquire_point_spectrum(y, x)
            visited[y, x] = True
            sampled_list.append((y, x))

    n_seed_anchors = len(sampled_list)
    rng = np.random.default_rng(seed)
    history: List[Dict[str, Any]] = []
    active_labels = np.zeros((H, W), dtype=int)
    active_ent = np.zeros((H, W), dtype=np.float64)

    while len(sampled_list) <= n_max:
        coords_arr = np.array(sampled_list, dtype=int)
        Z_samp = Z_map[coords_arr[:, 0], coords_arr[:, 1]]
        # Fit GMM on the unbiased initial uniform seed anchors so boundary oversampling never biases the GMM!
        Z_anchors = Z_samp[:n_seed_anchors]
        active_labels, active_ent, dist_map = _reconstruct_map_from_sparse_samples(
            H, W, coords_arr, Z_samp, K, gmm_fit_samples=Z_anchors, random_state=seed
        )
        ari_active = float(adjusted_rand_score(ref_labels.ravel(), active_labels.ravel()))

        # Baseline 1: Random sampling with identical curve count M
        M = len(sampled_list)
        rand_flat = rng.choice(N_total, size=M, replace=False)
        rand_coords = np.column_stack(np.unravel_index(rand_flat, (H, W)))
        rand_labels, _, _ = _reconstruct_map_from_sparse_samples(
            H, W, rand_coords, Z_map[rand_coords[:, 0], rand_coords[:, 1]], K, random_state=seed
        )
        ari_random = float(adjusted_rand_score(ref_labels.ravel(), rand_labels.ravel()))

        # Baseline 2: Uniform grid with ~M curves
        u_side = max(4, int(round(np.sqrt(M))))
        u_ys = np.linspace(0, H - 1, u_side, dtype=int)
        u_xs = np.linspace(0, W - 1, u_side, dtype=int)
        u_coords = np.array([(int(y), int(x)) for y in u_ys for x in u_xs], dtype=int)
        u_labels, _, _ = _reconstruct_map_from_sparse_samples(
            H, W, u_coords, Z_map[u_coords[:, 0], u_coords[:, 1]], K, random_state=seed
        )
        ari_uniform = float(adjusted_rand_score(ref_labels.ravel(), u_labels.ravel()))

        history.append(
            {
                "n_curves": M,
                "frac_pct": round(100.0 * M / float(N_total), 2),
                "time_s": round(twin.total_acq_time_s, 2),
                "full_grid_time_s": round(N_total * twin.curve_time_ms * 1e-3, 2),
                "time_saved_pct": round(100.0 * (1.0 - M / float(N_total)), 2),
                "ARI_active": round(ari_active, 4),
                "ARI_uniform": round(ari_uniform, 4),
                "ARI_random": round(ari_random, 4),
            }
        )

        if M >= n_max:
            break

        # Acquisition function: 0.65 * boundary entropy + 0.35 * normalized distance-to-nearest-sample
        d_norm = dist_map / (float(np.max(dist_map)) + 1e-9)
        acq = 0.65 * active_ent + 0.35 * d_norm
        acq[visited] = -1.0

        # Pick batch_size spatially diverse top-acquisition points via greedy local suppression
        n_pick = min(batch_size, n_max - M)
        for _ in range(n_pick):
            flat_best = int(np.argmax(acq))
            if acq.ravel()[flat_best] <= -0.5:
                break
            by, bx = divmod(flat_best, W)
            twin.acquire_point_spectrum(by, bx)
            visited[by, bx] = True
            sampled_list.append((by, bx))
            # Suppress 3x3 neighborhood so batch points spread across boundaries
            y0, y1 = max(0, by - 1), min(H, by + 2)
            x0, x1 = max(0, bx - 1), min(W, bx + 2)
            acq[y0:y1, x0:x1] = -1.0

    return {
        "dataset": cube.name,
        "K": K,
        "grid_shape": [H, W],
        "history": history,
        "final_active_labels": active_labels,
        "final_entropy": active_ent,
        "sampled_coords": np.array(sampled_list, dtype=int),
    }
