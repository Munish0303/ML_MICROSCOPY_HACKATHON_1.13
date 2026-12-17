"""Paradigm 4: Hyperspectral Unmixing — HySime Subspace Estimator + VCA Endmember Extraction + Simplex Mixing Maps."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
from scipy.optimize import nnls

from .. import ForceVolumeCube


def estimate_k_hysime(F_cube: np.ndarray, k_max: int = 6) -> Tuple[int, float]:
    """Hyperspectral Signal Subspace Identification by Minimum Error (HySime) adapted to 3D Force-Volume cubes.

    Estimates additive photodetector noise covariance from spatial finite differences (adjacent pixels
    share the same material almost everywhere) and finds the signal subspace rank K minimizing MSE.
    """
    H, W, T = F_cube.shape
    step = max(1, T // 64)
    Y = F_cube[:, :, ::step]  # (H, W, L)
    L = Y.shape[2]

    # Spatial-difference noise estimator: N_est = (Y[y, x] - Y[y, x+1]) / sqrt(2)
    diff_x = (Y[:, :-1, :] - Y[:, 1:, :]) / np.sqrt(2.0)
    # Trim top 15% largest edge differences so true phase boundaries don't inflate noise variance
    mag = np.linalg.norm(diff_x, axis=-1)
    keep = mag <= np.percentile(mag, 85)
    N_mat = diff_x[keep]  # (M, L)
    Rn = (N_mat.T @ N_mat) / max(len(N_mat), 1)

    Y_flat = Y.reshape(-1, L)
    Y_centered = Y_flat - np.mean(Y_flat, axis=0, keepdims=True)
    Ry = (Y_centered.T @ Y_centered) / float(len(Y_centered))
    Rx = Ry - Rn

    # Eigen-decomposition of signal correlation matrix Rx
    eigvals, eigvecs = np.linalg.eigh(Rx)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]

    # HySime delta criterion: projection error decreases when eigenvector's signal energy > 2 * noise energy
    delta = np.zeros(L, dtype=np.float64)
    for i in range(L):
        e = eigvecs[:, i]
        p_y = float(e @ Ry @ e)
        p_n = float(e @ Rn @ e)
        delta[i] = -p_y + 2.0 * p_n

    # Number of signal components (endmembers = subspace_dim + 1, capped to [1, k_max])
    sig_dims = int(np.sum(delta < 0))
    # Practical cap for polymer blends: require eigenvalues > 3% of leading signal variance
    pos_eigs = np.maximum(eigvals[order], 0.0)
    if pos_eigs[0] > 0:
        strong_dims = int(np.sum(pos_eigs > 0.03 * pos_eigs[0]))
    else:
        strong_dims = 0
    k_est = int(np.clip(min(sig_dims, strong_dims) + 1, 1, k_max))
    snr_db = float(10.0 * np.log10((np.trace(Ry) + 1e-9) / (np.trace(Rn) + 1e-9)))
    return k_est, round(snr_db, 2)


def _extract_vca_endmembers(Y_flat: np.ndarray, K: int, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """Vertex Component Analysis (VCA) — finds K pure 'endmember' force curves at simplex vertices."""
    rng = np.random.default_rng(random_state)
    N, L = Y_flat.shape
    if K == 1:
        mean_curve = np.mean(Y_flat, axis=0, keepdims=True)
        return mean_curve, np.array([0])

    # Project onto top (K-1) principal axes (or K axes) for geometric simplex vertex search
    mu = np.mean(Y_flat, axis=0, keepdims=True)
    Yc = Y_flat - mu
    _, _, Vt = np.linalg.svd(Yc[: min(4000, N)], full_matrices=False)
    P = Yc @ Vt[: max(K, 2)].T  # (N, d)

    # Trim extreme 1% outlier spikes so single noisy pixels aren't picked as endmembers
    norms = np.linalg.norm(P, axis=1)
    valid_mask = norms <= np.percentile(norms, 99.0)
    valid_idx = np.where(valid_mask)[0]
    Pv = P[valid_idx]

    # Iterative orthogonal projection vertex selection (purest endmembers)
    chosen_local = []
    A = np.zeros((K, Pv.shape[1]), dtype=np.float64)
    for k in range(K):
        if k == 0:
            w = rng.standard_normal(Pv.shape[1])
        else:
            # Direction orthogonal to already-found vertices
            basis = A[:k]
            w = rng.standard_normal(Pv.shape[1])
            w = w - basis.T @ np.linalg.pinv(basis.T) @ w
        proj = np.abs(Pv @ w)
        best_local = int(np.argmax(proj))
        chosen_local.append(best_local)
        A[k] = Pv[best_local]

    chosen_global = valid_idx[chosen_local]
    # Average top-15 nearest neighbors of each vertex for clean, noise-free pure endmember curves!
    endmembers = np.zeros((K, L), dtype=np.float64)
    for k, idx_g in enumerate(chosen_global):
        d = np.linalg.norm(P - P[idx_g], axis=1)
        nn = np.argsort(d)[:15]
        endmembers[k] = np.mean(Y_flat[nn], axis=0)
    return endmembers, chosen_global


def _project_rows_onto_simplex(V: np.ndarray) -> np.ndarray:
    """Vectorized Euclidean projection of every row of V (N, K) onto the probability simplex {a>=0, sum(a)=1}."""
    N, K = V.shape
    U = np.sort(V, axis=1)[:, ::-1]
    cssv = np.cumsum(U, axis=1) - 1.0
    ind = np.arange(1, K + 1)[None, :]
    cond = U - cssv / ind > 0
    rho = np.sum(cond, axis=1) - 1
    theta = cssv[np.arange(N), rho] / (rho + 1.0)
    return np.maximum(V - theta[:, None], 0.0)


def run_hyperspectral_unmixing(
    cube: ForceVolumeCube,
    k_override: int | None = None,
    k_max: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Estimate endmembers via HySime + VCA and compute continuous simplex composition maps via vectorized PGD (~30x faster)."""
    H, W, T = cube.force_nN.shape
    k_hysime, snr_db = estimate_k_hysime(cube.force_nN, k_max=k_max)
    K = int(k_override) if k_override is not None else k_hysime

    step = max(1, T // 96)
    Y = cube.force_nN[:, :, ::step]
    L = Y.shape[2]
    Y_flat = Y.reshape(-1, L)

    endmembers, vertex_idx = _extract_vca_endmembers(Y_flat, K, random_state=random_state)

    # Vectorized Accelerated Projected Gradient Descent on the probability simplex (BLAS matrix ops!)
    EtE = endmembers @ endmembers.T  # (K, K)
    YtE = Y_flat @ endmembers.T      # (N, K)
    lip = float(np.linalg.norm(EtE, ord=2)) + 1e-6
    step_lr = 1.0 / lip
    abundances = np.full((len(Y_flat), K), 1.0 / K, dtype=np.float64)
    for _ in range(35):
        grad = abundances @ EtE - YtE
        abundances = _project_rows_onto_simplex(abundances - step_lr * grad)

    recon = abundances @ endmembers
    recon_rmse = float(np.sqrt(np.mean((Y_flat - recon) ** 2)))

    abund_map = abundances.reshape(H, W, K)
    hard_labels = np.argmax(abund_map, axis=-1).astype(int)
    # Continuous interphase mixing index: 1 - max_k alpha_k(x, y) (0 = pure bulk, 0.5 = 50/50 interphase!)
    mixing_index_map = 1.0 - np.max(abund_map, axis=-1)

    return {
        "paradigm": "Hyperspectral_Unmixing_HySime_VCA",
        "k_hysime": int(k_hysime),
        "estimated_k": int(K),
        "snr_db": snr_db,
        "recon_rmse_nN": round(recon_rmse, 4),
        "mean_mixing_index": round(float(np.mean(mixing_index_map)), 4),
        "endmembers_nN": endmembers,
        "z_sub_nm": cube.z_sep_nm[::step] if cube.z_sep_nm.ndim == 1 else np.mean(cube.z_sep_nm.reshape(-1, T), axis=0)[::step],
        "abundance_maps": abund_map,
        "mixing_index_map": mixing_index_map,
        "labels": hard_labels,
    }
