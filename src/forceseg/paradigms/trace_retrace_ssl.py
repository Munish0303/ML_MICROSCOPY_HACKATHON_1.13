"""Paradigm 2: Trace-Retrace Self-Supervised Contrastive Curve Encoder (Canonical Multi-View SSL)."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
from scipy.linalg import eigh
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from .. import ForceVolumeCube
from ..segment import _min_pairwise_mahalanobis, _spatial_potts_mrf_refine


def _fit_whitened_contrastive_cca(
    X_fwd: np.ndarray,
    X_bwd: np.ndarray,
    n_components: int = 4,
    reg: float = 1e-2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form Self-Supervised Multi-View Contrastive Encoder (Regularized CCA / Barlow-Twins limit).

    Maximizes cosine/correlation agreement between Forward (Trace) and Backward (Retrace) curves
    at the SAME physical pixel while enforcing orthonormal decorrelated latent dimensions:
        max_W  Tr(W^T C_fb W)   s.t.   W^T (0.5*(C_ff + C_bb) + reg*I) W = I
    Automatically suppresses scan-direction hysteresis, topographic shadowing, and uncorrelated noise!
    """
    N, D = X_fwd.shape
    mu_f = np.mean(X_fwd, axis=0, keepdims=True)
    mu_b = np.mean(X_bwd, axis=0, keepdims=True)
    Xf = X_fwd - mu_f
    Xb = X_bwd - mu_b

    C_ff = (Xf.T @ Xf) / float(N)
    C_bb = (Xb.T @ Xb) / float(N)
    C_fb = (Xf.T @ Xb) / float(N)
    C_sym = 0.5 * (C_fb + C_fb.T)
    C_pool = 0.5 * (C_ff + C_bb) + reg * np.eye(D)

    eigvals, eigvecs = eigh(C_sym, C_pool)
    order = np.argsort(eigvals)[::-1][:n_components]
    W_proj = eigvecs[:, order]
    corrs = np.clip(eigvals[order], 0.0, 1.0)
    Z_shared = 0.5 * (Xf @ W_proj + Xb @ W_proj)
    return Z_shared, W_proj, corrs


def run_trace_retrace_ssl_segmentation(
    cube_fwd: ForceVolumeCube,
    cube_bwd: ForceVolumeCube,
    n_latent: int = 4,
    k_max: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Learn scan-direction-invariant latent force-curve embeddings from (Forward, Backward) pairs and segment."""
    H, W, T = cube_fwd.force_nN.shape
    step = max(1, T // 64)
    F_f = cube_fwd.force_nN[:, :, ::step]
    F_b_direct = cube_bwd.force_nN[:, :, ::step]
    F_b_flip = np.flip(F_b_direct, axis=1)

    # Automatically align Backward orientation with Forward using pixelwise curve correlation
    c_dir = float(np.corrcoef(F_f.ravel(), F_b_direct.ravel())[0, 1])
    c_flp = float(np.corrcoef(F_f.ravel(), F_b_flip.ravel())[0, 1])
    F_b = F_b_flip if c_flp > c_dir else F_b_direct

    Xf = F_f.reshape(-1, F_f.shape[2])
    Xb = F_b.reshape(-1, F_b.shape[2])

    Z_latent, _, canon_corrs = _fit_whitened_contrastive_cca(Xf, Xb, n_components=n_latent, reg=0.05)

    rng = np.random.default_rng(random_state)
    fit_idx = rng.choice(Z_latent.shape[0], size=min(4000, Z_latent.shape[0]), replace=False)
    U_fit = Z_latent[fit_idx]

    best_k = 1
    best_icl = float("inf")
    best_gmm = None
    scores = {}
    for k in range(1, k_max + 1):
        gmm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=2e-3, n_init=2, random_state=random_state)
        gmm.fit(U_fit)
        bic = float(gmm.bic(U_fit))
        p = gmm.predict_proba(U_fit)
        icl = bic + 2.0 * float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
        maha = _min_pairwise_mahalanobis(gmm.means_, gmm.covariances_) if k > 1 else float("inf")
        min_w = float(np.min(gmm.weights_))
        sil = float(silhouette_score(U_fit[:1500], np.argmax(p[:1500], axis=1))) if k > 1 and len(np.unique(np.argmax(p[:1500], axis=1))) > 1 else 0.0
        valid = (k == 1) or (min_w >= 0.02 and maha >= 3.0 and (sil >= 0.35 or (maha >= 4.5 and sil >= 0.25)))
        scores[k] = {"icl": icl, "silhouette": round(sil, 4), "maha": round(float(maha if np.isfinite(maha) else 0.0), 2), "valid": valid}
        if valid and (k == 1 or (best_icl - icl) / len(U_fit) >= 0.35):
            best_icl = icl
            best_k = k
            best_gmm = gmm

    lp = best_gmm._estimate_weighted_log_prob(Z_latent).reshape(H, W, best_k)
    labels, probs = _spatial_potts_mrf_refine(lp, beta=1.25, n_iters=3)
    return {
        "paradigm": "TraceRetrace_Contrastive_SSL",
        "estimated_k": int(best_k),
        "labels": labels,
        "probabilities": probs,
        "canonical_correlations": [round(float(c), 4) for c in canon_corrs],
        "silhouette": scores[best_k]["silhouette"],
    }
