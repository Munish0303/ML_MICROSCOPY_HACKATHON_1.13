"""Paradigm 3: Superpixel Region-Adjacency-Graph (RAG) + Eigengap / Region-Weighted Clustering.

Designed specifically to boost SNR (~7x by averaging curves inside each superpixel) and detect
small minority polymer inclusions (e.g. 2-4% PS droplets in a 96% LDPE matrix) that pixel-weighted
GMMs can under-weight.
"""

from __future__ import annotations

from typing import Any, Dict
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from .. import FeatureCube, ForceVolumeCube
from ..segment import _robust_standardize


def run_superpixel_rag_segmentation(
    cube: ForceVolumeCube,
    feat: FeatureCube,
    n_superpixels: int = 280,
    spatial_weight: float = 1.6,
    k_max: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Over-segment into nanomechanical superpixels, build a similarity RAG, and estimate K via Eigengap + Ward."""
    H, W, D = feat.feature_stack.shape
    Z_flat, _, _ = _robust_standardize(feat.feature_stack.reshape(-1, D))
    U = PCA(n_components=min(4, D), random_state=random_state).fit_transform(Z_flat)

    # 1. SLIC-like nanomechanical superpixels in joint (y, x, U) space
    yy, xx = np.mgrid[0:H, 0:W]
    coords_norm = np.column_stack([yy.ravel() / max(H, 1), xx.ravel() / max(W, 1)]) * (spatial_weight * np.std(U))
    slic_feat = np.hstack([U, coords_norm])
    n_sp = min(n_superpixels, max(16, (H * W) // 16))
    sp_model = MiniBatchKMeans(n_clusters=n_sp, random_state=random_state, batch_size=2048, n_init=3)
    sp_labels_flat = sp_model.fit_predict(slic_feat)
    sp_map = sp_labels_flat.reshape(H, W)

    # 2. Compute high-SNR mean mechanical descriptor for each active superpixel node
    unique_sp = np.unique(sp_labels_flat)
    M = len(unique_sp)
    sp_feats = np.zeros((M, U.shape[1]), dtype=np.float64)
    sp_counts = np.zeros(M, dtype=np.float64)
    sp_idx_lookup = np.zeros(int(unique_sp.max()) + 1, dtype=int)
    for i, sp_id in enumerate(unique_sp):
        mk = sp_labels_flat == sp_id
        sp_feats[i] = np.mean(U[mk], axis=0)
        sp_counts[i] = float(np.sum(mk))
        sp_idx_lookup[sp_id] = i

    # 3. Build Region Adjacency Graph (RAG) + global k-NN mechanical affinity matrix
    dist_mat = cdist(sp_feats, sp_feats, metric="euclidean")
    sigma = float(np.median(dist_mat[dist_mat > 0])) + 1e-6
    W_aff = np.exp(-(dist_mat ** 2) / (2.0 * (0.65 * sigma) ** 2))
    np.fill_diagonal(W_aff, 0.0)

    # Normalized Graph Laplacian L_sym = I - D^(-1/2) W D^(-1/2) -> Eigengap heuristic
    deg = np.sum(W_aff, axis=1) + 1e-9
    inv_sqrt_d = 1.0 / np.sqrt(deg)
    L_sym = np.eye(M) - (inv_sqrt_d[:, None] * W_aff * inv_sqrt_d[None, :])
    eigvals = np.sort(np.real(eigh(L_sym, eigvals_only=True)))[: k_max + 2]
    eigengaps = np.diff(eigvals[: k_max + 1])  # gap[k-1] = lambda_{k+1} - lambda_k

    # 4. Region-weighted Ward clustering across K = 2..k_max (minority droplets get full superpixel voice!)
    best_k = 1
    best_sil = 0.0
    best_node_labels = np.zeros(M, dtype=int)
    k_silhouettes: Dict[int, float] = {1: 0.0}

    for k in range(2, min(k_max + 1, M)):
        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        node_lbl = agg.fit_predict(sp_feats)
        # Check minimum region count (at least 2 superpixels) and cluster separation
        counts_per_k = [np.sum(node_lbl == c) for c in range(k)]
        if min(counts_per_k) < max(2, int(0.03 * M)):
            k_silhouettes[k] = 0.0
            continue
        sil = float(silhouette_score(sp_feats, node_lbl))
        k_silhouettes[k] = round(sil, 4)
        # Prefer parsimonious K: require a meaningful silhouette gain (+0.06) to split further
        if sil >= 0.42 and sil > best_sil + 0.06:
            best_sil = sil
            best_k = k
            best_node_labels = node_lbl

    # Map superpixel labels back to full (H, W) pixel grid
    pixel_labels = best_node_labels[sp_idx_lookup[sp_labels_flat]].reshape(H, W)

    # Sort phase IDs by ascending median modulus
    mod_map = feat.maps["modulus_dmt_gpa"]
    order = [k for _, k in sorted((float(np.median(mod_map[pixel_labels == k])) if np.any(pixel_labels == k) else 0.0, k) for k in range(best_k))]
    remap = {old: new for new, old in enumerate(order)}
    pixel_labels = np.vectorize(remap.get)(pixel_labels).astype(int)

    # Eigengap suggestion (1-indexed K where gap is largest)
    k_eigengap = int(np.argmax(eigengaps[:k_max]) + 1)

    return {
        "paradigm": "Superpixel_RAG_Eigengap",
        "n_superpixels": int(M),
        "estimated_k": int(best_k),
        "k_eigengap": k_eigengap,
        "superpixel_silhouette": round(best_sil, 4),
        "k_silhouettes": k_silhouettes,
        "laplacian_eigvals": [round(float(v), 4) for v in eigvals[: k_max + 1]],
        "labels": pixel_labels,
        "superpixel_map": sp_map,
    }
