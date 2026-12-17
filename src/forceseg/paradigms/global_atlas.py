"""Paradigm 5: Cross-Scan Global Material Atlas — Jointly aligns and segments all 7 Nanosurf .nhf scans."""

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from .. import FeatureCube, ForceVolumeCube
from ..segment import _min_pairwise_mahalanobis, _robust_standardize
from .harmonic_spectral import extract_multiharmonic_features


def build_global_material_atlas(
    cubes: List[ForceVolumeCube],
    feats: List[FeatureCube],
    k_max: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Pool phase-invariant harmonic + nanomechanical descriptors across all scans to learn one global material atlas.

    Solves the single-FOV bias problem: even if one zoom-in scan lands on 96% LDPE + 4% PS droplets
    (or 100% LDPE), projecting it onto the global multi-scan atlas assigns consistent global material IDs.
    """
    per_scan_X: List[np.ndarray] = []
    per_scan_shapes: List[tuple] = []
    per_scan_mod: List[np.ndarray] = []

    for cube, feat in zip(cubes, feats):
        harm_map, _ = extract_multiharmonic_features(cube, n_harmonics=8)
        H, W, Dh = harm_map.shape
        # Combine phase-invariant harmonic spectrum + key calibrated nanomechanical channels
        mech = np.stack(
            [
                feat.maps["log10_modulus_dmt_gpa"],
                feat.maps["adhesion_nN"],
                feat.maps["dissipation_aJ"],
                feat.maps["indentation_nm"],
            ],
            axis=-1,
        )
        joint = np.concatenate([mech, harm_map], axis=-1).reshape(-1, 4 + Dh)
        per_scan_X.append(joint)
        per_scan_shapes.append((H, W))
        per_scan_mod.append(feat.maps["modulus_dmt_gpa"].ravel())

    # Balanced subsampling from each scan so every FOV contributes equally to the global atlas
    rng = np.random.default_rng(random_state)
    sub_list = []
    for X_i in per_scan_X:
        idx = rng.choice(len(X_i), size=min(1200, len(X_i)), replace=False)
        sub_list.append(X_i[idx])
    X_pool = np.vstack(sub_list)

    Z_pool, med, scale = _robust_standardize(X_pool, clip_z=5.0)
    pca = PCA(n_components=4, random_state=random_state)
    U_pool = pca.fit_transform(Z_pool)

    # Estimate global K across the entire sample batch
    best_k = 1
    best_icl = float("inf")
    best_gmm = None
    k_scores = {}
    for k in range(1, k_max + 1):
        gmm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=2e-3, n_init=3, random_state=random_state)
        gmm.fit(U_pool)
        bic = float(gmm.bic(U_pool))
        p = gmm.predict_proba(U_pool)
        icl = bic + 2.0 * float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
        maha = _min_pairwise_mahalanobis(gmm.means_, gmm.covariances_) if k > 1 else float("inf")
        min_w = float(np.min(gmm.weights_))
        sil = float(silhouette_score(U_pool[:2000], np.argmax(p[:2000], axis=1))) if k > 1 and len(np.unique(np.argmax(p[:2000], axis=1))) > 1 else 0.0
        valid = (k == 1) or (min_w >= 0.04 and maha >= 2.8 and sil >= 0.34)
        k_scores[k] = {"icl": icl, "silhouette": round(sil, 4), "maha": round(float(maha if np.isfinite(maha) else 0.0), 2), "valid": valid}
        if valid and (k == 1 or (best_icl - icl) / len(U_pool) >= 0.35):
            best_icl = icl
            best_k = k
            best_gmm = gmm

    # Project every scan onto the shared Global Atlas and order global IDs by ascending median modulus
    raw_scan_labels = []
    all_mod_concat = np.concatenate(per_scan_mod)
    all_lbl_concat = []
    for X_i, shape_i in zip(per_scan_X, per_scan_shapes):
        Z_i = np.clip(np.nan_to_num((X_i - med) / scale, nan=0.0), -5.0, 5.0)
        U_i = pca.transform(Z_i)
        lbl_i = best_gmm.predict(U_i)
        raw_scan_labels.append(lbl_i.reshape(shape_i))
        all_lbl_concat.append(lbl_i)

    all_lbl_arr = np.concatenate(all_lbl_concat)
    order = [
        k for _, k in sorted(
            (float(np.median(all_mod_concat[all_lbl_arr == k])) if np.any(all_lbl_arr == k) else 0.0, k)
            for k in range(best_k)
        )
    ]
    remap = {old: new for new, old in enumerate(order)}

    scan_summaries = []
    aligned_maps = {}
    for cube, lbl_raw in zip(cubes, raw_scan_labels):
        lbl = np.vectorize(remap.get)(lbl_raw).astype(int)
        aligned_maps[cube.name] = lbl
        fracs = {f"global_phase_{k}_pct": round(100.0 * float(np.mean(lbl == k)), 2) for k in range(best_k)}
        n_present = sum(1 for k in range(best_k) if float(np.mean(lbl == k)) >= 0.02)
        scan_summaries.append(
            {
                "dataset": cube.name,
                "n_global_phases_present": int(n_present),
                **fracs,
            }
        )

    return {
        "paradigm": "CrossScan_Global_Material_Atlas",
        "n_scans_pooled": len(cubes),
        "global_k": int(best_k),
        "global_silhouette": k_scores[best_k]["silhouette"],
        "k_scores": k_scores,
        "scan_summaries": scan_summaries,
        "aligned_label_maps": aligned_maps,
    }
