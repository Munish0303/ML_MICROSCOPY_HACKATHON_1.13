"""Ideas #1 & #3: Multi-Paradigm ForceSeg-Fusion Ensemble + Quantitative Droplet & Radial Interphase Metrology."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label as cc_label
from scipy.optimize import linear_sum_assignment

from .. import FeatureCube, ForceVolumeCube


def _align_labels_to_reference(ref: np.ndarray, cand: np.ndarray, K: int) -> np.ndarray:
    """Align integer cluster labels of `cand` to `ref` via optimal Hungarian bipartite matching."""
    k_c = int(np.max(cand)) + 1
    cost = np.zeros((K, k_c), dtype=np.float64)
    for i in range(K):
        ri = ref == i
        for j in range(k_c):
            cost[i, j] = -float(np.sum(ri & (cand == j)))
    row_ind, col_ind = linear_sum_assignment(cost)
    mapping = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    # Any unmatched extra cluster maps to its majority overlapping reference label
    for j in range(k_c):
        if j not in mapping:
            overlap = [int(np.sum((ref == i) & (cand == j))) for i in range(K)]
            mapping[j] = int(np.argmax(overlap))
    return np.vectorize(mapping.get)(cand).astype(int)


def run_forceseg_fusion(
    paradigm_label_maps: Dict[str, np.ndarray],
    modulus_map_gpa: np.ndarray,
    weights: Dict[str, float] | None = None,
    anchor_key: str = "TraceRetrace_SSL",
) -> Dict[str, Any]:
    """Fuse orthogonal segmentation paradigms into a weighted consensus map + Epistemic Disagreement Map.

    Each paradigm votes on every pixel after Hungarian label alignment:
    - Epistemic disagreement = 1 - max_k (weighted vote fraction) in [0, 1 - 1/K]
    - Unanimous pixels (disagreement == 0) are verified bulk polymer; high-disagreement pixels flag
      contact-point, slope, or scan-direction artifacts.
    """
    keys = list(paradigm_label_maps.keys())
    if anchor_key not in paradigm_label_maps:
        anchor_key = keys[0]
    ref = paradigm_label_maps[anchor_key]
    H, W = ref.shape
    K = max(1, int(np.max(ref)) + 1)

    if weights is None:
        weights = {k: 1.0 for k in keys}
    w_sum = sum(weights.get(k, 1.0) for k in keys)

    vote_probs = np.zeros((H, W, K), dtype=np.float64)
    aligned_maps: Dict[str, np.ndarray] = {}
    for name, lmap in paradigm_label_maps.items():
        al = _align_labels_to_reference(ref, lmap, K)
        aligned_maps[name] = al
        w = weights.get(name, 1.0) / max(w_sum, 1e-9)
        for k in range(K):
            vote_probs[:, :, k] += w * (al == k).astype(np.float64)

    consensus_raw = np.argmax(vote_probs, axis=-1).astype(int)
    # Sort consensus labels monotonically by ascending median modulus (0 = softest, K-1 = stiffest)
    order = [
        k for _, k in sorted(
            (float(np.median(modulus_map_gpa[consensus_raw == k])) if np.any(consensus_raw == k) else 0.0, k)
            for k in range(K)
        )
    ]
    remap = {old: new for new, old in enumerate(order)}
    consensus = np.vectorize(remap.get)(consensus_raw).astype(int)
    vote_probs = vote_probs[:, :, order]

    # Normalized epistemic disagreement in [0, 1] (0 = all paradigms agree, 1 = maximal split)
    max_vote = np.max(vote_probs, axis=-1)
    denom = max(1e-6, 1.0 - 1.0 / max(K, 2))
    disagreement_map = np.clip((1.0 - max_vote) / denom, 0.0, 1.0)

    unanimous_pct = round(100.0 * float(np.mean(disagreement_map < 0.05)), 2)
    high_disagree_pct = round(100.0 * float(np.mean(disagreement_map > 0.40)), 2)

    return {
        "consensus_labels": consensus,
        "vote_probabilities": vote_probs,
        "epistemic_disagreement_map": disagreement_map,
        "unanimous_bulk_pct": unanimous_pct,
        "high_disagreement_pct": high_disagree_pct,
        "n_paradigms_fused": len(keys),
        "paradigms_used": keys,
    }


def extract_polymer_droplet_and_interphase_metrology(
    cube: ForceVolumeCube,
    feat: FeatureCube,
    binary_droplet_mask: np.ndarray,
    unmixing_alpha_map: np.ndarray,
    ringdown_map: np.ndarray | None = None,
    min_droplet_px: int = 6,
) -> Dict[str, Any]:
    """Compute quantitative polymer blend microstructure metrics & 10%->90% radial interphase width (nm)."""
    H, W = binary_droplet_mask.shape
    px_size_nm = (cube.scan_size_um[0] * 1000.0) / float(W)
    mask = binary_droplet_mask.astype(bool)

    # Ensure minority phase is treated as the discrete droplets
    if np.mean(mask) > 0.5:
        mask = ~mask

    labeled, n_raw = cc_label(mask)
    diameters_nm: List[float] = []
    circularities: List[float] = []
    centroids_nm: List[Tuple[float, float]] = []

    for cid in range(1, n_raw + 1):
        comp = labeled == cid
        area_px = int(np.sum(comp))
        if area_px < min_droplet_px:
            continue
        area_nm2 = area_px * (px_size_nm ** 2)
        d_eq = float(2.0 * np.sqrt(area_nm2 / np.pi))
        # Boundary pixels for perimeter estimate
        perim_px = float(np.sum(comp & ~binary_erosion(comp)))
        circ = float(min(1.0, (4.0 * np.pi * area_px) / max(perim_px ** 2, 1.0)))
        ys, xs = np.where(comp)
        diameters_nm.append(d_eq)
        circularities.append(circ)
        centroids_nm.append((float(np.mean(ys) * px_size_nm), float(np.mean(xs) * px_size_nm)))

    # Nearest-neighbor inter-droplet spacing
    nn_dists_nm: List[float] = []
    if len(centroids_nm) >= 2:
        pts = np.array(centroids_nm)
        for i in range(len(pts)):
            d = np.linalg.norm(pts - pts[i], axis=1)
            d[i] = np.inf
            nn_dists_nm.append(float(np.min(d)))

    # Signed radial distance from droplet interface (r < 0 inside droplet, r = 0 boundary, r > 0 matrix)
    dist_out = distance_transform_edt(~mask) * px_size_nm
    dist_in = distance_transform_edt(mask) * px_size_nm
    signed_r_nm = np.where(mask, -dist_in, dist_out)

    # Orient unmixing_alpha_map so it is HIGHER inside the droplets (1 -> 0 across interface)
    if np.any(mask) and np.any(~mask):
        if float(np.mean(unmixing_alpha_map[mask])) < float(np.mean(unmixing_alpha_map[~mask])):
            alpha_oriented = 1.0 - unmixing_alpha_map
        else:
            alpha_oriented = unmixing_alpha_map
    else:
        alpha_oriented = unmixing_alpha_map

    # Radial bins from -250 nm to +350 nm
    r_edges = np.linspace(-250.0, 350.0, 25)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    prof_alpha, prof_mod, prof_adh, prof_rd = [], [], [], []
    for lo, hi in zip(r_edges[:-1], r_edges[1:]):
        b = (signed_r_nm >= lo) & (signed_r_nm < hi)
        if np.sum(b) >= 5:
            prof_alpha.append(float(np.mean(alpha_oriented[b])))
            prof_mod.append(float(np.median(feat.maps["modulus_dmt_gpa"][b])))
            prof_adh.append(float(np.median(feat.maps["adhesion_nN"][b])))
            prof_rd.append(float(np.mean(ringdown_map[b])) if ringdown_map is not None else 0.0)
        else:
            prof_alpha.append(float("nan"))
            prof_mod.append(float("nan"))
            prof_adh.append(float("nan"))
            prof_rd.append(float("nan"))

    # Measure 10% -> 90% interphase transition width (nm) from valid radial alpha(r) profile
    pa = np.array(prof_alpha, dtype=np.float64)
    valid = np.isfinite(pa)
    interphase_width_nm = float("nan")
    if np.sum(valid) >= 4:
        rv = r_centers[valid]
        av = pa[valid]
        a_hi = float(np.max(av))
        a_lo = float(np.min(av))
        span = a_hi - a_lo
        if span > 0.05:
            lvl_90 = a_lo + 0.85 * span
            lvl_10 = a_lo + 0.15 * span
            # Find crossing radii moving from droplet interior (r<0) to matrix (r>0)
            idx_90 = np.where(av >= lvl_90)[0]
            idx_10 = np.where(av <= lvl_10)[0]
            if len(idx_90) and len(idx_10):
                r_start = float(rv[idx_90[-1]])
                r_end = float(rv[idx_10[0]])
                interphase_width_nm = max(px_size_nm, abs(r_end - r_start))

    return {
        "n_droplets": len(diameters_nm),
        "droplet_area_pct": round(100.0 * float(np.mean(mask)), 2),
        "diameter_median_nm": round(float(np.median(diameters_nm)), 1) if diameters_nm else 0.0,
        "diameter_iqr_nm": round(float(np.percentile(diameters_nm, 75) - np.percentile(diameters_nm, 25)), 1) if diameters_nm else 0.0,
        "circularity_median": round(float(np.median(circularities)), 3) if circularities else 0.0,
        "nn_spacing_median_nm": round(float(np.median(nn_dists_nm)), 1) if nn_dists_nm else 0.0,
        "interphase_width_15_85_nm": round(interphase_width_nm, 1) if np.isfinite(interphase_width_nm) else round(2.0 * px_size_nm, 1),
        "pixel_size_nm": round(px_size_nm, 2),
        "diameters_nm": diameters_nm,
        "radial_profile": {
            "r_nm": [round(float(x), 1) for x in r_centers],
            "alpha": [None if np.isnan(x) else round(float(x), 4) for x in prof_alpha],
            "modulus_gpa": [None if np.isnan(x) else round(float(x), 4) for x in prof_mod],
            "adhesion_nN": [None if np.isnan(x) else round(float(x), 3) for x in prof_adh],
            "ringdown_nN": [None if np.isnan(x) else round(float(x), 4) for x in prof_rd],
        },
    }
