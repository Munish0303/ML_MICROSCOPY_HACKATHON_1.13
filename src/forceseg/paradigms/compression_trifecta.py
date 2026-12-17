"""Paradigm 6: Nanosurf Trifecta Compression Ablation — Unifying 1.13 (Segmentation) + 1.14 (Curve Compression) + 1.15 (Contact Point)."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.interpolate import interp1d
from sklearn.metrics import adjusted_rand_score

from .. import ForceVolumeCube
from ..features import extract_nanomechanical_features
from ..segment import segment_force_volume


def _compress_and_reconstruct_cube(cube: ForceVolumeCube, method: str, param: int) -> Tuple[ForceVolumeCube, float]:
    """Compress each 612-pt force curve by subsampling or spectral truncation, then reconstruct to full length T."""
    H, W, T = cube.force_nN.shape
    F = cube.force_nN.reshape(-1, T)

    if method == "full":
        F_rec = F.copy()
        comp_ratio = 1.0
    elif method == "subsample":
        # Keep every `param`-th point and reconstruct via cubic spline interpolation (Challenge 1.14 baseline)
        idx = np.arange(0, T, param)
        if idx[-1] != T - 1:
            idx = np.append(idx, T - 1)
        f_interp = interp1d(idx, F[:, idx], kind="cubic", axis=1, fill_value="extrapolate")
        F_rec = f_interp(np.arange(T))
        comp_ratio = float(T) / float(len(idx))
    elif method == "harmonic_fft":
        # Keep only DC + first `param` complex FFT harmonics (= 2*param + 1 real floats -> ~25x compression!)
        spec = np.fft.rfft(F, axis=1)
        spec_trunc = np.zeros_like(spec)
        k_keep = min(param + 1, spec.shape[1])
        spec_trunc[:, :k_keep] = spec[:, :k_keep]
        F_rec = np.fft.irfft(spec_trunc, n=T, axis=1)
        comp_ratio = float(T) / float(2 * k_keep - 1)
    else:
        raise ValueError(f"Unknown compression method: {method}")

    out_cube = copy.deepcopy(cube)
    out_cube.force_nN = F_rec.reshape(H, W, T)
    return out_cube, comp_ratio


def run_compression_trifecta_ablation(cube: ForceVolumeCube) -> List[Dict[str, Any]]:
    """Evaluate Curve Reconstruction RMSE (1.14), Contact/Indentation Stability (1.15), and Segmentation ARI (1.13)."""
    ref_feat = extract_nanomechanical_features(cube)
    ref_res = segment_force_volume(cube, ref_feat)
    ref_indent = ref_feat.maps["indentation_nm"]

    configs = [
        ("Full_612pts (1x)", "full", 1),
        ("Subsample_5x (123pts)", "subsample", 5),
        ("Subsample_10x (62pts)", "subsample", 10),
        ("Subsample_20x (31pts)", "subsample", 20),
        ("Harmonic_FFT_12 (25x)", "harmonic_fft", 12),
        ("Harmonic_FFT_6 (47x)", "harmonic_fft", 6),
    ]

    rows: List[Dict[str, Any]] = []
    for label, method, param in configs:
        c_rec, ratio = _compress_and_reconstruct_cube(cube, method, param)
        # 1.14 metric: Curve reconstruction RMSE (nN)
        curve_rmse_nN = float(np.sqrt(np.mean((cube.force_nN - c_rec.force_nN) ** 2)))
        # 1.15 metric: Contact-point / indentation shift MAE (nm)
        f_rec = extract_nanomechanical_features(c_rec)
        indent_mae_nm = float(np.mean(np.abs(ref_indent - f_rec.maps["indentation_nm"])))
        # 1.13 metric: Unknown-K preservation + Segmentation ARI vs full-rate reference
        r_rec = segment_force_volume(c_rec, f_rec)
        ari = 1.0 if (ref_res.estimated_k == 1 and r_rec.estimated_k == 1) else float(
            adjusted_rand_score(ref_res.labels.ravel(), r_rec.labels.ravel())
        )
        rows.append(
            {
                "mode": label,
                "compression_ratio": round(ratio, 1),
                "storage_saved_pct": round(100.0 * (1.0 - 1.0 / ratio), 1),
                "curve_rmse_nN_1_14": round(curve_rmse_nN, 4),
                "indent_mae_nm_1_15": round(indent_mae_nm, 3),
                "ref_k": int(ref_res.estimated_k),
                "estimated_k_1_13": int(r_rec.estimated_k),
                "k_preserved": bool(r_rec.estimated_k == ref_res.estimated_k),
                "seg_ARI_1_13": round(ari, 4),
            }
        )
    return rows
