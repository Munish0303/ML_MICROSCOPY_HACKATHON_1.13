"""Idea #2: 24-Hour Chronological Tip-Wear & WaveMode Phase-Angle Forensic Tracker across all 7 Nanosurf .nhf files."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Any, Dict, List
import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import sobel

from ..features import extract_nanomechanical_features
from ..io_nanosurf import discover_nhf_files, load_nanosurf_nhf
from ..paradigms.harmonic_spectral import extract_multiharmonic_features


def _parse_phase_deg(filename: str) -> float:
    m = re.search(r"_(\d+(?:\.\d+)?)deg_", filename)
    return float(m.group(1)) if m else float("nan")


def run_24h_tip_forensics(data_root: str | Path, stride: int = 8) -> pd.DataFrame:
    """Order all Nanosurf .nhf files chronologically by HDF5 timestamp and track tip wear / adhesion / sharpness."""
    files = discover_nhf_files(data_root)
    records: List[Dict[str, Any]] = []

    for fpath in files:
        with h5py.File(fpath, "r") as f:
            created_str = str(f.attrs.get("created", f["group_0000"].attrs.get("created", "")))
            q_fac = float(f["group_0000"].attrs.get("spm_probe_calibration_q_factor", 0.0))
            f0_hz = float(f["group_0000"].attrs.get("spm_probe_calibration_resonance_frequency", 0.0))
        try:
            dt = datetime.fromisoformat(created_str.replace("Z", "+00:00"))
        except Exception:
            dt = datetime.fromtimestamp(fpath.stat().st_mtime)

        cube = load_nanosurf_nhf(fpath, segment="Forward", stride=stride)
        feat = extract_nanomechanical_features(cube)
        _, harm_maps = extract_multiharmonic_features(cube, n_harmonics=8)

        adh = feat.maps["adhesion_nN"]
        diss = feat.maps["dissipation_aJ"]
        rd = harm_maps["ringdown_energy_nN"]
        # Spatial sharpness proxy: 95th-percentile normalized topographic gradient (drops as tip blunts!)
        topo = feat.maps["topography_nm"]
        grad = np.hypot(sobel(topo, axis=1), sobel(topo, axis=0))
        px_nm = (cube.scan_size_um[0] * 1000.0) / float(topo.shape[1])
        sharpness_nm_per_nm = float(np.percentile(grad, 95) / max(px_nm, 1.0))

        records.append(
            {
                "dataset": fpath.name,
                "created_utc": created_str,
                "_dt": dt,
                "phase_angle_deg": round(_parse_phase_deg(fpath.name), 2),
                "fov_um": round(cube.scan_size_um[0], 1),
                "probe_q_factor": round(q_fac, 2),
                "probe_f0_khz": round(f0_hz / 1000.0, 2),
                "adhesion_median_nN": round(float(np.median(adh)), 2),
                "adhesion_iqr_nN": round(float(np.percentile(adh, 75) - np.percentile(adh, 25)), 2),
                "dissipation_median_aJ": round(float(np.median(diss)), 1),
                "ringdown_rms_nN": round(float(np.median(rd)), 4),
                "edge_sharpness": round(sharpness_nm_per_nm, 4),
            }
        )

    records.sort(key=lambda r: r["_dt"])
    if records:
        t0 = records[0]["_dt"]
        base_adh = max(records[0]["adhesion_median_nN"], 1e-3)
        base_sharp = max(records[0]["edge_sharpness"], 1e-6)
        for r in records:
            r["elapsed_hours"] = round((r["_dt"] - t0).total_seconds() / 3600.0, 2)
            # Composite tip-contamination / wear index (adhesion growth + sharpness loss)
            adh_drift = abs(r["adhesion_median_nN"] - base_adh) / base_adh
            sharp_loss = max(0.0, (base_sharp - r["edge_sharpness"]) / base_sharp)
            r["tip_wear_index"] = round(0.6 * adh_drift + 0.4 * sharp_loss, 3)
            del r["_dt"]

    return pd.DataFrame(records)
