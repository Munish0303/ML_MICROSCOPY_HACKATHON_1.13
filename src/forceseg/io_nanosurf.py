"""Universal Nanosurf WaveMode (.nhf HDF5) & Force-Volume data loader with physical calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import h5py
import numpy as np

from . import ForceVolumeCube


def _calibrate_int_array(raw: np.ndarray, cal_min: float, cal_max: float, minmax: Optional[np.ndarray] = None) -> np.ndarray:
    """Linearly map integer ADC counts to physical SI units using Nanosurf HDF5 calibration attributes."""
    arr = raw.astype(np.float64, copy=False)
    if minmax is not None and len(minmax) == 2 and float(minmax[1] - minmax[0]) > 0:
        lo, hi = float(minmax[0]), float(minmax[1])
    elif np.issubdtype(raw.dtype, np.int16):
        lo, hi = -32767.0, 32767.0
    elif np.issubdtype(raw.dtype, np.int32):
        lo, hi = -2147483647.0, 2147483647.0
    else:
        return arr
    return cal_min + (arr - lo) / (hi - lo) * (cal_max - cal_min)


def _find_dataset_by_signal_name(group: h5py.Group, target_substring: str) -> Optional[h5py.Dataset]:
    """Locate a non-empty HDF5 dataset inside a group by its signal_name attribute."""
    target_l = target_substring.lower()
    for key in sorted(group.keys()):
        obj = group[key]
        if isinstance(obj, h5py.Dataset) and obj.size > 0:
            sname = str(obj.attrs.get("signal_name", "")).lower()
            if target_l in sname:
                return obj
    return None


def load_nanosurf_nhf(
    path: str | Path,
    segment: str = "Forward",
    stride: int = 4,
    tip_radius_nm: float = 10.0,
    use_cache: bool = True,
) -> ForceVolumeCube:
    """Load a Nanosurf WaveMode NMA (.nhf) HDF5 file into a calibrated ForceVolumeCube.

    Uses an automatic float32 disk cache under `<data_root>/../cache/` (~50x faster on repeat loads)
    and off-contact linear regression against [1, z_free(t), dz_free/dt] to remove photothermal
    free-wave baseline and phase lag cleanly.
    """
    fpath = Path(path)
    cache_dir = fpath.parents[2] / "cache" if len(fpath.parents) >= 3 else fpath.parent / "cache"
    cache_file = cache_dir / f"{fpath.stem}_{segment}_s{stride}.npz"
    if use_cache and cache_file.exists():
        d = np.load(cache_file, allow_pickle=False)
        return ForceVolumeCube(
            name=fpath.stem,
            source_path=str(fpath),
            topography_nm=d["topography_nm"].astype(np.float64),
            force_nN=d["force_nN"].astype(np.float64),
            z_sep_nm=d["z_sep_nm"].astype(np.float64),
            scan_size_um=(float(d["scan_size_um"][0]), float(d["scan_size_um"][1])),
            spring_constant_n_m=float(d["scalars"][0]),
            deflection_sens_nm_v=float(d["scalars"][1]),
            tip_radius_nm=float(d["scalars"][2]),
            wavemode_freq_hz=float(d["scalars"][3]),
            scan_line_rate_hz=float(d["scalars"][4]),
            segment_name=segment,
            metadata={"cached": True, "stride": stride},
        )
    with h5py.File(fpath, "r") as f:
        g = f["group_0000"]
        S_m_per_v = float(g.attrs.get("spm_probe_calibration_deflection_sensitivity", 1.36e-7))
        k_n_per_m = float(g.attrs.get("spm_probe_calibration_spring_constant", 0.30))
        rect_range = np.asarray(g.attrs.get("rect_axis_range", [2e-5, 2e-5]), dtype=np.float64)
        scan_size_um = (float(rect_range[0] * 1e6), float(rect_range[1] * 1e6))
        wm_freq = float(g.attrs.get("wavemode_frequency", 4900.0))
        line_rate = float(g.attrs.get("scan_line_rate", 1.1))
        probe_model = str(g.attrs.get("spm_probe_model_name", "SelfAdjust-Air"))
        nom_r_m = float(g.attrs.get("spm_probe_nominal_tip_radius", 0.0))
        if nom_r_m > 1e-10:
            tip_radius_nm = nom_r_m * 1e9

        # Free-wave reference motion z_free(t) in meters
        fw_ds = _find_dataset_by_signal_name(g, "WaveMode Free Wave")
        if fw_ds is None:
            fw_ds = g["dataset_0000"]
        fw_m = _calibrate_int_array(
            fw_ds[:],
            float(fw_ds.attrs["signal_calibration_min"]),
            float(fw_ds.attrs["signal_calibration_max"]),
            fw_ds.attrs.get("signal_minmax"),
        )
        n_pts = int(fw_m.shape[0])

        # Select Forward or Backward subgroup
        sg = None
        for k_name in sorted(g.keys()):
            obj = g[k_name]
            if isinstance(obj, h5py.Group):
                if str(obj.attrs.get("segment_name", "")).lower() == segment.lower():
                    sg = obj
                    break
        if sg is None:
            sg = g["subgroup_0000"]
            segment = str(sg.attrs.get("segment_name", "Forward"))

        axis_size = np.asarray(sg.attrs.get("rect_axis_size", [512, 512]), dtype=int)
        H_full, W_full = int(axis_size[1]), int(axis_size[0])

        # Topography (m -> nm), plane-leveled
        topo_ds = _find_dataset_by_signal_name(sg, "Topography")
        topo_full_nm = topo_ds[:].astype(np.float64).reshape(H_full, W_full) * 1e9
        topo_nm = topo_full_nm[::stride, ::stride].copy()
        H, W = topo_nm.shape

        # Fast In Deflection (16-bit) -> read only strided rows to stay fast and low-RAM!
        def_ds = _find_dataset_by_signal_name(sg, "Fast In Deflection")
        d_min = float(def_ds.attrs["signal_calibration_min"])
        d_max = float(def_ds.attrs["signal_calibration_max"])
        d_mm = def_ds.attrs.get("signal_minmax")

        row_indices = np.arange(0, H_full, stride)
        col_indices = np.arange(0, W_full, stride)
        raw_curves = np.empty((H, W, n_pts), dtype=np.int16)
        row_stride_elems = W_full * n_pts
        for iy, r in enumerate(row_indices):
            row_buf = def_ds[r * row_stride_elems : (r + 1) * row_stride_elems].reshape(W_full, n_pts)
            raw_curves[iy] = row_buf[col_indices]

        # Convert ADC -> Volts -> Deflection (m)
        v_curves = _calibrate_int_array(raw_curves, d_min, d_max, d_mm)
        d_m = v_curves * S_m_per_v  # (H, W, T)

        # Off-contact baseline & free-wave phase-lag compensation:
        # Near max(fw_m) (farthest from surface), the tip is completely out of contact.
        # Fit d_m(t) ~ c0 + c1 * fw_m(t) + c2 * dfw/dt on the top 25% of fw_m!
        fw_centered = fw_m - np.mean(fw_m)
        dfw = np.gradient(fw_centered)
        off_mask = fw_m >= np.percentile(fw_m, 75)
        X_basis = np.column_stack([np.ones(n_pts), fw_centered, dfw])  # (T, 3)
        X_off = X_basis[off_mask]
        pinv_off = np.linalg.pinv(X_off)  # (3, T_off)

        flat_d = d_m.reshape(-1, n_pts)  # (N, T)
        coeffs = flat_d[:, off_mask] @ pinv_off.T  # (N, 3)
        baseline_wave = coeffs @ X_basis.T  # (N, T)
        # Residual deflection caused purely by tip-sample interaction force!
        d_interact_m = (flat_d - baseline_wave).reshape(H, W, n_pts)
        force_nN = k_n_per_m * d_interact_m * 1e9  # (H, W, T)

        # Approximate tip-sample Z separation trajectory (nm): 0 at bottom of free wave
        z_sep_nm = (fw_m - np.min(fw_m)) * 1e9

        meta = {
            "probe_model": probe_model,
            "full_shape": [H_full, W_full],
            "stride": stride,
            "n_curve_points": n_pts,
            "wavemode_freq_hz": wm_freq,
            "scan_line_rate_hz": line_rate,
            "measurement_mode": str(g.attrs.get("measurement_mode", "wavemode_nma")),
            "measurement_environment": str(g.attrs.get("measurement_environment", "air")),
        }

    # Remove global tilt plane from topography for clean display
    yy, xx = np.mgrid[0:H, 0:W]
    A = np.column_stack([np.ones(H * W), xx.ravel(), yy.ravel()])
    plane_c, _, _, _ = np.linalg.lstsq(A, topo_nm.ravel(), rcond=None)
    topo_leveled_nm = topo_nm - (A @ plane_c).reshape(H, W)

    if use_cache:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(
                cache_file,
                topography_nm=topo_leveled_nm.astype(np.float32),
                force_nN=force_nN.astype(np.float32),
                z_sep_nm=z_sep_nm.astype(np.float32),
                scan_size_um=np.array(scan_size_um, dtype=np.float64),
                scalars=np.array(
                    [k_n_per_m, S_m_per_v * 1e9, tip_radius_nm, wm_freq, line_rate], dtype=np.float64
                ),
            )
        except Exception:
            pass

    return ForceVolumeCube(
        name=fpath.stem,
        source_path=str(fpath),
        topography_nm=topo_leveled_nm,
        force_nN=force_nN,
        z_sep_nm=z_sep_nm,
        scan_size_um=scan_size_um,
        spring_constant_n_m=k_n_per_m,
        deflection_sens_nm_v=S_m_per_v * 1e9,
        tip_radius_nm=tip_radius_nm,
        wavemode_freq_hz=wm_freq,
        scan_line_rate_hz=line_rate,
        segment_name=segment,
        metadata=meta,
    )


def discover_nhf_files(data_root: str | Path) -> List[Path]:
    """Find all Nanosurf .nhf files under data_root sorted deterministically."""
    return sorted(Path(data_root).rglob("*.nhf"))
