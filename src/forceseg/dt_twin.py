"""Official pycroscopy/DTMicroscope AFM Digital Twin adapter & artefact stress-test suite for ForceSeg-MCP."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

# Locate cloned official pycroscopy/DTMicroscope (local or sibling Microscopy_Hackathon repo)
for _cand in [
    Path(__file__).resolve().parents[2] / "external" / "DTMicroscope",
    Path("D:/Microscopy_Hackathon/external/DTMicroscope"),
]:
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

import sidpy
from DTMicroscope.base.afm import AFM_Microscope

from . import FeatureCube, ForceVolumeCube, SegmentationResult
from .segment import segment_force_volume


def _array_to_sidpy(arr: np.ndarray, name: str, quantity: str, units: str, scan_size_um: Tuple[float, float]) -> sidpy.Dataset:
    """Wrap a 2D numpy map into a calibrated sidpy.Dataset for AFM_Microscope."""
    h, w = arr.shape
    ds = sidpy.Dataset.from_array(np.asarray(arr, dtype=np.float64), name=name)
    ds.data_type = "IMAGE"
    ds.quantity = quantity
    ds.units = units
    ds.set_dimension(0, sidpy.Dimension(np.linspace(0.0, scan_size_um[1], h), name="y", units="um", quantity="Length", dimension_type="SPATIAL"))
    ds.set_dimension(1, sidpy.Dimension(np.linspace(0.0, scan_size_um[0], w), name="x", units="um", quantity="Length", dimension_type="SPATIAL"))
    return ds


def apply_dt_artefact(
    arr: np.ndarray,
    modification: Optional[List[Dict[str, Any]]],
    scan_size_um: Tuple[float, float],
    quantity: str = "Modulus",
    units: str = "GPa",
    trace: str = "forward",
) -> np.ndarray:
    """Pass a 2D nanomechanical map through official DTMicroscope AFM_Microscope.get_scan() preserving units."""
    if not modification:
        return np.asarray(arr, dtype=np.float64).copy()

    raw = np.asarray(arr, dtype=np.float64)
    raw_min = float(np.nanmin(raw))
    raw_ptp = float(np.nanmax(raw) - raw_min)
    if raw_ptp < 1e-12:
        return raw.copy()

    ds = _array_to_sidpy(raw, name="Channel_000", quantity=quantity, units=units, scan_size_um=scan_size_um)
    mic = AFM_Microscope()
    mic.process_dataset({"Channel_000": ds})
    out = mic.get_scan(channels=["Channel_000"], modification=modification, trace=trace)[0]

    # DTMicroscope normalizes real_tip / tip_doubling outputs to [0, 1]; rescale back to physical units
    eff = modification[0].get("effect", "")
    if eff in ("real_tip", "tip_doubling"):
        out = raw_min + out * raw_ptp
    return np.asarray(out, dtype=np.float64)


class ForceSpec_DigitalTwin:
    """Virtual Nanosurf Force-Spectroscopy AFM backed by official pycroscopy/DTMicroscope AFM_Microscope.

    Mounts a real Nanosurf .nhf (or synthetic) ForceVolumeCube + FeatureCube into AFM_Microscope,
    tracks realistic point-spectroscopy acquisition time, and supports both full-map artefact
    injection (get_scan) and autonomous point-by-point curve acquisition (go_to + get_spectrum).
    """

    def __init__(
        self,
        cube: ForceVolumeCube,
        feat: FeatureCube,
        modification: Optional[List[Dict[str, Any]]] = None,
        curve_time_ms: float = 25.0,
    ):
        self.cube = cube
        self.feat = feat
        self.modification = modification
        self.curve_time_ms = curve_time_ms
        self.H, self.W = cube.topography_nm.shape

        # Mount calibrated nanomechanical channels directly into official AFM_Microscope
        self.afm_twin = AFM_Microscope()
        self.afm_twin.process_dataset(
            {
                "Channel_000": _array_to_sidpy(feat.maps["topography_nm"], "Topography", "Height", "nm", cube.scan_size_um),
                "Channel_001": _array_to_sidpy(feat.maps["log10_modulus_dmt_gpa"], "LogModulus", "Modulus", "log10(GPa)", cube.scan_size_um),
                "Channel_002": _array_to_sidpy(feat.maps["adhesion_nN"], "Adhesion", "Force", "nN", cube.scan_size_um),
                "Channel_003": _array_to_sidpy(feat.maps["dissipation_aJ"], "Dissipation", "Energy", "aJ", cube.scan_size_um),
            }
        )
        self.reset_budget()

    def reset_budget(self) -> None:
        self.sampled_coords: List[Tuple[int, int]] = []
        self.n_curves_acquired: int = 0
        self.total_acq_time_s: float = 0.0

    def acquire_point_spectrum(self, iy: int, ix: int) -> Dict[str, Any]:
        """Command AFM_Microscope.go_to(x, y) and acquire the calibrated force curve + feature vector at (iy, ix)."""
        iy = int(np.clip(iy, 0, self.H - 1))
        ix = int(np.clip(ix, 0, self.W - 1))
        x_um = float(ix / max(self.W - 1, 1) * self.cube.scan_size_um[0])
        y_um = float(iy / max(self.H - 1, 1) * self.cube.scan_size_um[1])
        self.afm_twin.go_to(x_um, y_um)
        self.sampled_coords.append((iy, ix))
        self.n_curves_acquired += 1
        self.total_acq_time_s += self.curve_time_ms * 1e-3

        return {
            "iy": iy,
            "ix": ix,
            "x_um": x_um,
            "y_um": y_um,
            "force_nN": self.cube.force_nN[iy, ix].copy(),
            "feature_vec": self.feat.feature_stack[iy, ix].copy(),
        }

    def acquire_degraded_feature_cube(self, modification: Optional[List[Dict[str, Any]]]) -> FeatureCube:
        """Apply an official DTMicroscope artefact modification to active segmentation channels (~2x faster)."""
        if not modification:
            return copy.deepcopy(self.feat)

        active_map_keys = set(self.feat.feature_names[:5]) | {"topography_nm", "modulus_dmt_gpa", "modulus_jkr_gpa"}
        new_maps: Dict[str, np.ndarray] = {}
        for k, arr in self.feat.maps.items():
            if k in active_map_keys:
                new_maps[k] = apply_dt_artefact(arr, modification, self.cube.scan_size_um, quantity=k, units="au")
            else:
                new_maps[k] = arr.copy()

        n_fpca = self.feat.fpca_maps.shape[2]
        new_fpca = np.empty_like(self.feat.fpca_maps)
        for i in range(n_fpca):
            new_fpca[:, :, i] = apply_dt_artefact(
                self.feat.fpca_maps[:, :, i], modification, self.cube.scan_size_um, quantity=f"fpca_{i+1}", units="au"
            )

        seg_arrays = [new_maps[k] for k in self.feat.feature_names[:5]] + [new_fpca[:, :, i] for i in range(n_fpca)]
        new_stack = np.stack(seg_arrays, axis=-1)
        return FeatureCube(
            maps=new_maps,
            fpca_maps=new_fpca,
            fpca_explained_var=list(self.feat.fpca_explained_var),
            feature_names=list(self.feat.feature_names),
            feature_stack=new_stack,
        )


STRESS_REGIMES: List[Tuple[str, str, Optional[List[Dict[str, Any]]]]] = [
    ("Clean_Reference", "none", None),
    ("BluntTip_r0.04", "real_tip", [{"effect": "real_tip", "kwargs": {"r_tip": 0.04}}]),
    ("BluntTip_r0.10", "real_tip", [{"effect": "real_tip", "kwargs": {"r_tip": 0.10}}]),
    ("BluntTip_r0.20", "real_tip", [{"effect": "real_tip", "kwargs": {"r_tip": 0.20}}]),
    (
        "DoubleTip_w0.35",
        "tip_doubling",
        [{"effect": "tip_doubling", "kwargs": {"r_tip": [0.04, 0.04], "center": [[0.35, 0.5], [0.65, 0.5]], "length_coef": [1.0, 0.35]}}],
    ),
    (
        "DoubleTip_w0.70",
        "tip_doubling",
        [{"effect": "tip_doubling", "kwargs": {"r_tip": [0.04, 0.04], "center": [[0.35, 0.5], [0.65, 0.5]], "length_coef": [1.0, 0.70]}}],
    ),
    ("PID_Slow_I5", "real_PID", [{"effect": "real_PID", "kwargs": {"I": 5.0}}]),
    ("PID_Lag_I2", "real_PID", [{"effect": "real_PID", "kwargs": {"I": 2.0}}]),
]


def run_dt_stress_test(
    cube: ForceVolumeCube,
    feat: FeatureCube,
    ref_res: Optional[SegmentationResult] = None,
) -> pd.DataFrame:
    """Evaluate ForceSeg-MCP K-estimation stability and ARI across all official DTMicroscope artefact regimes."""
    twin = ForceSpec_DigitalTwin(cube, feat)
    if ref_res is None:
        ref_res = segment_force_volume(cube, feat)
    ref_labels = cube.ground_truth_labels if cube.ground_truth_labels is not None else ref_res.labels
    ref_k = cube.ground_truth_k if cube.ground_truth_k is not None else ref_res.estimated_k

    rows = []
    for name, family, mod in STRESS_REGIMES:
        deg_feat = twin.acquire_degraded_feature_cube(mod)
        deg_cube = copy.deepcopy(cube)
        deg_cube.topography_nm = deg_feat.maps["topography_nm"]
        res = segment_force_volume(deg_cube, deg_feat)
        ari = float(adjusted_rand_score(ref_labels.ravel(), res.labels.ravel()))
        rows.append(
            {
                "regime": name,
                "artefact_family": family,
                "ref_k": int(ref_k),
                "estimated_k": int(res.estimated_k),
                "k_preserved": bool(res.estimated_k == ref_k),
                "ARI_vs_ref": round(ari, 4),
                "silhouette": res.diagnostics["silhouette_at_k"],
                "interphase_pct": round(100.0 * res.diagnostics["interphase_fraction"], 2),
                "n_flags": len(res.artifact_flags),
                "flag_codes": ",".join(f["code"] for f in res.artifact_flags),
            }
        )
    return pd.DataFrame(rows)
