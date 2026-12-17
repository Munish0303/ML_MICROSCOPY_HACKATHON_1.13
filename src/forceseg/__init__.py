"""ForceSeg-MCP: Physics-Aware Force Spectroscopy Segmentation & Autonomous Mapping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class ForceVolumeCube:
    """Spatially registered force-spectroscopy / WaveMode nanomechanical cube."""

    name: str
    source_path: str
    topography_nm: np.ndarray          # (H, W) height in nm
    force_nN: np.ndarray               # (H, W, T) baseline-corrected interaction force in nN
    z_sep_nm: np.ndarray               # (T,) or (H, W, T) tip-sample separation / indentation coordinate in nm
    scan_size_um: Tuple[float, float]  # (Lx, Ly) in micrometers
    spring_constant_n_m: float         # N/m
    deflection_sens_nm_v: float        # nm/V
    tip_radius_nm: float = 10.0        # nominal tip radius in nm
    wavemode_freq_hz: float = 4900.0
    scan_line_rate_hz: float = 1.1
    segment_name: str = "Forward"
    metadata: Dict[str, Any] = field(default_factory=dict)
    ground_truth_labels: Optional[np.ndarray] = None  # (H, W) int labels if synthetic
    ground_truth_k: Optional[int] = None


@dataclass
class FeatureCube:
    """Extracted nanomechanical physics maps and unsupervised curve embeddings."""

    maps: Dict[str, np.ndarray]        # name -> (H, W) float64 physical map
    fpca_maps: np.ndarray              # (H, W, n_fpca) unsupervised curve-shape components
    fpca_explained_var: List[float]
    feature_names: List[str]           # ordered list of features used for segmentation
    feature_stack: np.ndarray          # (H, W, D) stacked feature tensor


@dataclass
class SegmentationResult:
    """Full unknown-K segmentation result with soft probabilities, uncertainty, and artifact guards."""

    dataset_name: str
    estimated_k: int                   # physical material count K_physical (post-artifact audit)
    estimated_k_raw: int               # raw cluster count before artifact-aware merging
    k_votes: Dict[str, int]            # {'bic': ..., 'icl': ..., 'dpgmm': ..., 'consensus': ...}
    k_scores: Dict[int, Dict[str, float]]  # k -> {'bic': ..., 'icl': ..., 'silhouette': ...}
    labels: np.ndarray                 # (H, W) int labels in [0, K-1], sorted by median modulus ascending
    probabilities: np.ndarray          # (H, W, K) soft phase mixing probabilities
    entropy_map: np.ndarray            # (H, W) normalized Shannon entropy in [0, 1]
    interior_mask: np.ndarray          # (H, W) bool mask of domain interiors used for K estimation
    interphase_mask: np.ndarray        # (H, W) bool mask of high-entropy boundary/interphase pixels
    phase_stats: List[Dict[str, Any]]  # per-phase physical summary (modulus, adhesion, dissipation, Tabor mu, area %)
    artifact_flags: List[Dict[str, Any]] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
