"""Physics-based synthetic polymer-blend WaveMode force-spectroscopy benchmark (K = 1, 2, 3, 4 + stress cases)."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter

from . import ForceVolumeCube


# Realistic polymer blend library (Young's modulus GPa, adhesion nN, dissipation scale, height offset nm)
POLYMER_LIBRARY: List[Dict[str, float | str]] = [
    {"name": "PDMS_elastomer", "E_gpa": 0.05, "adhesion_nN": 12.5, "visco_delay": 0.14, "height_nm": -12.0},
    {"name": "LDPE_soft", "E_gpa": 0.25, "adhesion_nN": 8.5, "visco_delay": 0.09, "height_nm": 18.0},
    {"name": "PS_glassy", "E_gpa": 2.80, "adhesion_nN": 3.2, "visco_delay": 0.03, "height_nm": 0.0},
    {"name": "PMMA_stiff", "E_gpa": 5.50, "adhesion_nN": 1.6, "visco_delay": 0.015, "height_nm": 8.0},
]


def _make_domain_map(H: int, W: int, K: int, rng: np.random.Generator) -> np.ndarray:
    """Generate realistic phase-separated polymer blend morphologies (spinodal / island-in-matrix)."""
    if K == 1:
        return np.zeros((H, W), dtype=int)

    # Smooth Gaussian random fields -> Voronoi / argmax domains with smooth curved interfaces
    fields = np.empty((K, H, W), dtype=np.float64)
    for k in range(K):
        raw = rng.standard_normal((H, W))
        # Different correlation lengths create realistic matrix + inclusions
        sigma = 8.0 if k == 0 else 6.0
        sm = gaussian_filter(raw, sigma=sigma)
        sm = (sm - np.mean(sm)) / (np.std(sm) + 1e-9)
        fields[k] = sm + (0.25 if k == 0 else 0.0)
    return np.argmax(fields, axis=0).astype(int)


def generate_synthetic_polymer_cube(
    k_true: int = 2,
    shape: Tuple[int, int] = (64, 64),
    n_pts: int = 256,
    interphase_blur_px: float = 1.2,
    noise_nN: float = 0.22,
    inject_tip_jump: bool = False,
    seed: int = 42,
) -> ForceVolumeCube:
    """Generate a physically calibrated synthetic WaveMode ForceVolumeCube with known ground-truth K."""
    rng = np.random.default_rng(seed)
    H, W = shape
    labels = _make_domain_map(H, W, k_true, rng)

    # Pick K well-separated polymers from library
    if k_true == 1:
        polymers = [POLYMER_LIBRARY[2]]  # pure PS
    elif k_true == 2:
        polymers = [POLYMER_LIBRARY[1], POLYMER_LIBRARY[2]]  # LDPE + PS
    elif k_true == 3:
        polymers = [POLYMER_LIBRARY[0], POLYMER_LIBRARY[1], POLYMER_LIBRARY[2]]  # PDMS + LDPE + PS
    else:
        polymers = POLYMER_LIBRARY[:k_true]

    # Build spatially smooth property maps with realistic tip-convolved interphase blurring
    E_map = np.zeros((H, W), dtype=np.float64)
    adh_map = np.zeros((H, W), dtype=np.float64)
    visco_map = np.zeros((H, W), dtype=np.float64)
    topo_nm = np.zeros((H, W), dtype=np.float64)

    for k, pol in enumerate(polymers):
        mk = labels == k
        E_map[mk] = float(pol["E_gpa"])
        adh_map[mk] = float(pol["adhesion_nN"])
        visco_map[mk] = float(pol["visco_delay"])
        topo_nm[mk] = float(pol["height_nm"])

    if interphase_blur_px > 0 and k_true > 1:
        E_map = np.exp(gaussian_filter(np.log(E_map), sigma=interphase_blur_px))
        adh_map = gaussian_filter(adh_map, sigma=interphase_blur_px)
        visco_map = gaussian_filter(visco_map, sigma=interphase_blur_px)
        topo_nm = gaussian_filter(topo_nm, sigma=interphase_blur_px)

    # Add realistic pixel-level biological/polymer heterogeneity
    E_map *= np.exp(rng.normal(0.0, 0.08, size=(H, W)))
    adh_map = np.maximum(0.3, adh_map + rng.normal(0.0, 0.35, size=(H, W)))
    topo_nm += rng.normal(0.0, 1.5, size=(H, W))

    # Optional mid-scan tip contamination jump (for testing TIP_JUMP_BANDING_WARNING!)
    if inject_tip_jump:
        jump_row = H // 2
        adh_map[jump_row:, :] += 6.5
        visco_map[jump_row:, :] += 0.06

    # Generate sinusoidal WaveMode Z separation trajectory z_sep(t) in nm (0 at turnaround = T/2)
    t_norm = np.linspace(0.0, 1.0, n_pts, endpoint=False)
    z_sep_nm = 120.0 * (0.5 + 0.5 * np.cos(2.0 * np.pi * t_norm))  # 120 nm -> 0 nm -> 120 nm
    t_turn = n_pts // 2

    # Synthesize realistic Hertz/DMT + viscoelastic adhesion F(t) curves at every pixel
    R_nm = 10.0
    poisson = 0.35
    F_cube = np.zeros((H, W, n_pts), dtype=np.float64)

    # Peak setpoint force ~ 6 nN (just like Nanosurf SelfAdjust-Air!)
    F_target = 6.0
    E_star = E_map / (1.0 - poisson ** 2)
    # Solve for max indentation delta_max from DMT: F_target + F_adh = 4/3 E* sqrt(R) delta^1.5
    delta_max = ((3.0 * (F_target + adh_map)) / (4.0 * np.sqrt(R_nm) * np.maximum(E_star, 0.01))) ** (2.0 / 3.0)
    delta_max = np.clip(delta_max, 1.0, 45.0)

    # Approach (0..t_turn) & Retract (t_turn..n_pts)
    z_app = z_sep_nm[:t_turn]  # decreasing 120 -> 0
    z_ret = z_sep_nm[t_turn:]  # increasing 0 -> 120

    # Vectorized curve synthesis across (H, W)
    dm = delta_max[:, :, None]      # (H, W, 1)
    am = adh_map[:, :, None]        # (H, W, 1)
    es = E_star[:, :, None]         # (H, W, 1)
    vm = visco_map[:, :, None]      # (H, W, 1)

    # Indentation during approach: contact begins when z_sep < delta_max
    ind_app = np.maximum(0.0, dm - z_app[None, None, :])
    f_rep_app = (4.0 / 3.0) * es * np.sqrt(R_nm) * (ind_app ** 1.5)
    # Snap-in attractive dip just before contact
    snap_center = dm + 3.0
    f_snap = -0.35 * am * np.exp(-0.5 * ((z_app[None, None, :] - snap_center) / 3.0) ** 2)
    F_app = np.where(ind_app > 0, f_rep_app - 0.35 * am, f_snap)

    # Retract: viscoelastic unloading + pull-off adhesion neck
    z_pulloff = dm + 4.0 + 35.0 * vm
    ind_ret = np.maximum(0.0, dm - z_ret[None, None, :])
    f_rep_ret = (4.0 / 3.0) * es * np.sqrt(R_nm) * (ind_ret ** 1.5) * (1.0 - 0.25 * vm)
    f_pull = -am * np.exp(-0.5 * ((z_ret[None, None, :] - z_pulloff) / (4.5 + 15.0 * vm)) ** 2)
    F_ret = np.where(ind_ret > 0, f_rep_ret - am * (1.0 - ind_ret / (dm + 1e-6)), f_pull)

    F_cube[:, :, :t_turn] = F_app
    F_cube[:, :, t_turn:] = F_ret
    F_cube += rng.normal(0.0, noise_nN, size=F_cube.shape)

    name = f"Synthetic_K{k_true}" + ("_TipJump" if inject_tip_jump else "")
    return ForceVolumeCube(
        name=name,
        source_path="synthetic://polymer_blend",
        topography_nm=topo_nm,
        force_nN=F_cube,
        z_sep_nm=z_sep_nm,
        scan_size_um=(10.0, 10.0),
        spring_constant_n_m=0.286,
        deflection_sens_nm_v=136.3,
        tip_radius_nm=R_nm,
        ground_truth_labels=labels,
        ground_truth_k=k_true,
        metadata={"polymers": [str(p["name"]) for p in polymers], "inject_tip_jump": inject_tip_jump},
    )
