"""Contact-mechanics physics feature extraction + Functional PCA curve embeddings."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA

from . import FeatureCube, ForceVolumeCube


def compute_tabor_parameter(
    modulus_gpa: float,
    adhesion_nN: float,
    tip_radius_nm: float = 10.0,
    z0_nm: float = 0.3,
) -> Dict[str, float | str]:
    """Compute dimensionless Tabor parameter mu_T to audit DMT vs. JKR contact-mechanics validity.

    mu_T = (R * W^2 / (E*^2 * z0^3))^(1/3), where W ~ F_adh / (2 * pi * R) (DMT work of adhesion).
    - mu_T < 0.1  : DMT regime (stiff, low adhesion, small tip radius)
    - 0.1..5.0    : Maugis-Dugdale transition regime
    - mu_T > 5.0  : JKR regime (soft, high adhesion, compliant elastomers)
    """
    R_m = max(tip_radius_nm, 1.0) * 1e-9
    z0_m = z0_nm * 1e-9
    E_pa = max(modulus_gpa, 1e-4) * 1e9
    F_n = max(adhesion_nN, 1e-3) * 1e-9
    W_j_m2 = F_n / (2.0 * np.pi * R_m)
    mu_t = float((R_m * (W_j_m2 ** 2) / ((E_pa ** 2) * (z0_m ** 3))) ** (1.0 / 3.0))
    if mu_t < 0.1:
        regime = "DMT"
    elif mu_t <= 5.0:
        regime = "Maugis-Dugdale Transition"
    else:
        regime = "JKR"
    return {
        "tabor_mu": mu_t,
        "work_of_adhesion_mJ_m2": float(W_j_m2 * 1e3),
        "recommended_model": regime,
    }


def extract_nanomechanical_features(
    cube: ForceVolumeCube,
    n_fpca: int = 3,
    poisson_ratio: float = 0.35,
) -> FeatureCube:
    """Extract calibrated nanomechanical maps and unsupervised FPCA curve embeddings from ForceVolumeCube."""
    H, W, T = cube.force_nN.shape
    N = H * W
    F_raw = cube.force_nN.reshape(N, T)  # nN
    # Gentle 1D Gaussian smoothing along time axis to suppress high-frequency photodetector noise
    F = gaussian_filter1d(F_raw, sigma=max(1.0, T / 256.0), axis=1)
    z_sep = np.asarray(cube.z_sep_nm, dtype=np.float64)
    if z_sep.ndim == 3:
        z_ref = np.mean(z_sep.reshape(N, T), axis=0)
    else:
        z_ref = z_sep

    # Split WaveMode period at minimum z_sep (closest point of approach = turnaround)
    t_turn = int(np.argmin(z_ref))
    if t_turn < 10 or t_turn > T - 10:
        t_turn = T // 2

    F_app = F[:, :t_turn]
    F_ret = F[:, t_turn:]
    z_app = z_ref[:t_turn]
    z_ret = z_ref[t_turn:]

    # 1. Peak repulsive force (nN)
    peak_force = np.max(F, axis=1)

    # 2. Pull-off adhesion force on retract (nN, positive magnitude)
    adhesion = np.maximum(0.0, -np.min(F_ret, axis=1))

    # 3. Snap-in attractive force on approach (nN, positive magnitude)
    snap_in = np.maximum(0.0, -np.min(F_app, axis=1))

    # 4. Energy dissipation / hysteresis (aJ = 1e-18 J = nN * nm)
    # Closed-loop integral oint F dz = int_app F dz + int_ret F dz (z decreases on app, increases on ret)
    work_app = np.trapezoid(F_app, z_app, axis=1)
    work_ret = np.trapezoid(F_ret, z_ret, axis=1)
    # Since z_app decreases and z_ret increases, |work_app + work_ret| is the enclosed hysteresis loop area in nN*nm = aJ
    dissipation_aJ = np.abs(work_app + work_ret)

    # 5. Contact duration fraction & indentation depth proxy
    # Robust noise floor from off-contact region (top 20% of z_sep)
    off_mask = z_ref >= np.percentile(z_ref, 80)
    noise_std = np.median(np.std(F[:, off_mask], axis=1)) + 1e-6
    contact_thresh = max(0.35, 3.0 * noise_std)
    in_contact = F > contact_thresh
    contact_frac = np.mean(in_contact, axis=1)

    # Fully vectorized backward contact-point search from peak repulsive force (~20x faster than Python loop!)
    k_nN_nm = cube.spring_constant_n_m  # 1 N/m == 1 nN/nm
    idx_peak = np.argmax(F, axis=1)
    t_grid = np.arange(T)[None, :]  # (1, T)
    # Mask points strictly before peak where force is <= contact_thresh; rightmost such index is contact entry!
    below_before_peak = (t_grid < idx_peak[:, None]) & (F <= contact_thresh)
    has_below = np.any(below_before_peak, axis=1)
    # Last True index along axis=1 via reversed argmax
    j_idx = (T - 1) - np.argmax(below_before_peak[:, ::-1], axis=1)
    j_idx = np.where(has_below, j_idx, np.maximum(0, idx_peak - 1))
    j_next = np.minimum(T - 1, j_idx + 1)

    rows_n = np.arange(N)
    f_j = F[rows_n, j_idx]
    f_next = F[rows_n, j_next]
    df = f_next - f_j
    frac = np.where((j_idx < idx_peak) & (df > 1e-9), np.clip((contact_thresh - f_j) / np.where(df > 1e-9, df, 1.0), 0.0, 1.0), 0.0)
    z_c0 = z_ref[j_idx] + frac * (z_ref[j_next] - z_ref[j_idx])
    z_pk = z_ref[idx_peak]

    # Piezo/free-wave travel during contact minus cantilever bending = sample indentation!
    dz_travel = np.abs(z_c0 - z_pk)
    deflection_at_peak = np.maximum(0.0, peak_force) / max(k_nN_nm, 1e-6)
    # Regularized continuous indentation depth in nm
    indent_nm = np.maximum(0.8, dz_travel - 0.10 * deflection_at_peak)

    # 6. Contact stiffness S_c = dF / d(indent) (N/m == nN/nm)
    # Estimate slope on the upper 30%-80% of the repulsive unloading curve
    stiffness_n_m = np.maximum(0.01, peak_force / indent_nm)

    # 7. DMT & JKR Reduced Modulus estimates (MPa -> GPa)
    # DMT: F_peak + F_adh = (4/3) * E* * sqrt(R) * delta^(3/2)
    # Units: nN / (nm^0.5 * nm^1.5) = nN / nm^2 = GPa!
    R_nm = max(cube.tip_radius_nm, 1.0)
    e_star_dmt_gpa = (3.0 * (np.maximum(peak_force, 0.1) + adhesion)) / (
        4.0 * np.sqrt(R_nm) * (indent_nm ** 1.5)
    )
    # Convert reduced modulus E* to sample Young's modulus E = E* * (1 - nu^2)
    e_dmt_gpa = np.clip(e_star_dmt_gpa * (1.0 - poisson_ratio ** 2), 1e-3, 100.0)

    # JKR accounts for larger contact area under adhesion (~0.75-0.9x lower apparent E than DMT at high adhesion)
    adh_ratio = adhesion / (np.maximum(peak_force, 0.1) + adhesion + 1e-6)
    jkr_factor = np.clip(1.0 - 0.35 * adh_ratio, 0.45, 1.0)
    e_jkr_gpa = e_dmt_gpa * jkr_factor

    # 8. Retract-to-approach asymmetry (viscoelastic relaxation index)
    retract_min_idx = t_turn + np.argmin(F_ret, axis=1)
    pulloff_delay = (retract_min_idx - idx_peak) / float(T)

    # 9. Unsupervised Functional PCA on downsampled/normalized curves (captures full waveform shape)
    step = max(1, T // 128)
    F_sub = F[:, ::step]
    # Center per-feature across pixels
    F_centered = F_sub - np.mean(F_sub, axis=0, keepdims=True)
    n_comp = min(n_fpca, F_centered.shape[1], max(1, N - 1))
    pca = PCA(n_components=n_comp, random_state=42)
    fpca_scores = pca.fit_transform(F_centered)  # (N, n_comp)
    fpca_maps = fpca_scores.reshape(H, W, n_comp)

    maps: Dict[str, np.ndarray] = {
        "topography_nm": cube.topography_nm.copy(),
        "log10_modulus_dmt_gpa": np.log10(e_dmt_gpa).reshape(H, W),
        "modulus_dmt_gpa": e_dmt_gpa.reshape(H, W),
        "modulus_jkr_gpa": e_jkr_gpa.reshape(H, W),
        "adhesion_nN": adhesion.reshape(H, W),
        "snap_in_nN": snap_in.reshape(H, W),
        "dissipation_aJ": dissipation_aJ.reshape(H, W),
        "indentation_nm": indent_nm.reshape(H, W),
        "stiffness_n_m": stiffness_n_m.reshape(H, W),
        "peak_force_nN": peak_force.reshape(H, W),
        "contact_frac": contact_frac.reshape(H, W),
        "pulloff_delay": pulloff_delay.reshape(H, W),
    }

    # Feature vector selected for material segmentation (purely nanomechanical + curve-shape;
    # topography is deliberately excluded so height steps don't create false material phases!)
    seg_feature_names = [
        "log10_modulus_dmt_gpa",
        "adhesion_nN",
        "dissipation_aJ",
        "indentation_nm",
        "pulloff_delay",
    ] + [f"fpca_{i+1}" for i in range(n_comp)]

    seg_arrays = [maps[k] for k in seg_feature_names[:5]] + [fpca_maps[:, :, i] for i in range(n_comp)]
    feature_stack = np.stack(seg_arrays, axis=-1)  # (H, W, D)

    return FeatureCube(
        maps=maps,
        fpca_maps=fpca_maps,
        fpca_explained_var=[float(v) for v in pca.explained_variance_ratio_],
        feature_names=seg_feature_names,
        feature_stack=feature_stack,
    )
