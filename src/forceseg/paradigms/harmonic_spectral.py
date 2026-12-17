"""Paradigm 1: Contact-Point-Free Multi-Harmonic & Cantilever Ring-Down Spectral Fingerprinting."""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

from .. import ForceVolumeCube
from ..segment import (
    _destripe_and_detrend_scanlines,
    _min_pairwise_mahalanobis,
    _robust_standardize,
    _spatial_potts_mrf_refine,
    compute_interior_mask,
)


def extract_multiharmonic_features(
    cube: ForceVolumeCube,
    n_harmonics: int = 10,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Extract contact-point-free WaveMode harmonics (1f..nf), phase lags, and post-pull-off ring-down energy.

    In Nanosurf WaveMode (f_drive ~ 4.9 kHz), tip-sample nonlinearity generates higher harmonics (2f..10f)
    and excites the cantilever eigenmode ring-down (f_0 ~ 77.8 kHz, harmonics ~13..24).
    - In-phase harmonic components -> conservative stiffness
    - Quadrature harmonic components -> viscoelastic dissipation
    - High-frequency ring-down power -> adhesion pull-off snap & damping
    Zero contact-point detection required!
    """
    H, W, T = cube.force_nN.shape
    N = H * W
    F = cube.force_nN.reshape(N, T)

    # Real FFT along one complete WaveMode cycle
    spec = np.fft.rfft(F, axis=1) / float(T)  # (N, T//2 + 1)
    max_h = min(n_harmonics, spec.shape[1] - 1)

    # Phase-invariant alignment relative to fundamental 1f phase (removes WaveMode drive phase offset `deg`!)
    phase_1f = np.angle(spec[:, 1])  # (N,)
    amps = np.abs(spec[:, 1 : max_h + 1])  # (N, max_h)
    # Relative complex harmonics rotated by n * phase_1f
    h_idx = np.arange(1, max_h + 1)[None, :]
    rot = np.exp(-1j * h_idx * phase_1f[:, None])
    aligned = spec[:, 1 : max_h + 1] * rot

    # Conservative (real/in-phase) and dissipative (imag/quadrature) projections of harmonics 2..6
    n_proj = min(5, max_h - 1)
    in_phase = np.real(aligned[:, 1 : 1 + n_proj])
    quadrature = np.imag(aligned[:, 1 : 1 + n_proj])

    # High-frequency cantilever ring-down band (harmonics 12..30, corresponding to ~58-147 kHz around f0=77.8 kHz)
    rd_lo = min(12, spec.shape[1] - 2)
    rd_hi = min(32, spec.shape[1])
    ringdown_power = np.sqrt(np.mean(np.abs(spec[:, rd_lo:rd_hi]) ** 2, axis=1))
    # Total harmonic distortion (THD = sqrt(sum_{n>=2} A_n^2) / A_1)
    thd = np.sqrt(np.sum(amps[:, 1:] ** 2, axis=1)) / (amps[:, 0] + 1e-6)

    # Focus on the 4 highest-SNR contact-point-free spectral invariants (fundamental, 2f/1f ratio, THD, 77.8kHz ring-down)
    a2_ratio = (amps[:, 1] / (amps[:, 0] + 1e-6)) if max_h >= 2 else np.zeros(N)
    feat_mat = np.column_stack(
        [
            np.log1p(amps[:, 0]),
            a2_ratio,
            thd,
            np.log1p(ringdown_power),
        ]
    )  # (N, 4)

    maps = {
        "harmonic_A1_nN": amps[:, 0].reshape(H, W),
        "harmonic_A2_nN": amps[:, 1].reshape(H, W) if max_h >= 2 else amps[:, 0].reshape(H, W),
        "harmonic_THD": thd.reshape(H, W),
        "ringdown_energy_nN": ringdown_power.reshape(H, W),
    }
    return feat_mat.reshape(H, W, -1), maps


def run_harmonic_spectral_segmentation(
    cube: ForceVolumeCube,
    k_max: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Segment a ForceVolumeCube purely from contact-point-free multi-harmonic & ring-down spectra."""
    feat_map, maps = extract_multiharmonic_features(cube)
    H, W, D = feat_map.shape
    Z_raw, _, _ = _robust_standardize(feat_map.reshape(-1, D))
    Z_clean = _destripe_and_detrend_scanlines(Z_raw.reshape(H, W, D), sigma_y=6.0)
    U = PCA(n_components=min(3, D), random_state=random_state).fit_transform(Z_clean.reshape(-1, D))
    interior = compute_interior_mask(U.reshape(H, W, -1), grad_percentile=65.0)
    U_int = U[interior.ravel()]

    rng = np.random.default_rng(random_state)
    fit_idx = rng.choice(U_int.shape[0], size=min(4000, U_int.shape[0]), replace=False)
    U_fit = U_int[fit_idx]

    best_k = 1
    best_icl = float("inf")
    best_gmm = None
    scores = {}
    for k in range(1, k_max + 1):
        gmm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=2e-3, n_init=2, random_state=random_state)
        gmm.fit(U_fit)
        bic = float(gmm.bic(U_fit))
        p = gmm.predict_proba(U_fit)
        icl = bic + 2.0 * float(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0))))
        maha = _min_pairwise_mahalanobis(gmm.means_, gmm.covariances_) if k > 1 else float("inf")
        min_w = float(np.min(gmm.weights_))
        sil = float(silhouette_score(U_fit[:1500], np.argmax(p[:1500], axis=1))) if k > 1 and len(np.unique(np.argmax(p[:1500], axis=1))) > 1 else 0.0
        valid = (k == 1) or (min_w >= 0.02 and maha >= 2.8 and (sil >= 0.34 or (maha >= 4.0 and sil >= 0.24)))
        scores[k] = {"icl": icl, "silhouette": round(sil, 4), "maha": round(float(maha if np.isfinite(maha) else 0.0), 2), "valid": valid}
        if valid and (k == 1 or (best_icl - icl) / len(U_fit) >= 0.30):
            best_icl = icl
            best_k = k
            best_gmm = gmm

    lp = best_gmm._estimate_weighted_log_prob(U).reshape(H, W, best_k)
    labels, probs = _spatial_potts_mrf_refine(lp, beta=1.2, n_iters=3)
    return {
        "paradigm": "MultiHarmonic_Spectral",
        "estimated_k": int(best_k),
        "labels": labels,
        "probabilities": probs,
        "harmonic_maps": maps,
        "scores": scores,
        "silhouette": scores[best_k]["silhouette"],
    }
