"""Publication-quality matplotlib visualizations for ForceSeg-MCP."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import FeatureCube, ForceVolumeCube, SegmentationResult


PHASE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def plot_segmentation_overview(
    cube: ForceVolumeCube,
    feat: FeatureCube,
    res: SegmentationResult,
    out_path: str | Path,
) -> None:
    """6-panel diagnostic overview: Topography, Modulus, Adhesion, Dissipation, Segmentation, Entropy."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2), dpi=140)
    extent = [0, cube.scan_size_um[0], 0, cube.scan_size_um[1]]

    panels = [
        (axes[0, 0], feat.maps["topography_nm"], "Topography (nm)", "afmhot"),
        (axes[0, 1], feat.maps["log10_modulus_dmt_gpa"], "log10(DMT Modulus [GPa])", "viridis"),
        (axes[0, 2], feat.maps["adhesion_nN"], "Pull-Off Adhesion (nN)", "magma"),
        (axes[1, 0], feat.maps["dissipation_aJ"], "Energy Dissipation (aJ)", "plasma"),
    ]
    for ax, img, title, cmap in panels:
        lo, hi = np.nanpercentile(img, [2, 98])
        im = ax.imshow(img, origin="lower", extent=extent, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("X (µm)")
        ax.set_ylabel("Y (µm)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 5: Material segmentation map
    K = res.estimated_k
    cmap_seg = matplotlib.colors.ListedColormap(PHASE_COLORS[: max(K, 1)])
    im_seg = axes[1, 1].imshow(
        res.labels, origin="lower", extent=extent, cmap=cmap_seg, vmin=-0.5, vmax=max(K, 1) - 0.5
    )
    cbar = plt.colorbar(im_seg, ax=axes[1, 1], ticks=list(range(K)), fraction=0.046, pad=0.04)
    cbar.set_label("Material Phase ID")
    axes[1, 1].set_title(
        f"Segmented Materials (K = {K} | BIC:{res.k_votes['bic']} ICL:{res.k_votes['icl']} DP:{res.k_votes['dpgmm']})",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[1, 1].set_xlabel("X (µm)")
    axes[1, 1].set_ylabel("Y (µm)")

    # Panel 6: Normalized Shannon Entropy (Interphase & Uncertainty Map)
    im_ent = axes[1, 2].imshow(res.entropy_map, origin="lower", extent=extent, cmap="inferno", vmin=0.0, vmax=1.0)
    plt.colorbar(im_ent, ax=axes[1, 2], fraction=0.046, pad=0.04, label="Norm. Entropy H")
    axes[1, 2].set_title(
        f"Boundary / Interphase Uncertainty ({100*res.diagnostics['interphase_fraction']:.1f}% interphase)",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[1, 2].set_xlabel("X (µm)")
    axes[1, 2].set_ylabel("Y (µm)")

    fig.suptitle(f"ForceSeg-MCP — {cube.name} ({cube.segment_name}, {cube.force_nN.shape[0]}×{cube.force_nN.shape[1]})", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_phase_force_curves_and_k_selection(
    cube: ForceVolumeCube,
    res: SegmentationResult,
    out_path: str | Path,
) -> None:
    """2-panel figure: (Left) Mean ± IQR WaveMode force-distance curves per phase; (Right) BIC/ICL & Silhouette vs K."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=140)
    H, W, T = cube.force_nN.shape
    F = cube.force_nN.reshape(-1, T)
    z = cube.z_sep_nm if cube.z_sep_nm.ndim == 1 else np.mean(cube.z_sep_nm.reshape(-1, T), axis=0)
    lbl = res.labels.ravel()
    t_turn = int(np.argmin(z))

    for st in res.phase_stats:
        k = st["phase_id"]
        mk = lbl == k
        if not np.any(mk):
            continue
        f_med = np.median(F[mk], axis=0)
        f_q25 = np.percentile(F[mk], 25, axis=0)
        f_q75 = np.percentile(F[mk], 75, axis=0)
        col = PHASE_COLORS[k % len(PHASE_COLORS)]
        label_txt = (
            f"Phase {k} ({st['area_pct']:.1f}%): E={st['modulus_dmt_gpa_median']:.2f} GPa, "
            f"F_adh={st['adhesion_nN_median']:.1f} nN, μ_T={st['tabor_mu']:.2f}"
        )
        # Plot approach (dashed) and retract (solid) vs separation z
        ax1.plot(z[:t_turn], f_med[:t_turn], linestyle="--", color=col, alpha=0.65, lw=1.3)
        ax1.plot(z[t_turn:], f_med[t_turn:], linestyle="-", color=col, lw=2.2, label=label_txt)
        ax1.fill_between(z[t_turn:], f_q25[t_turn:], f_q75[t_turn:], color=col, alpha=0.16)

    ax1.axhline(0.0, color="gray", lw=0.8, ls=":")
    ax1.set_xlabel("Tip–Sample Z Separation Proxy (nm)")
    ax1.set_ylabel("Interaction Force F (nN)")
    ax1.set_title("Phase-Resolved Force–Distance Curves (solid=retract, dashed=approach)", fontweight="bold")
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.grid(alpha=0.25)

    # Right panel: Model selection curves (ICL & Silhouette vs K)
    ks = sorted(res.k_scores.keys())
    icls = [res.k_scores[k]["icl"] for k in ks]
    sils = [res.k_scores[k]["silhouette"] for k in ks]
    ax2.plot(ks, icls, "o-", color="#1f77b4", lw=2.0, label="ICL (lower = better)")
    ax2.axvline(res.estimated_k, color="#d62728", ls="--", lw=1.8, label=f"Selected K = {res.estimated_k}")
    ax2.set_xlabel("Number of Material Phases K")
    ax2.set_ylabel("Integrated Completed Likelihood (ICL)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_xticks(ks)
    ax2.grid(alpha=0.25)

    ax2_r = ax2.twinx()
    ax2_r.plot(ks, sils, "s--", color="#2ca02c", lw=1.8, label="Silhouette Score")
    ax2_r.set_ylabel("Interior Silhouette Score", color="#2ca02c")
    ax2_r.tick_params(axis="y", labelcolor="#2ca02c")
    ax2_r.set_ylim(-0.05, 1.0)
    ax2.set_title("Boundary-Eroded Unknown-K Model Selection", fontweight="bold")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8.5)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
