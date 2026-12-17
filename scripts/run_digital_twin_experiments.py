"""Run Official DTMicroscope Stress Test (Track 1) + Autonomous Active Force-Mapping Agent (Track 2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forceseg.active_mapping import run_active_force_mapping_benchmark
from forceseg.dt_twin import run_dt_stress_test
from forceseg.features import extract_nanomechanical_features
from forceseg.io_nanosurf import discover_nhf_files, load_nanosurf_nhf
from forceseg.nanosurf_adapter import NanosurfLiveBridge, NanosurfScanConfig
from forceseg.segment import segment_force_volume
from forceseg.synthetic_bench import generate_synthetic_polymer_cube


def _plot_dt_results(stress_df: pd.DataFrame, active_res: dict, ref_labels: np.ndarray, out_dir: Path) -> None:
    # Figure 3: DTMicroscope Artefact Stress Test
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=140)
    colors = ["#2ca02c" if ok else "#d62728" for ok in stress_df["k_preserved"]]
    bars = ax.bar(range(len(stress_df)), stress_df["ARI_vs_ref"], color=colors, edgecolor="#222", alpha=0.88)
    ax.set_xticks(range(len(stress_df)))
    ax.set_xticklabels(stress_df["regime"], rotation=25, ha="right", fontsize=9.5)
    ax.set_ylabel("Segmentation ARI vs. Clean Reference")
    ax.set_ylim(0, 1.12)
    ax.set_title("Official pycroscopy/DTMicroscope Artefact Stress Test (Green = Exact K Preserved)", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for bar, (_, row) in zip(bars, stress_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.02,
            f"K={row['estimated_k']}\n{row['ARI_vs_ref']:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    plt.tight_layout()
    fig.savefig(out_dir / "fig3_dt_stress_test.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Autonomous Active Force-Spectroscopy Agent vs Uniform & Random Baselines
    hist = pd.DataFrame(active_res["history"])
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=140)

    ax1.plot(hist["frac_pct"], hist["ARI_active"], "o-", color="#1f77b4", lw=2.3, label="ForceSeg Active Agent (Entropy+Dist)")
    ax1.plot(hist["frac_pct"], hist["ARI_uniform"], "s--", color="#ff7f0e", lw=1.8, label="Uniform Grid Baseline")
    ax1.plot(hist["frac_pct"], hist["ARI_random"], "^:", color="#7f7f7f", lw=1.6, label="Random Sampling Baseline")
    ax1.set_xlabel("Fraction of Force Curves Acquired (%)")
    ax1.set_ylabel("Segmentation ARI vs. Full Dense Scan")
    ax1.set_title("Active Sparse Force-Mapping Efficiency", fontweight="bold")
    ax1.legend(fontsize=8.5, loc="lower right")
    ax1.grid(alpha=0.25)

    ax2.imshow(ref_labels, origin="lower", cmap="tab10", vmin=0, vmax=max(2, active_res["K"]))
    coords = active_res["sampled_coords"]
    ax2.scatter(coords[:, 1], coords[:, 0], s=5, c="white", edgecolors="black", linewidths=0.3, alpha=0.85)
    ax2.set_title(
        f"Active Sampling Pattern ({hist['frac_pct'].iloc[-1]:.1f}% curves,\n{hist['time_saved_pct'].iloc[-1]:.1f}% scan time saved)",
        fontweight="bold",
    )
    ax2.set_xlabel("X pixel")
    ax2.set_ylabel("Y pixel")

    ax3.imshow(active_res["final_active_labels"], origin="lower", cmap="tab10", vmin=0, vmax=max(2, active_res["K"]))
    ax3.set_title(f"Reconstructed Map (ARI = {hist['ARI_active'].iloc[-1]:.3f})", fontweight="bold")
    ax3.set_xlabel("X pixel")
    ax3.set_ylabel("Y pixel")

    plt.tight_layout()
    fig.savefig(out_dir / "fig4_active_force_mapping.png", bbox_inches="tight")
    plt.close(fig)


def _export_active_gif(active_res: dict, ref_labels: np.ndarray, out_gif: Path, title_prefix: str) -> None:
    """Export an animated GIF showing the autonomous DTMicroscope agent tracing polymer boundaries step by step."""
    hist = active_res["history"]
    coords = active_res["sampled_coords"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=110)

    def update(frame_idx: int):
        ax1.clear()
        ax2.clear()
        step = hist[frame_idx]
        m = step["n_curves"]
        ax1.imshow(ref_labels, origin="lower", cmap="tab10", vmin=0, vmax=max(2, active_res["K"]))
        ax1.scatter(coords[:m, 1], coords[:m, 0], s=6, c="white", edgecolors="black", linewidths=0.35, alpha=0.9)
        ax1.set_title(f"{title_prefix}\nCurves: {m} ({step['frac_pct']:.1f}%) | Saved: {step['time_saved_pct']:.1f}%", fontweight="bold", fontsize=10)
        ax1.set_xlabel("X px")
        ax1.set_ylabel("Y px")

        xs = [h["frac_pct"] for h in hist[: frame_idx + 1]]
        ax2.plot(xs, [h["ARI_active"] for h in hist[: frame_idx + 1]], "o-", color="#1f77b4", lw=2.2, label="Active Agent")
        ax2.plot(xs, [h["ARI_uniform"] for h in hist[: frame_idx + 1]], "s--", color="#ff7f0e", lw=1.7, label="Uniform")
        ax2.plot(xs, [h["ARI_random"] for h in hist[: frame_idx + 1]], "^:", color="#7f7f7f", lw=1.5, label="Random")
        ax2.set_xlim(0, hist[-1]["frac_pct"] + 1.0)
        ax2.set_ylim(0.5, 1.02)
        ax2.set_xlabel("Force Curves Acquired (%)")
        ax2.set_ylabel("Segmentation ARI")
        ax2.set_title(f"Live Convergence (ARI = {step['ARI_active']:.3f})", fontweight="bold", fontsize=10)
        ax2.legend(loc="lower right", fontsize=8.5)
        ax2.grid(alpha=0.25)

    anim = FuncAnimation(fig, update, frames=len(hist), interval=550, repeat=True)
    anim.save(out_gif, writer=PillowWriter(fps=2))
    plt.close(fig)


def main() -> None:
    out_dir = ROOT / "outputs" / "digital_twin"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Run Track 1 & Track 2 on clean synthetic K=2 PS-LDPE ground truth (exact ARI evaluation)
    print("=== DTMicroscope Track 1 & 2 on Calibrated Synthetic PS-LDPE (K=2) ===", flush=True)
    syn_cube = generate_synthetic_polymer_cube(k_true=2, shape=(64, 64), seed=102)
    syn_feat = extract_nanomechanical_features(syn_cube)
    syn_ref = segment_force_volume(syn_cube, syn_feat)

    stress_csv = out_dir / "dt_stress_test_synthetic.csv"
    if "--reuse-stress" in sys.argv and stress_csv.exists():
        stress_df = pd.read_csv(stress_csv)
    else:
        stress_df = run_dt_stress_test(syn_cube, syn_feat, syn_ref)
        stress_df.to_csv(stress_csv, index=False)
    print(stress_df.to_string(index=False))

    active_syn = run_active_force_mapping_benchmark(
        syn_cube, syn_feat, syn_ref, init_frac=0.03, max_frac=0.16, batch_size=50, seed=42
    )
    pd.DataFrame(active_syn["history"]).to_csv(out_dir / "active_mapping_synthetic.csv", index=False)
    _plot_dt_results(stress_df, active_syn, syn_ref.labels, out_dir)
    _export_active_gif(active_syn, syn_ref.labels, out_dir / "active_agent_force_mapping.gif", "DTMicroscope Active Agent (PS-LDPE)")
    print("\nActive Mapping (Synthetic PS-LDPE) final step:", active_syn["history"][-1])

    # 2. Also run Active Sparse Force-Mapping directly on a verified K=2 REAL Nanosurf .nhf dataset (128x128)!
    nhf_files = discover_nhf_files(ROOT / "data" / "raw")
    if nhf_files:
        real_path = next((p for p in nhf_files if "12-57-24" in p.name), nhf_files[0])
        print(f"\n=== DTMicroscope Active Mapping on REAL Nanosurf NHF (128x128): {real_path.name} ===", flush=True)
        real_cube = load_nanosurf_nhf(real_path, segment="Forward", stride=4)  # 128x128 verified K=2 PS-LDPE!
        real_feat = extract_nanomechanical_features(real_cube)
        real_ref = segment_force_volume(real_cube, real_feat)
        active_real = run_active_force_mapping_benchmark(
            real_cube, real_feat, real_ref, init_frac=0.025, max_frac=0.14, batch_size=220, seed=42
        )
        pd.DataFrame(active_real["history"]).to_csv(out_dir / "active_mapping_real_nhf.csv", index=False)
        # Dedicated real-Nanosurf active-mapping figure
        hist_r = pd.DataFrame(active_real["history"])
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=140)
        ax1.plot(hist_r["frac_pct"], hist_r["ARI_active"], "o-", color="#1f77b4", lw=2.3, label="ForceSeg Active Agent")
        ax1.plot(hist_r["frac_pct"], hist_r["ARI_uniform"], "s--", color="#ff7f0e", lw=1.8, label="Uniform Grid")
        ax1.plot(hist_r["frac_pct"], hist_r["ARI_random"], "^:", color="#7f7f7f", lw=1.6, label="Random Sampling")
        ax1.set_xlabel("Force Curves Acquired (%)")
        ax1.set_ylabel("Segmentation ARI vs. Full 128×128 Scan")
        ax1.set_title(f"Real Nanosurf PS-LDPE Active Mapping (K={real_ref.estimated_k})", fontweight="bold")
        ax1.legend(fontsize=8.5, loc="lower right")
        ax1.grid(alpha=0.25)
        ax2.imshow(real_ref.labels, origin="lower", cmap="tab10", vmin=0, vmax=max(2, real_ref.estimated_k))
        c_r = active_real["sampled_coords"]
        ax2.scatter(c_r[:, 1], c_r[:, 0], s=2.5, c="white", edgecolors="black", linewidths=0.2, alpha=0.8)
        ax2.set_title(f"Real PS-LDPE Active Samples ({hist_r['frac_pct'].iloc[-1]:.1f}%, {hist_r['time_saved_pct'].iloc[-1]:.1f}% saved)", fontweight="bold")
        ax3.imshow(active_real["final_active_labels"], origin="lower", cmap="tab10", vmin=0, vmax=max(2, real_ref.estimated_k))
        ax3.set_title(f"Reconstructed PS-LDPE (ARI = {hist_r['ARI_active'].iloc[-1]:.3f})", fontweight="bold")
        plt.tight_layout()
        fig.savefig(out_dir / "fig5_active_mapping_real_nhf.png", bbox_inches="tight")
        plt.close(fig)
        print("Active Mapping (Real Nanosurf NHF) final step:", active_real["history"][-1])

        # Demonstrate live-ready Nanosurf PyPI bridge (dry-run command export)
        bridge = NanosurfLiveBridge(dry_run=True)
        bridge.configure_wavemode_scan(NanosurfScanConfig(scan_size_um=real_cube.scan_size_um[0]))
        coords_um = [
            (
                float(x / max(real_cube.topography_nm.shape[1] - 1, 1) * real_cube.scan_size_um[0]),
                float(y / max(real_cube.topography_nm.shape[0] - 1, 1) * real_cube.scan_size_um[1]),
            )
            for y, x in active_real["sampled_coords"]
        ]
        bridge_out = bridge.execute_sparse_spectroscopy_points(coords_um)
        (out_dir / "nanosurf_live_commands.json").write_text(
            json.dumps({"bridge_summary": bridge_out, "command_log": bridge.command_log}, indent=2),
            encoding="utf-8",
        )

    summary = {
        "stress_test": stress_df.to_dict(orient="records"),
        "active_synthetic_final": active_syn["history"][-1],
        "active_real_final": active_real["history"][-1] if nhf_files else None,
    }
    (out_dir / "digital_twin_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all Digital Twin results to {out_dir}")


if __name__ == "__main__":
    main()
