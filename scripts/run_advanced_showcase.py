"""Run all 6 out-of-the-box advanced prototypes on real Nanosurf WaveMode (.nhf) datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forceseg.advanced.falsification_agent import run_hypothesis_falsification_loop
from forceseg.advanced.fusion_and_metrology import (
    extract_polymer_droplet_and_interphase_metrology,
    run_forceseg_fusion,
)
from forceseg.advanced.streaming_and_topology import (
    estimate_k_persistent_homology,
    run_streaming_early_stopping,
)
from forceseg.advanced.tip_forensics import run_24h_tip_forensics
from forceseg.features import extract_nanomechanical_features
from forceseg.io_nanosurf import discover_nhf_files, load_nanosurf_nhf
from forceseg.paradigms.harmonic_spectral import extract_multiharmonic_features
from forceseg.paradigms.superpixel_rag import run_superpixel_rag_segmentation
from forceseg.paradigms.trace_retrace_ssl import run_trace_retrace_ssl_segmentation
from forceseg.paradigms.unmixing_nmf import run_hyperspectral_unmixing
from forceseg.segment import compute_trace_retrace_agreement, segment_force_volume


def main() -> None:
    out_dir = ROOT / "outputs" / "advanced"
    out_dir.mkdir(parents=True, exist_ok=True)

    nhf_files = discover_nhf_files(ROOT / "data" / "raw")
    primary_path = next((p for p in nhf_files if "12-57-24" in p.name), nhf_files[0])
    drifted_path = next((p for p in nhf_files if "17-05-32" in p.name), nhf_files[0])

    print(f"=== [1 & 3] Running ForceSeg-Fusion Ensemble & Radial Interphase Metrology on {primary_path.name} ===", flush=True)
    cube_f = load_nanosurf_nhf(primary_path, segment="Forward", stride=4)
    cube_b = load_nanosurf_nhf(primary_path, segment="Backward", stride=4)
    feat_f = extract_nanomechanical_features(cube_f)
    res_f = segment_force_volume(cube_f, feat_f)
    _, harm_maps = extract_multiharmonic_features(cube_f, n_harmonics=8)

    p2_ssl = run_trace_retrace_ssl_segmentation(cube_f, cube_b)
    p3_rag = run_superpixel_rag_segmentation(cube_f, feat_f)
    p4_unmix = run_hyperspectral_unmixing(cube_f, k_override=2)

    fusion = run_forceseg_fusion(
        {
            "TraceRetrace_SSL": p2_ssl["labels"],
            "ForceSeg_Physics": res_f.labels,
            "Superpixel_RAG": p3_rag["labels"],
            "VCA_Unmixing": p4_unmix["labels"],
        },
        modulus_map_gpa=feat_f.maps["modulus_dmt_gpa"],
        weights={"TraceRetrace_SSL": 1.6, "ForceSeg_Physics": 1.2, "Superpixel_RAG": 1.0, "VCA_Unmixing": 0.8},
        anchor_key="TraceRetrace_SSL",
    )
    print(
        f"  -> Fusion Consensus: unanimous_bulk={fusion['unanimous_bulk_pct']}%, "
        f"high_disagreement={fusion['high_disagreement_pct']}%"
    )

    # Droplet & Radial Interphase Metrology on the razor-sharp Trace-Retrace SSL / Fusion PS droplet mask
    droplet_mask = p2_ssl["labels"] == int(np.argmin([np.mean(p2_ssl["labels"] == k) for k in range(p2_ssl["estimated_k"])]))
    metrology = extract_polymer_droplet_and_interphase_metrology(
        cube_f,
        feat_f,
        binary_droplet_mask=droplet_mask,
        unmixing_alpha_map=p4_unmix["abundance_maps"][:, :, 0],
        ringdown_map=harm_maps["ringdown_energy_nN"],
    )
    print(
        f"  -> Polymer Metrology: {metrology['n_droplets']} PS droplets | "
        f"median D = {metrology['diameter_median_nm']} nm (IQR {metrology['diameter_iqr_nm']} nm) | "
        f"circularity = {metrology['circularity_median']} | NN spacing = {metrology['nn_spacing_median_nm']} nm | "
        f"interphase width (15-85%) = {metrology['interphase_width_15_85_nm']} nm"
    )

    # Idea #6: 0D Persistent Homology (H0) Topology
    print("\n=== [6] Running Coordinate-Free 0D Persistent Homology (H0) K-Estimator ===", flush=True)
    topo_h0 = estimate_k_persistent_homology(feat_f)
    print(
        f"  -> H0 Persistent Homology: K_topo = {topo_h0['k_topological_H0']} | "
        f"top ratios vs noise floor = {topo_h0['persistence_ratios']}"
    )

    # Idea #5: Line-by-Line Online Streaming Early-Stopping
    print("\n=== [5] Running Real-Time Line-by-Line Online Streaming & Bayesian Early Stopping ===", flush=True)
    stream = run_streaming_early_stopping(cube_f, feat_f, ref_k=res_f.estimated_k, row_step=8, ci_tol_pct=4.0)
    print(
        f"  -> Early Stop at row {stream['early_stop_row']}/{stream['total_rows']} "
        f"(saved {stream['scan_time_saved_pct']}% scan time, K_stop={stream['stop_k']})"
    )

    # Idea #2: 24-Hour Chronological Tip-Wear Forensics across all 7 real .nhf scans
    print("\n=== [2] Running 24-Hour Chronological Tip-Wear Forensics across all 7 .nhf scans ===", flush=True)
    forensics_df = run_24h_tip_forensics(ROOT / "data" / "raw", stride=8)
    forensics_df.to_csv(out_dir / "tip_forensics_24h.csv", index=False)
    print(forensics_df[["elapsed_hours", "phase_angle_deg", "fov_um", "adhesion_median_nN", "ringdown_rms_nN", "tip_wear_index"]].to_string(index=False))

    # Idea #4: Closed-Loop Valency MCP Hypothesis Falsification on drifted K_raw=3 scan!
    print(f"\n=== [4] Running Closed-Loop Valency MCP Hypothesis Falsification on {drifted_path.name} ===", flush=True)
    c_df = load_nanosurf_nhf(drifted_path, segment="Forward", stride=4)
    c_db = load_nanosurf_nhf(drifted_path, segment="Backward", stride=4)
    f_df = extract_nanomechanical_features(c_df)
    f_db = extract_nanomechanical_features(c_db)
    r_df_raw = segment_force_volume(c_df, f_df, merge_tip_jumps=False)
    r_db_raw = segment_force_volume(c_db, f_db, merge_tip_jumps=False)
    tr_d = compute_trace_retrace_agreement(r_df_raw, r_db_raw)
    falsify = run_hypothesis_falsification_loop(c_df, f_df, r_df_raw, tr_d["trace_retrace_ARI"], out_dir)
    for v in falsify["verdicts"]:
        print(f"  [{v['verdict']:9s}] {v['hypothesis']} -> {v['test_metric']}")

    # --- Figure 8: ForceSeg-Fusion, Epistemic Disagreement, Radial Interphase Profile, & H0 Persistence ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=140)
    axes[0, 0].imshow(fusion["consensus_labels"], origin="lower", cmap="tab10", vmin=0, vmax=2)
    axes[0, 0].set_title(
        f"ForceSeg-Fusion Consensus (4 Orthogonal Paradigms)\n{fusion['unanimous_bulk_pct']:.1f}% Unanimous Bulk",
        fontweight="bold",
    )

    im_dis = axes[0, 1].imshow(fusion["epistemic_disagreement_map"], origin="lower", cmap="inferno", vmin=0, vmax=1)
    plt.colorbar(im_dis, ax=axes[0, 1], fraction=0.046, pad=0.04, label="Epistemic Disagreement")
    axes[0, 1].set_title(
        f"Multi-Paradigm Epistemic Disagreement Map\n({fusion['high_disagreement_pct']:.1f}% Artifact/Boundary Zones)",
        fontweight="bold",
    )

    rp = metrology["radial_profile"]
    r_nm = np.array(rp["r_nm"])
    a_vals = np.array([np.nan if x is None else x for x in rp["alpha"]])
    rd_vals = np.array([np.nan if x is None else x for x in rp["ringdown_nN"]])
    axes[1, 0].plot(r_nm, a_vals, "o-", color="#1f77b4", lw=2.2, label="VCA Endmember α(r)")
    axes[1, 0].axvline(0, color="#d62728", ls="--", lw=1.5, label="Droplet Boundary (r = 0)")
    axes[1, 0].set_xlabel("Signed Distance from PS Droplet Interface r (nm)")
    axes[1, 0].set_ylabel("Unmixing Composition Fraction α(r)", color="#1f77b4")
    axes[1, 0].grid(alpha=0.25)
    ax_r = axes[1, 0].twinx()
    ax_r.plot(r_nm, rd_vals, "s--", color="#ff7f0e", lw=1.8, label="77.8 kHz Ring-Down (nN)")
    ax_r.set_ylabel("Cantilever Ring-Down RMS (nN)", color="#ff7f0e")
    axes[1, 0].set_title(
        f"Radial Interphase Metrology ({metrology['n_droplets']} PS Droplets, D={metrology['diameter_median_nm']} nm)\n"
        f"Interphase Width δ = {metrology['interphase_width_15_85_nm']} nm",
        fontweight="bold",
    )
    l1, lb1 = axes[1, 0].get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    axes[1, 0].legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8)

    # Panel 4: 0D Persistent Homology (H0) Barcode
    ratios = topo_h0["persistence_ratios"]
    bar_cols = ["#d62728" if r >= 2.2 else "#64748b" for r in ratios]
    axes[1, 1].barh(range(len(ratios))[::-1], ratios, color=bar_cols, edgecolor="#111")
    axes[1, 1].axvline(2.2, color="#d62728", ls="--", lw=1.6, label="Topological Gap Threshold (2.2× noise)")
    axes[1, 1].set_yticks(range(len(ratios))[::-1])
    axes[1, 1].set_yticklabels([f"H₀ Split {i+1}" for i in range(len(ratios))])
    axes[1, 1].set_xlabel("MST Persistence Lifetime / Intra-Cluster Noise Floor")
    axes[1, 1].set_title(f"0D Persistent Homology (H₀) Barcode\nCoordinate-Free Estimate: K_topo = {topo_h0['k_topological_H0']}", fontweight="bold")
    axes[1, 1].legend(fontsize=8.5, loc="lower right")
    axes[1, 1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_dir / "fig8_fusion_metrology_topology.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 9: 24-Hour Tip-Wear Forensics + Line-by-Line Streaming Early Stopping ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=140)
    ax1.plot(forensics_df["elapsed_hours"], forensics_df["adhesion_median_nN"], "o-", color="#d62728", lw=2.2, label="Median Pull-Off Adhesion (nN)")
    ax1.set_xlabel("Elapsed Experimental Time (hours)")
    ax1.set_ylabel("Median Adhesion (nN)", color="#d62728")
    ax1.grid(alpha=0.25)
    ax1_r = ax1.twinx()
    ax1_r.plot(forensics_df["elapsed_hours"], forensics_df["tip_wear_index"], "s--", color="#1f77b4", lw=2.0, label="Composite Tip-Wear Index")
    ax1_r.set_ylabel("Tip-Wear / Drift Index", color="#1f77b4")
    ax1.set_title("24-Hour Chronological Probe Forensics (All 7 Nanosurf .nhf Scans)", fontweight="bold")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.5)

    sh = pd.DataFrame(stream["history"])
    ax2.plot(sh["scan_progress_pct"], sh["minority_phase_pct"], "o-", color="#2ca02c", lw=2.2, label="Minority Phase Fraction (%)")
    ax2.fill_between(
        sh["scan_progress_pct"],
        sh["minority_phase_pct"] - sh["ci95_half_width_pct"],
        sh["minority_phase_pct"] + sh["ci95_half_width_pct"],
        color="#2ca02c",
        alpha=0.2,
        label="Row-Bootstrap 95% CI",
    )
    stop_pct = 100.0 * stream["early_stop_row"] / float(stream["total_rows"])
    ax2.axvline(stop_pct, color="#d62728", ls="--", lw=2.0, label=f"Early Stop ({stop_pct:.0f}% scanned, {stream['scan_time_saved_pct']:.0f}% saved)")
    ax2.set_xlabel("Live Scan Progress (% of lines acquired)")
    ax2.set_ylabel("Estimated Minority Phase Area (%)")
    ax2.set_title(f"Line-by-Line Online Streaming & Early Stopping (K_stop={stream['stop_k']})", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_dir / "fig9_forensics_streaming_falsification.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "fusion": {k: v for k, v in fusion.items() if not isinstance(v, np.ndarray)},
        "metrology": {k: v for k, v in metrology.items() if k != "diameters_nm"},
        "topology_h0": topo_h0,
        "streaming_early_stop": {k: v for k, v in stream.items() if k != "history"},
        "tip_forensics_24h": forensics_df.to_dict(orient="records"),
        "hypothesis_falsification": falsify,
    }
    (out_dir / "advanced_showcase_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all 6 out-of-the-box advanced showcase outputs to {out_dir}")


if __name__ == "__main__":
    main()
