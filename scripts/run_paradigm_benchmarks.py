"""Run and benchmark all 6 novel force-spectroscopy paradigms on real Nanosurf WaveMode (.nhf) datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forceseg.features import extract_nanomechanical_features
from forceseg.io_nanosurf import discover_nhf_files, load_nanosurf_nhf
from forceseg.paradigms.compression_trifecta import run_compression_trifecta_ablation
from forceseg.paradigms.global_atlas import build_global_material_atlas
from forceseg.paradigms.harmonic_spectral import run_harmonic_spectral_segmentation
from forceseg.paradigms.superpixel_rag import run_superpixel_rag_segmentation
from forceseg.paradigms.trace_retrace_ssl import run_trace_retrace_ssl_segmentation
from forceseg.paradigms.unmixing_nmf import run_hyperspectral_unmixing
from forceseg.segment import segment_force_volume


def main() -> None:
    out_dir = ROOT / "outputs" / "paradigms"
    out_dir.mkdir(parents=True, exist_ok=True)

    nhf_files = discover_nhf_files(ROOT / "data" / "raw")
    if not nhf_files:
        raise FileNotFoundError("No Nanosurf .nhf files found in data/raw")

    # Primary real PS-LDPE scan (crisp K=2) + minority-droplet scan (09-00-56, ~4% PS droplets)
    primary_path = next((p for p in nhf_files if "12-57-24" in p.name), nhf_files[0])
    droplet_path = next((p for p in nhf_files if "09-00-56" in p.name), nhf_files[0])

    print(f"=== Loading Primary Real Nanosurf Scan: {primary_path.name} (Forward + Backward, 128x128) ===", flush=True)
    cube_f = load_nanosurf_nhf(primary_path, segment="Forward", stride=4)
    cube_b = load_nanosurf_nhf(primary_path, segment="Backward", stride=4)
    feat_f = extract_nanomechanical_features(cube_f)
    base_res = segment_force_volume(cube_f, feat_f)

    # Paradigm 1: Multi-Harmonic & Ring-Down Spectral Fingerprinting
    print("\n[Paradigm 1] Running Contact-Point-Free Multi-Harmonic Spectral Fingerprinting...", flush=True)
    p1 = run_harmonic_spectral_segmentation(cube_f)
    ari_p1 = float(adjusted_rand_score(base_res.labels.ravel(), p1["labels"].ravel()))
    print(f"  -> K_est={p1['estimated_k']}, Sil={p1['silhouette']:.3f}, ARI vs ForceSeg={ari_p1:.4f}")

    # Paradigm 2: Trace-Retrace Self-Supervised Contrastive Curve Encoder
    print("\n[Paradigm 2] Running Trace-Retrace Self-Supervised Contrastive SSL Encoder...", flush=True)
    p2 = run_trace_retrace_ssl_segmentation(cube_f, cube_b)
    ari_p2 = float(adjusted_rand_score(base_res.labels.ravel(), p2["labels"].ravel()))
    print(f"  -> K_est={p2['estimated_k']}, Sil={p2['silhouette']:.3f}, CanonCorrs={p2['canonical_correlations']}, ARI vs ForceSeg={ari_p2:.4f}")

    # Paradigm 3: Superpixel RAG + Eigengap (tested on BOTH primary scan AND 3-4% minority-droplet scan!)
    print("\n[Paradigm 3] Running Superpixel RAG + Eigengap on Primary & Minority-Droplet Scans...", flush=True)
    p3_prim = run_superpixel_rag_segmentation(cube_f, feat_f)
    ari_p3 = float(adjusted_rand_score(base_res.labels.ravel(), p3_prim["labels"].ravel()))
    print(f"  -> Primary: K_est={p3_prim['estimated_k']} (eigengap={p3_prim['k_eigengap']}), SP-Sil={p3_prim['superpixel_silhouette']:.3f}, ARI vs ForceSeg={ari_p3:.4f}")

    cube_drop = load_nanosurf_nhf(droplet_path, segment="Forward", stride=4)
    feat_drop = extract_nanomechanical_features(cube_drop)
    p3_drop = run_superpixel_rag_segmentation(cube_drop, feat_drop, n_superpixels=320)
    print(
        f"  -> Minority-Droplet ({droplet_path.name}): K_est={p3_drop['estimated_k']} "
        f"(eigengap={p3_drop['k_eigengap']}), SP-Sil={p3_drop['superpixel_silhouette']:.3f}, "
        f"Phase areas={[round(100*float(np.mean(p3_drop['labels']==k)), 1) for k in range(p3_drop['estimated_k'])]}%"
    )

    # Paradigm 4: Hyperspectral Unmixing (HySime + VCA Endmembers + Continuous Simplex Mixing Maps)
    print("\n[Paradigm 4] Running Hyperspectral Unmixing (HySime + VCA Simplex)...", flush=True)
    p4 = run_hyperspectral_unmixing(cube_f, k_override=base_res.estimated_k)
    ari_p4 = float(adjusted_rand_score(base_res.labels.ravel(), p4["labels"].ravel()))
    print(
        f"  -> HySime K={p4['k_hysime']} (SNR={p4['snr_db']} dB), Unmixing RMSE={p4['recon_rmse_nN']} nN, "
        f"Mean Interphase Mixing={p4['mean_mixing_index']:.3f}, Hard ARI vs ForceSeg={ari_p4:.4f}"
    )

    # Paradigm 5: Cross-Scan Global Material Atlas across ALL 7 Real Nanosurf .nhf Scans!
    print(f"\n[Paradigm 5] Building Cross-Scan Global Material Atlas across all {len(nhf_files)} real .nhf scans...", flush=True)
    all_cubes = [load_nanosurf_nhf(p, segment="Forward", stride=8) for p in nhf_files]
    all_feats = [extract_nanomechanical_features(c) for c in all_cubes]
    p5 = build_global_material_atlas(all_cubes, all_feats)
    print(f"  -> Global Atlas K={p5['global_k']}, Global Sil={p5['global_silhouette']:.3f}")
    atlas_df = pd.DataFrame(p5["scan_summaries"])
    print(atlas_df.to_string(index=False))
    atlas_df.to_csv(out_dir / "global_material_atlas_7scans.csv", index=False)

    # Paradigm 6: Nanosurf Trifecta Compression Ablation (1.13 + 1.14 + 1.15)
    print("\n[Paradigm 6] Running Nanosurf Trifecta (1.13 + 1.14 + 1.15) Compression Ablation...", flush=True)
    trifecta_rows = run_compression_trifecta_ablation(cube_f)
    trifecta_df = pd.DataFrame(trifecta_rows)
    print(trifecta_df.to_string(index=False))
    trifecta_df.to_csv(out_dir / "compression_trifecta_ablation.csv", index=False)

    # --- Figure 6: Visual Comparison of Paradigms 1–4 on Real Nanosurf PS-LDPE ---
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=140)
    axes[0, 0].imshow(p1["labels"], origin="lower", cmap="tab10", vmin=0, vmax=3)
    axes[0, 0].set_title(f"P1: Multi-Harmonic Spectral\nK={p1['estimated_k']} | ARI={ari_p1:.3f} (0 Contact-Pt Fit)", fontweight="bold", fontsize=10)

    axes[0, 1].imshow(p2["labels"], origin="lower", cmap="tab10", vmin=0, vmax=3)
    axes[0, 1].set_title(f"P2: Trace–Retrace Contrastive SSL\nK={p2['estimated_k']} | r1={p2['canonical_correlations'][0]:.2f} | ARI={ari_p2:.3f}", fontweight="bold", fontsize=10)

    axes[0, 2].imshow(p3_drop["labels"], origin="lower", cmap="tab10", vmin=0, vmax=3)
    axes[0, 2].set_title(f"P3: Superpixel RAG (3% Droplet Scan)\nK={p3_drop['estimated_k']} | SP-Sil={p3_drop['superpixel_silhouette']:.2f}", fontweight="bold", fontsize=10)

    im_mix = axes[1, 0].imshow(p4["abundance_maps"][:, :, 0], origin="lower", cmap="coolwarm", vmin=0, vmax=1)
    plt.colorbar(im_mix, ax=axes[1, 0], fraction=0.046, pad=0.04, label="Endmember 0 Fraction α₀")
    axes[1, 0].set_title(f"P4: Hyperspectral Simplex Unmixing\nContinuous Composition α₀(x,y) | RMSE={p4['recon_rmse_nN']:.2f} nN", fontweight="bold", fontsize=10)

    im_rd = axes[1, 1].imshow(p1["harmonic_maps"]["ringdown_energy_nN"], origin="lower", cmap="magma")
    plt.colorbar(im_rd, ax=axes[1, 1], fraction=0.046, pad=0.04, label="Ring-Down RMS (nN)")
    axes[1, 1].set_title("P1: Cantilever Ring-Down Band (77.8 kHz)\nPure Spectral Adhesion/Damping Contrast", fontweight="bold", fontsize=10)

    for k in range(p4["endmembers_nN"].shape[0]):
        axes[1, 2].plot(p4["z_sub_nm"], p4["endmembers_nN"][k], lw=2.0, label=f"VCA Endmember {k}")
    axes[1, 2].axhline(0, color="gray", ls=":", lw=0.8)
    axes[1, 2].set_xlabel("Z Separation Proxy (nm)")
    axes[1, 2].set_ylabel("Force F (nN)")
    axes[1, 2].set_title(f"P4: Pure VCA Endmember Force Curves\n(HySime K={p4['k_hysime']}, SNR={p4['snr_db']} dB)", fontweight="bold", fontsize=10)
    axes[1, 2].legend(fontsize=9)
    axes[1, 2].grid(alpha=0.25)

    fig.suptitle("ForceSeg-MCP — Multi-Paradigm Comparison on Real Nanosurf WaveMode PS–LDPE", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "fig6_six_paradigms_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 7: Paradigm 5 (7-Scan Global Material Atlas) & Paradigm 6 (Compression Trifecta) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=140)
    short_names = [s["dataset"].replace("fast_WNMA_self_adjust_air_PS-LDPE_", "")[:22] for s in p5["scan_summaries"]]
    bottom = np.zeros(len(short_names))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for k in range(p5["global_k"]):
        vals = np.array([s[f"global_phase_{k}_pct"] for s in p5["scan_summaries"]])
        ax1.barh(short_names, vals, left=bottom, color=colors[k % len(colors)], label=f"Global Material {k}")
        bottom += vals
    ax1.set_xlabel("Area Fraction (%)")
    ax1.set_title(f"P5: Cross-Scan Global Material Atlas (7 Scans, K_global={p5['global_k']})", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", alpha=0.25)

    x_pos = np.arange(len(trifecta_df))
    ax2.plot(x_pos, trifecta_df["seg_ARI_1_13"], "o-", color="#1f77b4", lw=2.3, label="1.13 Segmentation ARI")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(trifecta_df["mode"], rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylabel("Segmentation ARI vs. Full 612-pt Scan", color="#1f77b4")
    ax2.set_ylim(0.0, 1.08)
    ax2.grid(alpha=0.25)
    ax2_r = ax2.twinx()
    ax2_r.bar(x_pos, trifecta_df["curve_rmse_nN_1_14"], width=0.45, color="#ff7f0e", alpha=0.35, label="1.14 Curve RMSE (nN)")
    ax2_r.set_ylabel("Curve Reconstruction RMSE (nN)", color="#ff7f0e")
    ax2.set_title("P6: Nanosurf Trifecta (1.13 + 1.14 + 1.15) Compression Ablation", fontweight="bold")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_dir / "fig7_global_atlas_and_trifecta.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "primary_dataset": primary_path.name,
        "droplet_dataset": droplet_path.name,
        "paradigm_1_harmonic": {"k": p1["estimated_k"], "silhouette": p1["silhouette"], "ari_vs_forceseg": round(ari_p1, 4)},
        "paradigm_2_trace_retrace_ssl": {"k": p2["estimated_k"], "silhouette": p2["silhouette"], "canonical_corrs": p2["canonical_correlations"], "ari_vs_forceseg": round(ari_p2, 4)},
        "paradigm_3_superpixel_rag": {
            "primary_k": p3_prim["estimated_k"],
            "primary_ari": round(ari_p3, 4),
            "droplet_scan_k": p3_drop["estimated_k"],
            "droplet_scan_sp_sil": p3_drop["superpixel_silhouette"],
        },
        "paradigm_4_unmixing": {"k_hysime": p4["k_hysime"], "snr_db": p4["snr_db"], "recon_rmse_nN": p4["recon_rmse_nN"], "mean_mixing_index": p4["mean_mixing_index"], "ari_vs_forceseg": round(ari_p4, 4)},
        "paradigm_5_global_atlas": {"global_k": p5["global_k"], "global_silhouette": p5["global_silhouette"], "scans": p5["scan_summaries"]},
        "paradigm_6_compression_trifecta": trifecta_rows,
    }
    (out_dir / "paradigm_benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved all 6-paradigm benchmark outputs and figures to {out_dir}")


if __name__ == "__main__":
    main()
