"""Run ForceSeg-MCP across all real Nanosurf WaveMode (.nhf) datasets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forceseg.features import extract_nanomechanical_features
from forceseg.io_nanosurf import discover_nhf_files, load_nanosurf_nhf
from forceseg.segment import compute_trace_retrace_agreement, segment_force_volume
from forceseg.visualize import plot_phase_force_curves_and_k_selection, plot_segmentation_overview


def main() -> None:
    parser = argparse.ArgumentParser(description="ForceSeg-MCP real Nanosurf NHF pipeline")
    parser.add_argument("--data-root", type=str, default=str(ROOT / "data" / "raw"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "real_run"))
    parser.add_argument("--stride", type=int, default=4, help="Spatial stride (4 -> 128x128 from 512x512)")
    parser.add_argument("--segment", type=str, default="Forward", choices=["Forward", "Backward"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nhf_files = discover_nhf_files(args.data_root)
    if not nhf_files:
        raise FileNotFoundError(f"No .nhf files found under {args.data_root}")

    summary_rows = []
    all_phase_rows = []

    for fpath in nhf_files:
        print(f"\n=== Processing {fpath.name} (stride={args.stride}, Forward + Backward Trace-Retrace) ===", flush=True)
        cube = load_nanosurf_nhf(fpath, segment="Forward", stride=args.stride)
        feat = extract_nanomechanical_features(cube)
        res = segment_force_volume(cube, feat)

        # Zero-ground-truth self-validation: run independently on Backward (Retrace) channel!
        cube_bwd = load_nanosurf_nhf(fpath, segment="Backward", stride=args.stride)
        feat_bwd = extract_nanomechanical_features(cube_bwd)
        res_bwd = segment_force_volume(cube_bwd, feat_bwd)
        tr_metrics = compute_trace_retrace_agreement(res, res_bwd)

        ds_out = out_dir / fpath.stem
        ds_out.mkdir(parents=True, exist_ok=True)

        # Save figures
        plot_segmentation_overview(cube, feat, res, ds_out / "fig1_segmentation_overview.png")
        plot_phase_force_curves_and_k_selection(cube, res, ds_out / "fig2_phase_curves_k_selection.png")

        # Save arrays (including downsampled 32x32 128-pt force curves for click-any-pixel HTML explorer!)
        H_c, W_c, T_c = cube.force_nN.shape
        step_xy = max(1, H_c // 32)
        step_t = max(1, T_c // 128)
        np.savez_compressed(
            ds_out / "segmentation_arrays.npz",
            labels=res.labels,
            probabilities=res.probabilities,
            entropy_map=res.entropy_map,
            topography_nm=feat.maps["topography_nm"],
            modulus_dmt_gpa=feat.maps["modulus_dmt_gpa"],
            adhesion_nN=feat.maps["adhesion_nN"],
            dissipation_aJ=feat.maps["dissipation_aJ"],
            curves_grid_nN=cube.force_nN[::step_xy, ::step_xy, ::step_t].astype(np.float32),
            curves_z_nm=cube.z_sep_nm[::step_t].astype(np.float32),
        )

        # Save per-dataset JSON report
        report = {
            "dataset": fpath.name,
            "shape": list(res.labels.shape),
            "scan_size_um": list(cube.scan_size_um),
            "spring_constant_n_m": cube.spring_constant_n_m,
            "deflection_sens_nm_v": cube.deflection_sens_nm_v,
            "estimated_k": res.estimated_k,
            "estimated_k_raw": res.estimated_k_raw,
            "k_votes": res.k_votes,
            "trace_retrace": tr_metrics,
            "diagnostics": res.diagnostics,
            "phase_stats": res.phase_stats,
            "artifact_flags": res.artifact_flags,
        }
        (ds_out / "segmentation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        summary_rows.append(
            {
                "dataset": fpath.name,
                "estimated_k": res.estimated_k,
                "estimated_k_raw": res.estimated_k_raw,
                "k_bic": res.k_votes["bic"],
                "k_icl": res.k_votes["icl"],
                "k_dpgmm": res.k_votes["dpgmm"],
                "trace_retrace_ARI": tr_metrics["trace_retrace_ARI"],
                "trace_retrace_k_match": tr_metrics["k_consistent"],
                "silhouette": res.diagnostics["silhouette_at_k"],
                "min_mahalanobis": res.diagnostics["min_mahalanobis_at_k"],
                "interphase_pct": round(100.0 * res.diagnostics["interphase_fraction"], 2),
                "n_artifact_flags": len(res.artifact_flags),
            }
        )
        for st in res.phase_stats:
            row = {"dataset": fpath.name, **st}
            all_phase_rows.append(row)

        print(
            f"  -> K_phys = {res.estimated_k} (K_raw={res.estimated_k_raw}, votes={res.k_votes}) | "
            f"Trace-Retrace ARI={tr_metrics['trace_retrace_ARI']:.3f} (K_bwd={tr_metrics['k_backward']}) | "
            f"Sil={res.diagnostics['silhouette_at_k']:.3f} | "
            f"Flags={[fl['code'] for fl in res.artifact_flags]}"
        )
        for st in res.phase_stats:
            print(
                f"     Phase {st['phase_id']}: area={st['area_pct']:5.1f}%, "
                f"E_DMT={st['modulus_dmt_gpa_median']:.3f} GPa, E_JKR={st['modulus_jkr_gpa_median']:.3f} GPa, "
                f"F_adh={st['adhesion_nN_median']:.2f} nN, Diss={st['dissipation_aJ_median']:.1f} aJ, "
                f"Tabor mu={st['tabor_mu']:.2f} ({st['contact_regime']})"
            )

    pd.DataFrame(summary_rows).to_csv(out_dir / "real_dataset_summary.csv", index=False)
    pd.DataFrame(all_phase_rows).to_csv(out_dir / "all_phase_catalog.csv", index=False)
    (out_dir / "pipeline_summary.json").write_text(
        json.dumps({"datasets": summary_rows, "phases": all_phase_rows}, indent=2), encoding="utf-8"
    )
    print(f"\nCompleted {len(nhf_files)} real Nanosurf datasets -> {out_dir}")


if __name__ == "__main__":
    main()
