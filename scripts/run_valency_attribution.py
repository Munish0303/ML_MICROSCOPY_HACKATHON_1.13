"""Run live Valency MCP polymer attribution + closed-loop Tabor-parameter verification on real Nanosurf phases."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forceseg.valency_agent import run_valency_attribution_pipeline


def main() -> None:
    real_dir = ROOT / "outputs" / "real_run"
    summary_path = real_dir / "pipeline_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Run scripts/run_pipeline.py first ({summary_path} missing)")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    # Select the cleanest K=2 real Nanosurf PS-LDPE dataset (highest silhouette) for primary live attribution
    datasets = summary["datasets"]
    k2_datasets = [d for d in datasets if d["estimated_k"] == 2]
    target_ds = max(k2_datasets, key=lambda d: d["silhouette"]) if k2_datasets else max(datasets, key=lambda d: d["silhouette"])
    ds_name = target_ds["dataset"]
    phase_stats = [p for p in summary["phases"] if p["dataset"] == ds_name]

    print(f"=== Running Live Valency MCP Attribution on {ds_name} (K={target_ds['estimated_k']}) ===", flush=True)
    out_dir = real_dir / "valency_mcp"
    res = run_valency_attribution_pipeline(
        phase_stats=phase_stats,
        out_dir=out_dir,
        sample_hint="PS-LDPE polymer blend",
    )

    audit = res["audit"]
    print(f"Connection status : {audit['connection_status']}")
    print(f"Available tools   : {audit['available_tools']}")
    print(f"Queries executed  : {len(audit['query_results'])}")
    total_papers = sum(len(q.get("papers", [])) for q in audit["query_results"])
    print(f"Papers retrieved  : {total_papers}")
    for c in res["cards"]:
        print(
            f"  Phase {c['phase_id']} -> {c['top_candidate']} "
            f"(score={c['candidates'][0]['composite_score']:.3f}, "
            f"Tabor mu={c['measured']['tabor_mu']:.2f} [{c['measured']['contact_regime']}])"
        )
    print(f"\nSaved Valency MCP report, audit trail, and references.bib to {out_dir}")


if __name__ == "__main__":
    main()
