"""Cycle 1–2: Synthetic ground-truth K={1,2,3,4} + Tip-Jump stress benchmark & quick real NHF check."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forceseg.features import extract_nanomechanical_features
from forceseg.segment import segment_force_volume
from forceseg.synthetic_bench import generate_synthetic_polymer_cube


def main() -> None:
    out_dir = ROOT / "outputs" / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = [
        {"k_true": 1, "interphase_blur_px": 0.0, "inject_tip_jump": False, "seed": 101},
        {"k_true": 2, "interphase_blur_px": 1.4, "inject_tip_jump": False, "seed": 102},
        {"k_true": 3, "interphase_blur_px": 1.2, "inject_tip_jump": False, "seed": 103},
        {"k_true": 4, "interphase_blur_px": 1.0, "inject_tip_jump": False, "seed": 104},
        {"k_true": 1, "interphase_blur_px": 0.0, "inject_tip_jump": True, "seed": 105},
    ]

    rows = []
    for sc in scenarios:
        cube = generate_synthetic_polymer_cube(**sc)
        feat = extract_nanomechanical_features(cube)
        res = segment_force_volume(cube, feat)
        gt = cube.ground_truth_labels
        ari = 1.0 if (sc["k_true"] == 1 and res.estimated_k == 1) else float(adjusted_rand_score(gt.ravel(), res.labels.ravel()))
        nmi = 1.0 if (sc["k_true"] == 1 and res.estimated_k == 1) else float(normalized_mutual_info_score(gt.ravel(), res.labels.ravel()))
        flag_codes = [f["code"] for f in res.artifact_flags]
        row = {
            "scenario": cube.name,
            "k_true": sc["k_true"],
            "k_estimated": res.estimated_k,
            "k_exact": bool(res.estimated_k == sc["k_true"]),
            "k_votes": res.k_votes,
            "ARI": round(ari, 4),
            "NMI": round(nmi, 4),
            "silhouette": res.diagnostics["silhouette_at_k"],
            "interphase_pct": round(100.0 * res.diagnostics["interphase_fraction"], 2),
            "artifact_flags": flag_codes,
        }
        rows.append(row)
        print(
            f"[{cube.name:20s}] K_true={sc['k_true']} -> K_est={res.estimated_k} "
            f"(votes={res.k_votes}) | ARI={ari:.4f} | NMI={nmi:.4f} | flags={flag_codes}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "synthetic_benchmark.csv", index=False)
    (out_dir / "synthetic_benchmark.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {out_dir}")


if __name__ == "__main__":
    main()
