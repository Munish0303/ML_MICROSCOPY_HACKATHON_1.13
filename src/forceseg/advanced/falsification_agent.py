"""Idea #4: Closed-Loop 'Hypothesize -> Falsify' Scientific Co-Scientist (Live Valency MCP + Quantitative Tests)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.stats import spearmanr

from .. import FeatureCube, ForceVolumeCube, SegmentationResult
from ..valency_agent import ValencyQuerySpec, execute_valency_mcp_async


def run_hypothesis_falsification_loop(
    cube: ForceVolumeCube,
    feat: FeatureCube,
    res_raw: SegmentationResult,
    trace_retrace_ari: float,
    out_dir: str | Path,
) -> Dict[str, Any]:
    """When an extra apparent phase appears (K_raw > 2), query live Valency MCP for physical hypotheses
    and run 4 quantitative falsification tests directly on the real Nanosurf scan!"""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Query Live Valency MCP for literature hypotheses explaining extra apparent phases in PS-LDPE AFM
    queries = [
        ValencyQuerySpec(
            query_id="Q_FALSIFY_H1",
            stage="falsification",
            target_id="H1_LAMELLAE",
            tool_name="semantic_search_papers",
            arguments={
                "query": "AFM nanomechanical mapping semi-crystalline amorphous lamellae polyethylene LDPE third phase",
                "limit": 4,
            },
            scientific_rationale="Check literature for crystalline vs amorphous sub-phases in LDPE.",
        ),
        ValencyQuerySpec(
            query_id="Q_FALSIFY_H2",
            stage="falsification",
            target_id="H2_INTERPHASE_SUBSTRATE",
            tool_name="semantic_search_papers",
            arguments={
                "query": "AFM polymer blend interphase width tip convolution substrate stiffening thin film artifact",
                "limit": 4,
            },
            scientific_rationale="Check literature for tip-convolved interphase and thin-film substrate stiffening artifacts.",
        ),
    ]
    audit = asyncio.run(execute_valency_mcp_async(queries))

    # 2. Quantitative falsification metrics computed directly on the scan
    labels = res_raw.labels
    H, W = labels.shape
    K = res_raw.estimated_k_raw
    topo = feat.maps["topography_nm"]
    mod = feat.maps["modulus_dmt_gpa"]

    # Metric A: Max horizontal tip-jump step R^2 across raw phases
    tip_flags = [f for f in res_raw.artifact_flags if f["code"] == "TIP_JUMP_BANDING_WARNING"]
    max_step_r2 = max((float(f.get("step_r2", 0.0)) for f in tip_flags), default=0.0)
    # Also compute direct row-split R^2 on the smallest/intermediate phase
    if max_step_r2 == 0.0 and K >= 2:
        for k in range(K):
            rf = np.mean(labels == k, axis=1)
            tv = float(np.var(rf)) + 1e-9
            for r in range(max(4, H // 8), min(H - 4, 7 * H // 8)):
                pred = np.where(np.arange(H) < r, np.mean(rf[:r]), np.mean(rf[r:]))
                r2 = 1.0 - float(np.mean((rf - pred) ** 2)) / tv
                if r2 > max_step_r2:
                    max_step_r2 = r2

    # Metric B: Interphase boundary-adjacency fraction (is an intermediate phase concentrated along boundaries?)
    boundary_adj_frac = 0.0
    if K >= 3:
        # Check intermediate phase (phase 1) adjacency to phase 0 AND phase 2
        m_mid = labels == 1
        d0 = binary_dilation(labels == 0, iterations=2)
        d2 = binary_dilation(labels == 2, iterations=2)
        if np.any(m_mid):
            boundary_adj_frac = float(np.mean((d0 | d2)[m_mid]))

    # Metric C: Thin-film substrate stiffening correlation |Spearman(modulus, height)|
    rho_h_e = float(abs(spearmanr(topo.ravel(), mod.ravel()).statistic))
    if not np.isfinite(rho_h_e):
        rho_h_e = 0.0

    # 3. Evaluate all 4 hypotheses transparently
    papers_h1 = [p["title"] + f" ({p['doi_or_arxiv']})" for q in audit.get("query_results", []) if q["query"]["query_id"] == "Q_FALSIFY_H1" for p in q.get("papers", [])][:2]
    papers_h2 = [p["title"] + f" ({p['doi_or_arxiv']})" for q in audit.get("query_results", []) if q["query"]["query_id"] == "Q_FALSIFY_H2" for p in q.get("papers", [])][:2]

    verdicts = [
        {
            "hypothesis": "H1: True 3rd Bulk Sub-Phase (e.g. Semi-Crystalline vs. Amorphous LDPE Lamellae)",
            "test_metric": f"Trace-Retrace ARI = {trace_retrace_ari:.3f} (req > 0.55) AND Max Step R^2 = {max_step_r2:.3f} (req < 0.60)",
            "verdict": "SUPPORTED" if (trace_retrace_ari > 0.55 and max_step_r2 < 0.60) else "FALSIFIED",
            "valency_citations": papers_h1,
        },
        {
            "hypothesis": "H2: Tip-Convolved Polymer Interphase / Mixing Boundary",
            "test_metric": f"Boundary-Adjacency Fraction = {boundary_adj_frac:.3f} (req > 0.55)",
            "verdict": "SUPPORTED" if boundary_adj_frac > 0.55 else "FALSIFIED",
            "valency_citations": papers_h2,
        },
        {
            "hypothesis": "H3: Mid-Scan Tip Contamination / Blunting Jump",
            "test_metric": f"Slow-Scan Horizontal Step R^2 = {max_step_r2:.3f} (req > 0.65)",
            "verdict": "SUPPORTED" if max_step_r2 > 0.65 else "FALSIFIED",
            "valency_citations": papers_h2,
        },
        {
            "hypothesis": "H4: Thin-Film Substrate Stiffening (Height-Modulus Crosstalk)",
            "test_metric": f"|Spearman(Topography, Modulus)| = {rho_h_e:.3f} (req > 0.45)",
            "verdict": "SUPPORTED" if rho_h_e > 0.45 else "FALSIFIED",
            "valency_citations": papers_h2,
        },
    ]

    result = {
        "dataset": cube.name,
        "k_raw": int(res_raw.estimated_k_raw),
        "k_physical": int(res_raw.estimated_k),
        "valency_status": audit.get("connection_status", "unknown"),
        "verdicts": verdicts,
    }
    (out_p / "hypothesis_falsification_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
