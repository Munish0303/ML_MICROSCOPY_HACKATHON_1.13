"""Live Valency MCP (https://labs.valency.io/mcp) polymer nanomechanics attribution & Tabor-parameter audit agent."""

from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


VALENCY_MCP_URL = "https://labs.valency.io/mcp"


@dataclass
class ValencyQuerySpec:
    query_id: str
    stage: str           # '1_polymer_priors' | '2_phase_attribution' | '3_tabor_mechanics_audit'
    target_id: str
    tool_name: str
    arguments: Dict[str, Any]
    scientific_rationale: str


@dataclass
class PaperEvidence:
    paper_id: str
    title: str
    year: Optional[int]
    authors: str
    doi_or_arxiv: str
    abstract_snippet: str
    source_query_id: str
    relevance_score: float = 0.0


# Canonical polymer reference signatures used ONLY to score real retrieved Valency MCP papers transparently
POLYMER_REFERENCE_ATLAS: Dict[str, Dict[str, Any]] = {
    "Polystyrene (PS — glassy polymer)": {
        "e_range_gpa": (1.5, 4.5),
        "adh_regime": "low_to_moderate",
        "diss_regime": "low",
        "keywords": ["polystyrene", "ps-ldpe", "ps/ldpe", "glassy", "2.7 gpa", "2 gpa", "3 gpa", "dmt"],
    },
    "Low-Density Polyethylene (LDPE — semi-crystalline elastomer)": {
        "e_range_gpa": (0.05, 0.50),
        "adh_regime": "moderate_to_high",
        "diss_regime": "high",
        "keywords": ["ldpe", "polyethylene", "ps-ldpe", "ps/ldpe", "0.1 gpa", "0.2 gpa", "soft", "elastomer", "viscoelastic", "jkr"],
    },
    "Polydimethylsiloxane (PDMS — soft rubbery elastomer)": {
        "e_range_gpa": (0.001, 0.05),
        "adh_regime": "high",
        "diss_regime": "high",
        "keywords": ["pdms", "silicone", "elastomer", "jkr", "adhesion", "compliant", "mpa"],
    },
    "Poly(methyl methacrylate) (PMMA — stiff glassy polymer)": {
        "e_range_gpa": (2.5, 6.0),
        "adh_regime": "low",
        "diss_regime": "low",
        "keywords": ["pmma", "poly(methyl methacrylate)", "glassy", "stiff", "modulus", "dmt"],
    },
    "Polymer Interphase / Tip-Convolved Transition Region": {
        "e_range_gpa": (0.05, 2.0),
        "adh_regime": "intermediate",
        "diss_regime": "intermediate",
        "keywords": ["interphase", "interface", "blend", "boundary", "tip convolution", "mixing"],
    },
}


def build_polymer_valency_queries(
    phase_stats: List[Dict[str, Any]],
    sample_hint: str = "polymer blend",
    top_k: int = 6,
) -> List[ValencyQuerySpec]:
    """Generate observable-driven Valency MCP queries across 3 scientific stages."""
    queries: List[ValencyQuerySpec] = [
        ValencyQuerySpec(
            query_id="Q_1_PRIORS_01",
            stage="1_polymer_priors",
            target_id="GLOBAL",
            tool_name="semantic_search_papers",
            arguments={
                "query": f"atomic force microscopy nanomechanical mapping {sample_hint} PS LDPE Young modulus adhesion dissipation",
                "limit": top_k,
            },
            scientific_rationale="Retrieve peer-reviewed AFM nanomechanical reference benchmarks for phase-separated polymer blends.",
        ),
        ValencyQuerySpec(
            query_id="Q_1_PRIORS_02",
            stage="1_polymer_priors",
            target_id="GLOBAL",
            tool_name="semantic_search_papers",
            arguments={
                "query": "AFM off-resonance tapping WaveMode PeakForce QNM force spectroscopy polymer blend segmentation",
                "limit": top_k,
            },
            scientific_rationale="Retrieve WaveMode / off-resonance force-spectroscopy methodology and polymer segmentation literature.",
        ),
    ]

    for st in phase_stats:
        pid = st["phase_id"]
        e_gpa = float(st["modulus_dmt_gpa_median"])
        adh = float(st["adhesion_nN_median"])
        diss = float(st["dissipation_aJ_median"])
        mu_t = float(st["tabor_mu"])
        stiff_label = "stiff glassy polymer" if e_gpa >= 0.8 else ("soft semi-crystalline polymer" if e_gpa >= 0.03 else "compliant elastomer")
        queries.append(
            ValencyQuerySpec(
                query_id=f"Q_2_PHASE_{pid}",
                stage="2_phase_attribution",
                target_id=f"Phase_{pid}",
                tool_name="semantic_search_papers",
                arguments={
                    "query": (
                        f"AFM force spectroscopy {stiff_label} elastic modulus {e_gpa:.2f} GPa "
                        f"adhesion {adh:.1f} nN viscoelastic dissipation {st['contact_regime']}"
                    ),
                    "limit": top_k,
                },
                scientific_rationale=(
                    f"Match blindly segmented Phase {pid} (E={e_gpa:.3f} GPa, F_adh={adh:.2f} nN, "
                    f"Diss={diss:.1f} aJ, Tabor mu={mu_t:.2f}) against peer-reviewed AFM polymer literature."
                ),
            )
        )

    queries.extend(
        [
            ValencyQuerySpec(
                query_id="Q_3_TABOR_01",
                stage="3_tabor_mechanics_audit",
                target_id="AUDIT_GLOBAL",
                tool_name="semantic_search_papers",
                arguments={
                    "query": "AFM contact mechanics DMT JKR Maugis Dugdale Tabor parameter polymer adhesion modulus error",
                    "limit": top_k,
                },
                scientific_rationale="Audit DMT vs JKR applicability using the dimensionless Tabor parameter mu_T.",
            ),
            ValencyQuerySpec(
                query_id="Q_3_TABOR_02",
                stage="3_tabor_mechanics_audit",
                target_id="AUDIT_GLOBAL",
                tool_name="semantic_search_papers",
                arguments={
                    "query": "AFM force spectroscopy polymer viscoelastic rate dependence tip contamination artifact thin film substrate effect",
                    "limit": top_k,
                },
                scientific_rationale="Identify experimental nanomechanical artifacts (tip contamination, viscoelastic frequency shift, substrate stiffening).",
            ),
        ]
    )
    return queries


def _extract_papers(raw_result: Any, query_id: str) -> List[PaperEvidence]:
    """Parse MCP CallToolResult payloads into clean PaperEvidence records."""
    papers: List[PaperEvidence] = []
    payload = raw_result
    if hasattr(raw_result, "content"):
        texts = [getattr(c, "text", "") for c in raw_result.content if getattr(c, "text", None)]
        joined = "\n".join(texts).strip()
        try:
            payload = json.loads(joined)
        except Exception:
            payload = {"raw_text": joined}

    items = []
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        for key in ("papers", "results", "items", "data"):
            if isinstance(payload.get(key), list):
                items = payload[key]
                break
        if not items and "title" in payload:
            items = [payload]

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        pid = str(item.get("paper_id") or item.get("id") or item.get("corpus_id") or f"{query_id}_{idx}")
        title = str(item.get("title") or "Untitled")
        year = item.get("year")
        if year is None:
            for dk in ("published_date", "publication_date", "date", "published"):
                dv = item.get(dk)
                if dv and re.search(r"(19|20)\d{2}", str(dv)):
                    year = int(re.search(r"(19|20)\d{2}", str(dv)).group(0))
                    break
        try:
            year = int(year) if year is not None else None
        except Exception:
            year = None
        authors_raw = item.get("authors", "")
        if isinstance(authors_raw, list):
            authors = ", ".join(a.get("name", str(a)) if isinstance(a, dict) else str(a) for a in authors_raw[:4])
        else:
            authors = str(authors_raw)
        doi = str(item.get("doi") or item.get("arxiv_id") or item.get("url") or "")
        abstract = str(item.get("abstract") or item.get("snippet") or item.get("summary") or "")
        papers.append(
            PaperEvidence(
                paper_id=pid,
                title=title,
                year=year,
                authors=authors,
                doi_or_arxiv=doi,
                abstract_snippet=abstract[:600],
                source_query_id=query_id,
                relevance_score=float(item.get("score", item.get("similarity", 0.0)) or 0.0),
            )
        )
    return papers


async def execute_valency_mcp_async(
    queries: List[ValencyQuerySpec],
    mcp_url: str = VALENCY_MCP_URL,
    bearer_token: Optional[str] = None,
    timeout_s: float = 25.0,
) -> Dict[str, Any]:
    """Execute live Valency MCP queries + citation expansion + BibTeX export via Streamable HTTP."""
    token = bearer_token or os.environ.get("VALENCY_MCP_TOKEN")
    if not token:
        for tok_path in [
            Path(__file__).resolve().parents[2] / ".valency_tokens.json",
            Path("D:/Microscopy_Hackathon/.valency_tokens.json"),
        ]:
            if tok_path.exists():
                try:
                    tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
                    token = tok_data.get("tokens", {}).get("access_token")
                    if token:
                        break
                except Exception:
                    pass
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    audit: Dict[str, Any] = {
        "mcp_url": mcp_url,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "connection_status": "not_attempted",
        "available_tools": [],
        "query_results": [],
        "bibtex": "",
    }

    try:
        try:
            import httpx2 as httpx
        except ImportError:
            import httpx  # type: ignore
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client
    except Exception as exc:
        audit["connection_status"] = f"sdk_import_error: {exc}"
        return audit

    try:
        async with httpx.AsyncClient(headers=headers, timeout=timeout_s) as http_client:
            async with streamable_http_client(mcp_url, http_client=http_client) as transport:
                read_stream, write_stream = transport[0], transport[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_resp = await session.list_tools()
                    tool_names = [t.name for t in getattr(tools_resp, "tools", [])]
                    audit["available_tools"] = tool_names
                    audit["connection_status"] = "connected"

                    search_tool = next(
                        (t for t in tool_names if "semantic" in t.lower() or "search" in t.lower()),
                        "semantic_search_papers",
                    )

                    collected_ids: List[str] = []
                    for q in queries:
                        tool_to_call = q.tool_name if q.tool_name in tool_names else search_tool
                        try:
                            res = await session.call_tool(tool_to_call, arguments=q.arguments)
                            papers = _extract_papers(res, q.query_id)
                            for p in papers[:2]:
                                if p.paper_id and p.paper_id not in collected_ids:
                                    collected_ids.append(p.paper_id)
                            audit["query_results"].append(
                                {
                                    "query": asdict(q),
                                    "tool_called": tool_to_call,
                                    "status": "ok",
                                    "papers": [asdict(p) for p in papers],
                                }
                            )
                        except Exception as exc:
                            audit["query_results"].append(
                                {
                                    "query": asdict(q),
                                    "tool_called": tool_to_call,
                                    "status": f"tool_error: {exc}",
                                    "papers": [],
                                }
                            )

                    # Bonus tool chain: find_similar_papers on top anchor paper + export_papers_bibtex!
                    if collected_ids and "find_similar_papers" in tool_names:
                        try:
                            sim_res = await session.call_tool(
                                "find_similar_papers",
                                arguments={"paper_id": collected_ids[0], "limit": 4},
                            )
                            sim_papers = _extract_papers(sim_res, "Q_SIMILAR_EXPANSION")
                            audit["query_results"].append(
                                {
                                    "query": {
                                        "query_id": "Q_SIMILAR_EXPANSION",
                                        "stage": "1_polymer_priors",
                                        "target_id": "GLOBAL",
                                        "tool_name": "find_similar_papers",
                                        "arguments": {"paper_id": collected_ids[0], "limit": 4},
                                        "scientific_rationale": "Expand top polymer nanomechanics anchor via citation/semantic neighbors.",
                                    },
                                    "tool_called": "find_similar_papers",
                                    "status": "ok",
                                    "papers": [asdict(p) for p in sim_papers],
                                }
                            )
                        except Exception:
                            pass

                    if collected_ids and "export_papers_bibtex" in tool_names:
                        try:
                            bib_res = await session.call_tool(
                                "export_papers_bibtex",
                                arguments={"paper_ids": collected_ids[:8]},
                            )
                            if hasattr(bib_res, "content"):
                                audit["bibtex"] = "\n".join(
                                    getattr(c, "text", "") for c in bib_res.content if getattr(c, "text", None)
                                )
                        except Exception:
                            pass
    except Exception as exc:
        audit["connection_status"] = f"connection_error: {exc}"

    return audit


def score_polymer_attributions(
    phase_stats: List[Dict[str, Any]],
    audit: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Transparently rank candidate polymer identities per segmented phase using live Valency MCP evidence
    plus tip-radius-invariant relative stiffness contrast (E_phase / E_softest) for uncalibrated probes."""
    all_papers: List[Dict[str, Any]] = []
    for qr in audit.get("query_results", []):
        all_papers.extend(qr.get("papers", []))

    # Tip-radius-invariant relative modulus contrast across discovered phases
    e_vals = [max(float(s["modulus_dmt_gpa_median"]), 1e-4) for s in phase_stats]
    e_min = min(e_vals) if e_vals else 1.0
    e_max = max(e_vals) if e_vals else 1.0
    contrast_ratio = e_max / max(e_min, 1e-4)

    cards: List[Dict[str, Any]] = []
    for st in phase_stats:
        pid = st["phase_id"]
        e_gpa = float(st["modulus_dmt_gpa_median"])
        mu_t = float(st["tabor_mu"])
        rel_pos = (np.log10(max(e_gpa, 1e-4)) - np.log10(e_min)) / (np.log10(e_max) - np.log10(e_min) + 1e-9) if len(phase_stats) > 1 else 0.5

        phase_papers = [
            p for p in all_papers if p.get("source_query_id") in (f"Q_2_PHASE_{pid}", "Q_1_PRIORS_01", "Q_1_PRIORS_02")
        ]
        corpus_text = " ".join(
            f"{p.get('title', '')} {p.get('abstract_snippet', '')}".lower() for p in phase_papers
        )

        ranked = []
        for poly_name, sig in POLYMER_REFERENCE_ATLAS.items():
            e_lo, e_hi = sig["e_range_gpa"]
            # 1. Log-modulus proximity score in [0, 1]
            log_e = np.log10(max(e_gpa, 1e-4))
            log_lo, log_hi = np.log10(e_lo), np.log10(e_hi)
            if log_lo <= log_e <= log_hi:
                mod_score = 1.0
            else:
                dist = min(abs(log_e - log_lo), abs(log_e - log_hi))
                mod_score = float(np.exp(-0.9 * dist))

            # 2. Tip-radius-invariant blend-contrast prior (standard AFM PS-LDPE calibration blend has ~10-200x contrast)
            contrast_score = 0.5
            if len(phase_stats) >= 2 and contrast_ratio >= 8.0:
                if rel_pos <= 0.35 and "LDPE" in poly_name:
                    contrast_score = 1.0
                elif rel_pos >= 0.65 and "Polystyrene" in poly_name:
                    contrast_score = 1.0
                elif rel_pos <= 0.35 and "PDMS" in poly_name:
                    contrast_score = 0.72
                elif rel_pos >= 0.65 and "PMMA" in poly_name:
                    contrast_score = 0.78

            # 3. Contact-regime consistency (Tabor mu_T)
            if "PS" in poly_name or "PMMA" in poly_name:
                tabor_score = 1.0 if mu_t < 5.0 else 0.45
            elif "PDMS" in poly_name or "LDPE" in poly_name:
                tabor_score = 1.0 if mu_t >= 2.0 else 0.50
            else:
                tabor_score = 0.60

            # 4. Literature consensus hits in live Valency MCP abstracts
            hits = sum(1 for kw in sig["keywords"] if kw in corpus_text)
            lit_score = min(1.0, hits / 3.0) if phase_papers else 0.0

            composite = 0.35 * mod_score + 0.25 * contrast_score + 0.20 * tabor_score + 0.20 * lit_score
            ranked.append(
                {
                    "candidate_polymer": poly_name,
                    "composite_score": round(composite, 3),
                    "modulus_match": round(mod_score, 3),
                    "contrast_match": round(contrast_score, 3),
                    "tabor_match": round(tabor_score, 3),
                    "literature_hits": int(hits),
                }
            )
        ranked.sort(key=lambda x: x["composite_score"], reverse=True)

        seen_t = set()
        top_papers = []
        for p in phase_papers:
            t = p.get("title", "")
            if t and t not in seen_t:
                seen_t.add(t)
                top_papers.append(
                    {
                        "title": t,
                        "year": p.get("year"),
                        "authors": p.get("authors", ""),
                        "doi_or_arxiv": p.get("doi_or_arxiv", ""),
                    }
                )
            if len(top_papers) >= 4:
                break

        cards.append(
            {
                "phase_id": pid,
                "measured": st,
                "stiffness_contrast_vs_softest": round(e_gpa / max(e_min, 1e-4), 1),
                "top_candidate": ranked[0]["candidate_polymer"],
                "candidates": ranked[:3],
                "supporting_papers": top_papers,
                "valency_status": audit.get("connection_status", "unknown"),
                "tabor_audit_note": (
                    f"Measured Tabor parameter mu_T = {mu_t:.2f} -> {st['contact_regime']} regime "
                    f"(tip-invariant stiffness contrast = {e_gpa / max(e_min, 1e-4):.1f}x softest phase; "
                    f"absolute E assumes nominal R_tip = 10 nm). "
                    + (
                        "JKR adhesive contact mechanics is physically required; DMT slightly overestimates E*."
                        if mu_t > 5.0
                        else "DMT / Maugis-Dugdale mechanics is physically consistent."
                    )
                ),
            }
        )
    return cards


def run_valency_attribution_pipeline(
    phase_stats: List[Dict[str, Any]],
    out_dir: str | Path,
    sample_hint: str = "PS-LDPE polymer blend",
) -> Dict[str, Any]:
    """Run full live Valency MCP query -> scoring -> Markdown report + BibTeX + verbatim JSON audit trail."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    queries = build_polymer_valency_queries(phase_stats, sample_hint=sample_hint)
    (out_p / "valency_query_manifest.json").write_text(
        json.dumps([asdict(q) for q in queries], indent=2), encoding="utf-8"
    )

    audit = asyncio.run(execute_valency_mcp_async(queries))
    (out_p / "valency_audit_trail.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    if audit.get("bibtex"):
        (out_p / "references.bib").write_text(audit["bibtex"], encoding="utf-8")

    cards = score_polymer_attributions(phase_stats, audit)
    (out_p / "polymer_attribution_cards.json").write_text(json.dumps(cards, indent=2), encoding="utf-8")

    # Render clean Markdown report
    lines = [
        "# ForceSeg-MCP — Live Valency MCP Polymer Attribution & Tabor Audit Report",
        "",
        f"- **MCP Endpoint:** `{audit['mcp_url']}`",
        f"- **Connection Status:** `{audit['connection_status']}`",
        f"- **Available Live Tools:** `{len(audit.get('available_tools', []))}`",
        f"- **Queries Executed:** `{len(audit.get('query_results', []))}`",
        "",
        "## Segmented Phase Attribution & Contact-Mechanics Audit",
        "",
    ]
    for c in cards:
        st = c["measured"]
        lines.extend(
            [
                f"### Phase {c['phase_id']} — Top Candidate: **{c['top_candidate']}** (Area: {st['area_pct']:.1f}%)",
                f"- **Measured Nanomechanics:** $E_{{\\text{{DMT}}}} = {st['modulus_dmt_gpa_median']:.3f}$ GPa, "
                f"$E_{{\\text{{JKR}}}} = {st['modulus_jkr_gpa_median']:.3f}$ GPa, "
                f"$F_{{\\text{{adh}}}} = {st['adhesion_nN_median']:.2f}$ nN, "
                f"$W_{{\\text{{diss}}}} = {st['dissipation_aJ_median']:.1f}$ aJ",
                f"- **Tabor Audit:** {c['tabor_audit_note']}",
                "- **Ranked Candidates:** "
                + "; ".join(f"{r['candidate_polymer']} (score={r['composite_score']:.2f})" for r in c["candidates"]),
            ]
        )
        if c["supporting_papers"]:
            lines.append("- **Retrieved Peer-Reviewed Evidence (Valency MCP):**")
            for p in c["supporting_papers"]:
                lines.append(f"  - *{p['title']}* ({p.get('year', 'n.d.')}) — `{p.get('doi_or_arxiv', '')}`")
        lines.append("")

    (out_p / "valency_attribution_report.md").write_text("\n".join(lines), encoding="utf-8")
    return {"audit": audit, "cards": cards}
