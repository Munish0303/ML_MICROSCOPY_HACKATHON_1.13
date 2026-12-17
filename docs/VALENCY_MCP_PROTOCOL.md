# Valency MCP Integration Protocol — ForceSeg-MCP (Challenge 1.13)

## 1. Role of Valency MCP in the Force-Spectroscopy Loop
Valency MCP (`https://labs.valency.io/mcp`) acts as a **load-bearing scientific reasoning and physical self-audit engine** rather than a cosmetic wrapper:
1. **Material-Agnostic Polymer Priors (Stage 1):** Dynamically retrieves peer-reviewed AFM WaveMode / PeakForce QNM / force-spectroscopy literature for polymer blends instead of relying on hardcoded lookup tables.
2. **Observable-to-Polymer Attribution (Stage 2):** Translates blindly segmented mechanical clusters (`Phase 0, 1, ...`) into ranked polymer identities (e.g., LDPE vs. PS vs. PDMS vs. PMMA) with verifiable DOIs and auto-exported `references.bib`.
3. **Closed-Loop Contact-Mechanics Verification (Stage 3):** Retrieves DMT vs. JKR vs. Maugis-Dugdale literature and closes the loop quantitatively by computing the **dimensionless Tabor parameter $\mu_T$** directly from each phase's measured modulus $E$, pull-off adhesion $F_{\text{adh}}$, and tip radius $R_{\text{tip}}$.

## 2. Live Connection & Reproducible Audit Trail
- **Endpoint:** `https://labs.valency.io/mcp` (Streamable HTTP MCP transport with OAuth 2.1 bearer token cached via `scripts/valency_oauth_login.py` in `.valency_tokens.json`).
- **Chained Live Tools:** `semantic_search_papers`, `find_similar_papers`, `export_papers_bibtex`.
- **Reproducibility Artifacts (under `outputs/real_run/valency_mcp/`):**
  - `valency_query_manifest.json` — exact structured queries emitted from blind observables.
  - `valency_audit_trail.json` — verbatim timestamps, tool names, returned paper IDs, titles, DOIs, and abstracts.
  - `polymer_attribution_cards.json` & `valency_attribution_report.md` — transparent 3-axis scoring rubric (log-modulus match, Tabor regime match, live literature consensus hits).
  - `references.bib` — BibTeX citations exported live from Valency MCP.
