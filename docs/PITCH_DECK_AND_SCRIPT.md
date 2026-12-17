# ForceSeg-MCP — 3-Minute Hackathon Pitch Deck & Script (Challenge 1.13)

**Target Prizes:**
- **Oxford Instruments / Nanosurf AFM/SPM Track:** *Best AFM / Force-Spectroscopy Project*
- **Valency (\$1,500):** *Best Use of Valency MCP*
- **Theia Scientific (\$1,000):** *Outstanding Application of AI to Microscopy*

---

## Slide 1 (0:00–0:30) — The Problem: Why Naive Force-Spectroscopy Clustering Fails
- **Visual:** `outputs/real_run/fast_WNMA_self_adjust_air_PS-LDPE_106.0deg_2026-02-23_12-57-24/fig1_segmentation_overview.png`
- **Script:**
  > "Nanosurf WaveMode captures 612-point force–distance curves at every single pixel of a 512×512 scan—over 260,000 curves per image. Segmenting those curves into distinct materials and automatically estimating how many materials $K$ are present breaks naive clustering: tip-convolved boundaries create phantom interphase clusters, mid-scan tip contamination splits one polymer into horizontal bands, and hardcoding DMT vs. JKR mechanics fails across soft elastomers and glassy polymers. We built **ForceSeg-MCP**: an end-to-end physics-aware segmentation engine, `pycroscopy/DTMicroscope` active mapping agent, and live Valency MCP polymer attribution framework."

---

## Slide 2 (0:30–1:10) — Physics-Aware Unknown-$K$ Engine & Real Nanosurf WaveMode Results
- **Visual:** `outputs/real_run/fast_WNMA_self_adjust_air_PS-LDPE_106.0deg_2026-02-23_12-57-24/fig2_phase_curves_k_selection.png`
- **Key Highlights:**
  - **Calibrated WaveMode Physics:** Off-contact linear regression removes photothermal free-wave lag, extracting calibrated DMT & JKR moduli, pull-off adhesion, hysteresis dissipation, Tabor parameter $\mu_T$, and Functional PCA curve modes across **7 real Nanosurf `.nhf` datasets (114,688+ curves)**.
  - **Boundary-Eroded Unknown-$K$ Consensus:** Evaluates BIC, ICL, and Bayesian DP-GMM strictly on low-gradient domain interiors with scale-invariant Mahalanobis separation, refined by a 2D **Spatial Potts-MRF** + per-pixel Shannon entropy interphase map.
  - **Automatic Artifact Guards & Trace–Retrace Self-Validation:** Built-in `TIP_JUMP_BANDING_WARNING` automatically merges mid-scan tip-jump splits (`Synthetic_K1_TipJump`: `K_raw=2 -> K_physical=1, ARI=1.000`), while independent **Forward vs. Backward Trace–Retrace** validation on real Nanosurf `.nhf` scans achieves **`Trace-Retrace ARI = 0.729`** with unanimous $K = 2$ agreement (`95.4deg_11-41-17.nhf`).

---

## Slide 3 (1:10–1:55) — Official `pycroscopy/DTMicroscope` Digital Twin: Stress Test + 6× Faster Active Agent
- **Visual:** `outputs/digital_twin/fig3_dt_stress_test.png` + `outputs/digital_twin/fig5_active_mapping_real_nhf.png` + `outputs/digital_twin/active_agent_force_mapping.gif`
- **Key Highlights:**
  - Mounted calibrated nanomechanical maps & $F(z)$ cubes directly into **`DTMicroscope.base.afm.AFM_Microscope`**.
  - **Track 1 (Stress Test):** **8 / 8 official regimes (`100%`)** preserved exact $K = 2$ across `real_tip`, `tip_doubling`, and `real_PID` (`ARI = 0.976` clean, `0.938` PID slow, `0.851` blunt tip) and flagged severe tip degradation automatically.
  - **Track 2 (Autonomous Active Force-Spectroscopy Agent):** Steers `AFM_Microscope.go_to(x, y)` + `acquire_point_spectrum()` with unbiased anchor-GMM + boundary-entropy acquisition—achieving **`ARI = 0.959`** (vs. `0.914` uniform, `0.829` random; **84% time saved**) on synthetic PS–LDPE and **`+30%` relative ARI gain** (`0.530` vs. `0.408` uniform; **86% time saved**) on a **real 128×128 Nanosurf PS–LDPE scan**—paired with a live-ready `nanosurf` PyPI bridge (`nanosurf_adapter.py`).

---

## Slide 4 (1:55–2:35) — Live Valency MCP Polymer Attribution & Closed-Loop Tabor Verification
- **Visual:** `outputs/real_run/valency_mcp/valency_attribution_report.md` + `references.bib`
- **Script:**
  > "We authenticated live via OAuth 2.1 to **Valency MCP (`https://labs.valency.io/mcp`)**, discovering 36 tools and chaining `semantic_search_papers`, `find_similar_papers`, and `export_papers_bibtex` to retrieve 40 peer-reviewed nanomechanics papers (`10.1039/d1nr03437e`, `10.1039/c9ra03995c`, `10.1186/s11671-021-03568-1`). Combining tip-radius-invariant stiffness contrast (`197.7×`) with live Valency MCP evidence, the agent blindly ranked **Phase 0 = LDPE (`#1`, score `0.94`, Tabor $\mu_T = 27.3 \to \text{JKR}$)** and **Phase 1 = Polystyrene (`#1`, score `0.89`, Tabor $\mu_T = 0.93 \to \text{Maugis-Dugdale}$)**—matching the exact real Nanosurf sample!"

---

## Slide 5 (2:35–3:00) — Interactive Click-Any-Pixel Demo & Reproducibility
- **Live Demo:** Open `outputs/ForceSeg_Interactive_Explorer.html` in any browser—**click any pixel** on the real PS–LDPE map to plot its calibrated 612-pt approach/retract $F(z)$ curve, switch across all 7 real `.nhf` scans with Trace–Retrace badges, watch the animated `DTMicroscope` active-mapping GIF, and verify live Valency MCP DOIs.
- **Reproducibility:** Modular Python package (`src/forceseg/`), **5/5 passing `pytest` tests**, verbatim `valency_audit_trail.json`, `references.bib`, and `docs/CYCLE_LOG.md`.
