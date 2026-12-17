# ForceSeg-MCP: Physics-Aware Force-Spectroscopy Segmentation, Unknown-$K$ Material Discovery, Digital Twin Active Mapping & Live Valency MCP Polymer Attribution

**Challenge 1.13 — Data Segmentation in Force Spectroscopy (Nanosurf)**  
**Code & Reproducible Pipeline:** `d:\MS_HACKATHON_113` (`src/forceseg/`, 7/7 passing `pytest` tests, self-contained `ForceSeg_Interactive_Explorer.html`)

---

## 1. Problem Statement & Core Scientific Challenges
High-speed Nanosurf WaveMode nanomechanical analysis (WNMA) acquires a full 612-point force–distance curve at every pixel of a $512\times512$ AFM scan (>262,000 curves per file; 4.8 GB across the 7 provided PS–LDPE `.nhf` datasets). Automatically segmenting these data into distinct material regions and estimating the unknown number of materials $K$ breaks standard clustering pipelines for four physical reasons:
1. **Tip-convolved interphases** at polymer boundaries create intermediate modulus/adhesion pixels that inflate $K \to K+1$.
2. **Mid-scan tip contamination & horizontal scan-line drift** split a single polymer into apparent horizontal bands.
3. **Contact-model & contact-point dependence** (DMT vs. JKR across glassy PS vs. soft elastomeric LDPE) distorts naive mechanical fits.
4. **Minority inclusions** (e.g., 3–9% circular PS droplets in an LDPE matrix) are easily under-weighted by pixel-level mixture models.

---

## 2. Methodology & Architecture (`ForceSeg-MCP`)

### A. Calibrated WaveMode Physics & Boundary-Eroded Unknown-$K$ Engine
- **Photothermal Free-Wave Compensation (`io_nanosurf.py`, `features.py`):** Reads raw 16-bit Nanosurf `.nhf` HDF5 deflection curves and `WaveMode Free Wave` using calibrated probe constants ($S = 136.3\text{ nm/V}$, $k = 0.2858\text{ N/m}$). Off-contact linear regression against $[1, z_{\text{free}}(t), \dot{z}_{\text{free}}(t)]$ removes phase lag cleanly, followed by vectorized backward contact-point interpolation to extract **DMT & JKR moduli, pull-off adhesion, snap-in, hysteresis energy dissipation (aJ), indentation depth, dimensionless Tabor parameter $\mu_T$, and top-3 Functional PCA curve modes**.
- **Boundary-Eroded Unknown-$K$ Consensus + Potts-MRF (`segment.py`):** Applies high-pass scanline destriping, isolates locally homogeneous domain interiors, and estimates $K$ via consensus **BIC / ICL / Bayesian DP-GMM** with scale-invariant Mahalanobis separation. A 2D **Spatial Potts-MRF** refines posteriors and produces a normalized Shannon entropy interphase map.
- **Automated Artifact Guards & Trace–Retrace Self-Validation:** Detects mid-scan tip jumps (`TIP_JUMP_BANDING_WARNING`) and automatically merges drifted halves to report both `K_raw` and **`K_physical`**. Independent **Forward vs. Backward (Trace–Retrace)** segmentation provides zero-ground-truth validation on real `.nhf` scans.

### B. Multi-Paradigm Suite & Out-of-the-Box Scientific Modules (`paradigms/`, `advanced/`)
Beyond our core engine, we prototyped and benchmarked **6 orthogonal paradigms + 6 scientific extensions** on the real Nanosurf `.nhf` datasets:
1. **Trace–Retrace Contrastive SSL (Regularized CCA):** Uses `(Forward, Backward)` pixel pairs as physics-grounded positive pairs (`r1 = 0.978`, `r2 = 0.942`), yielding streak-free circular PS-droplet segmentation (`K = 2`, `Sil = 0.502`).
2. **Superpixel Region-Adjacency-Graph (RAG) + Eigengap:** Averages curves within nanomechanical superpixels (~7× SNR boost) so minority inclusions get region-level weight—recovering **`K = 2` (`ARI = 0.947`)** on the primary scan and **`K = 2` (`9.0%` PS / `91.0%` LDPE)** on the minority-droplet scan (`09-00-56.nhf`).
3. **Contact-Point-Free Multi-Harmonic & 77.8 kHz Ring-Down Spectral Fingerprinting** and **Vectorized Hyperspectral Simplex Unmixing (HySime + VCA)** for continuous interphase mixing maps $\alpha_k(x, y) \in [0, 1]$.
4. **Cross-Scan Global Material Atlas (7 `.nhf` Scans)** & **Nanosurf Trifecta Compression Ablation (1.13 + 1.14 + 1.15)** proving **10× WaveMode curve compression (612 → 62 pts, 89.7% storage saved)** preserves exact $K = 2$ (`ARI = 0.895`, `0.130 nN` curve RMSE, `1.09 nm` contact shift).
5. **ForceSeg-Fusion Ensemble, Radial Interphase Metrology, 24-Hour Probe Forensics, Line-by-Line Early Stopping & 0D Persistent Homology ($H_0$).**

### C. Official `pycroscopy/DTMicroscope` Digital Twin & Active Sparse Force-Mapping
- **Track 1 — Artefact Stress Test (`dt_twin.py`):** Mounted calibrated nanomechanical maps into `DTMicroscope.base.afm.AFM_Microscope` across **8 official `real_tip`, `tip_doubling`, and `real_PID` regimes**, preserving exact **`K = 2` on 8/8 regimes (`100%`)** (`ARI = 0.976` clean, `0.938` PID slow, `0.851` blunt tip).
- **Track 2 — Autonomous Active Force-Spectroscopy Agent (`active_mapping.py` + `nanosurf_adapter.py`):** Steers `AFM_Microscope.go_to(x, y)` + `acquire_point_spectrum()` using unbiased anchor-GMM + boundary-entropy acquisition, paired with a live-ready `nanosurf` PyPI scripting bridge.

### D. Live Valency MCP Polymer Attribution, Tabor Audit & Closed-Loop Falsification
- Authenticated live via OAuth 2.1 to **`https://labs.valency.io/mcp`** (36 tools discovered; chained `semantic_search_papers`, `find_similar_papers`, `export_papers_bibtex`; 40 peer-reviewed papers retrieved with verbatim `valency_audit_trail.json` and `references.bib`).
- **Closed-Loop Physics Verification:** Combines tip-radius-invariant stiffness contrast (`197.7×`) with live literature evidence and per-phase **Tabor parameter $\mu_T$** calculation, plus an automated **4-hypothesis falsification co-scientist** for drifted scans.

---

## 3. Key Quantitative Results

| Benchmark / Capability | Dataset | Key Verified Result |
|---|---|---|
| **Synthetic Ground Truth** | $K \in \{1, 2\}$ + Mid-Scan `TipJump` | Exact `K_physical` (`ARI = 1.000` on $K=1$ & `K1_TipJump`; `ARI = 0.970` on $K=2$) |
| **Real Nanosurf PS–LDPE** | 7 `.nhf` scans (Forward + Backward) | Clean `K = 2` (`Sil = 0.611`), `Trace–Retrace ARI = 0.729`; Superpixel RAG `ARI = 0.947` & `K = 2` on minority-droplet scan |
| **Polymer Microstructure Metrology** | Real `106.0deg_12-57-24.nhf` | **32 PS droplets**, median $D = 204.4\text{ nm}$, circularity `1.00`, NN spacing `391.3 nm`, **interphase width $\delta = 100.0\text{ nm}$** |
| **24-Hour Chronological Forensics** | All 7 `.nhf` scans (`0–24.5 h`) | Detected **2× adhesion & 77.8 kHz ring-down growth** over 24 h (`8.68 → 17.78 nN`, `tip_wear_index = 0.629`) |
| **`DTMicroscope` Stress Test** | 8 official tip & PID regimes | **8 / 8 (`100%`) exact $K$ preservation**; automatic tip-degradation flags |
| **`DTMicroscope` Active Agent** | Synthetic & Real `128×128` PS–LDPE | **`ARI = 0.959`** (vs `0.914` uniform / `0.829` random; **84% time saved**); **+30% relative ARI** on real `.nhf` (**86% time saved**) |
| **Line-by-Line Streaming Stop** | Real `128×128` PS–LDPE | Early stop at **row 56/128 (`56.2%` scan time saved)** with exact `K_stop = 2` |
| **Nanosurf Trifecta (1.13–1.15)** | Real 612-pt WaveMode curves | **10× compression (62 pts, 89.7% saved)** preserves `K = 2` (`ARI = 0.895`, `0.130 nN` RMSE) |
| **Live Valency MCP Attribution** | Real `106.0deg_12-57-24.nhf` | Blindly ranked **`#1 LDPE`** ($\mu_T = 27.3 \to \text{JKR}$) & **`#1 Polystyrene`** ($\mu_T = 0.93 \to \text{Maugis-Dugdale}$) with DOIs (`10.1039/d1nr03437e`, `10.1039/c9ra03995c`, `10.1186/s11671-021-03568-1`) |
| **Closed-Loop Falsification** | Real drifted `95.4deg_17-05-32.nhf` | Falsified H1 (3rd bulk phase), H2 (interphase), H4 (substrate); **confirmed H3 (tip jump, step $R^2 = 0.872$)** |

---

## 4. Reproducibility & Deliverables
- **Modular Package:** `src/forceseg/` (`io_nanosurf.py`, `features.py`, `segment.py`, `dt_twin.py`, `active_mapping.py`, `nanosurf_adapter.py`, `valency_agent.py`, `paradigms/`, `advanced/`).
- **Automated Verification:** `pytest tests/test_forceseg.py -v` (**7 / 7 passed in 21.3 s**).
- **Interactive Demo:** Self-contained `outputs/ForceSeg_Interactive_Explorer.html` featuring a multi-scan click-any-pixel $F(z)$ inspector across all 7 real `.nhf` datasets, animated `DTMicroscope` active-mapping GIF, all 9 figures, and live Valency MCP attribution & falsification scorecards.
