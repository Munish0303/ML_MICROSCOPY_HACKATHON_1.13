# ForceSeg-MCP — Challenge 1.13 (Data Segmentation in Force Spectroscopy)

**Physics-Aware Force-Spectroscopy & WaveMode Segmentation, Boundary-Eroded Unknown-$K$ Material Discovery, Official `pycroscopy/DTMicroscope` Digital Twin Stress Testing & Active Sparse Mapping, Six Multi-Paradigm Prototypes, and Live Valency MCP Polymer Attribution + Closed-Loop Hypothesis Falsification.**

## Key Documentation & Submission Assets
- **1–2 Page Project Summary:** [`docs/PROJECT_SUMMARY.md`](docs/PROJECT_SUMMARY.md)
- **2-Minute Video Script & Recording Guide:** [`docs/VIDEO_SCRIPT_2MIN.md`](docs/VIDEO_SCRIPT_2MIN.md)
- **Engineering Cycle Log (Cycles 0–5):** [`docs/CYCLE_LOG.md`](docs/CYCLE_LOG.md)
- **Valency MCP Integration Protocol:** [`docs/VALENCY_MCP_PROTOCOL.md`](docs/VALENCY_MCP_PROTOCOL.md)
- **Interactive HTML5 Explorer:** `outputs/ForceSeg_Interactive_Explorer.html` (multi-scan click-any-pixel $F(z)$ curve inspector across all 7 real `.nhf` datasets, animated `DTMicroscope` active-mapping GIF, all 9 figures, and live Valency MCP attribution & falsification scorecards)

## Architecture Overview
1. **Calibrated Nanosurf `.nhf` Loader & Feature Engine (`src/forceseg/io_nanosurf.py`, `features.py`)**: Reads raw `512×512×612` Nanosurf WaveMode HDF5 curves with automatic float32 `.npz` caching, off-contact free-wave regression, vectorized backward contact-point interpolation, DMT/JKR moduli, pull-off adhesion, hysteresis dissipation, Tabor parameter $\mu_T$, and Functional PCA.
2. **Unknown-$K$ Segmentation, Potts-MRF & Trace–Retrace Validation (`src/forceseg/segment.py`)**: Local-homogeneity interior masking, consensus BIC / ICL / DP-GMM with Mahalanobis separation, Spatial Potts-MRF refinement, automatic `TIP_JUMP_BANDING_WARNING` merging (`K_raw` → `K_physical`), and Forward vs. Backward Trace–Retrace self-validation.
3. **Official `pycroscopy/DTMicroscope` Digital Twin & Live Nanosurf Bridge (`src/forceseg/dt_twin.py`, `active_mapping.py`, `nanosurf_adapter.py`)**:
   - **Track 1 (Stress Test):** 8 / 8 (`100%`) exact $K$ preservation across official `real_tip`, `tip_doubling`, and `real_PID` regimes.
   - **Track 2 (Active Force-Mapping Agent):** Unbiased anchor-GMM + boundary-entropy acquisition saving **84–86% scan time** (`ARI = 0.959` synthetic; `+30%` relative ARI gain on real `128×128` Nanosurf PS–LDPE) + live-ready `nanosurf` PyPI adapter.
4. **Live Valency MCP Attribution & Closed-Loop Falsification (`src/forceseg/valency_agent.py`, `advanced/falsification_agent.py`)**: Live OAuth 2.1 Streamable HTTP client (`https://labs.valency.io/mcp`), blindly ranking `#1 LDPE` ($\mu_T = 27.3 \to \text{JKR}$) and `#1 Polystyrene` ($\mu_T = 0.93 \to \text{Maugis-Dugdale}$) with `references.bib`, verbatim `valency_audit_trail.json`, and 4-hypothesis falsification.
5. **Six Novel Paradigms & Advanced Metrology (`src/forceseg/paradigms/`, `src/forceseg/advanced/`)**:
   - Multi-Harmonic & 77.8 kHz Ring-Down Spectral • Trace–Retrace Contrastive SSL • Superpixel RAG + Eigengap • Vectorized Hyperspectral Simplex Unmixing (HySime + VCA) • 7-Scan Global Material Atlas • 10× WaveMode Compression Trifecta (1.13 + 1.14 + 1.15) • ForceSeg-Fusion + Epistemic Disagreement • Radial Polymer Interphase Metrology • 24-Hour Chronological Tip-Wear Forensics • Line-by-Line Early Stopping • 0D Persistent Homology ($H_0$).

## Quickstart
```bash
# 1. Install dependencies (includes pycroscopy/DTMicroscope)
pip install -r requirements.txt

# 2. Run automated verification suite (works out-of-the-box without raw data; 7/7 tests in ~21s)
pytest tests/ -v

# 3. Run synthetic ground-truth benchmark (K = 1..4 + TipJump)
python scripts/run_benchmarks.py

# 4. Download the Nanosurf Challenge 1.13 dataset (optional, ~4.8 GB) and run Forward + Backward pipeline
python -m gdown "https://drive.google.com/drive/folders/1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs?usp=drive_link" -O data/raw
python scripts/run_pipeline.py --data-root data/raw --out-dir outputs/real_run

# 5. Run DTMicroscope stress test + active force-mapping + animated GIF
python scripts/run_digital_twin_experiments.py

# 6. Run live Valency MCP attribution (run valency_oauth_login.py once first)
python scripts/run_valency_attribution.py

# 7. Run all 6 novel paradigms + 6 out-of-the-box prototypes & build HTML Explorer
python scripts/run_paradigm_benchmarks.py
python scripts/run_advanced_showcase.py
python scripts/build_interactive_explorer.py
```
