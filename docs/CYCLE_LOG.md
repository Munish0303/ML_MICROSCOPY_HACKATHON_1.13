# ForceSeg-MCP — Engineering Cycle Log (Challenge 1.13)

## Cycle 0 — Problem Discovery & Nanosurf `.nhf` Schema Inspection
- Downloaded all **7 real Nanosurf WaveMode NMA `.nhf` datasets** (`4.8 GB`, `512 × 512 × 612` raw 16-bit photothermal deflection curves + `WaveMode Free Wave` + calibrated probe constants $S = 136.3\text{ nm/V}$, $k = 0.2858\text{ N/m}$).
- Verified physical WaveMode force conversion via off-contact linear regression against $[1, z_{\text{free}}(t), \dot{z}_{\text{free}}(t)]$, cleanly isolating tip–sample interaction force $F(t)$ in nN (repulsive peak $\sim 6\text{ nN}$, retract pull-off adhesion up to $\sim 20\text{ nN}$).

## Cycle 1 — Physics Feature Extractor & Backward Contact-Point Fix
- Extracted calibrated nanomechanical maps: DMT & JKR Young's modulus, pull-off adhesion, snap-in force, enclosed hysteresis energy dissipation (aJ), indentation depth, pull-off viscoelastic delay, dimensionless **Tabor parameter $\mu_T$**, plus top-3 unsupervised **Functional PCA (FPCA)** curve-shape modes.
- **Bug Caught by Synthetic Benchmark:** Forward threshold crossing `argmax(F_app > thresh)` triggered on early off-contact noise spikes, creating an artificial bimodal indentation spike on homogeneous $K=1$ PS. Replaced with **backward search from peak repulsive force + linear sub-sample interpolation**, immediately boosting $K=1,2$ recovery to exact `ARI = 1.000 / 0.964`.

## Cycle 2 — Boundary-Eroded Unknown-$K$ Segmentation, Potts-MRF & Artifact Guards
- Implemented scale-invariant **Mahalanobis separation** + **BIC / ICL / Bayesian DP-GMM** consensus strictly on low-gradient domain interiors, followed by **2D Spatial Potts-MRF** posterior refinement and normalized Shannon entropy interphase maps.
- Added automated **`TIP_JUMP_BANDING_WARNING`** (step-change $R^2$ along slow-scan axis $y$) and **`TOPO_SLOPE_CROSSTALK_WARNING`**.
- **Real Data Discovery:** Visual inspection of the 7 real Nanosurf PS-LDPE scans revealed slow-scan horizontal baseline streaks; adding high-pass scanline destriping recovered crisp **$K=2$ PS–LDPE** separation on `106.0deg_12-57-24.nhf` (`Sil=0.603`, `Maha=5.88`) and `95.4deg_11-41-17.nhf` (`Sil=0.455`, `Maha=3.57`) while automatically flagging mid-scan tip jumps on drifted scans.

## Cycle 3 — Official `pycroscopy/DTMicroscope` Digital Twin (Stress Test + Active Agent)
- Mounted calibrated nanomechanical maps & $F(z)$ cubes directly into `DTMicroscope.base.afm.AFM_Microscope`.
- **Track 1:** Evaluated $K$-stability and ARI across all 8 official `real_tip`, `tip_doubling`, and `real_PID` artefact regimes.
- **Track 2:** Built an autonomous **Boundary-Entropy Active Sparse Force-Spectroscopy Agent** steering `AFM_Microscope.go_to(x, y)` + `acquire_point_spectrum`, benchmarked head-to-head against uniform and random sampling on both synthetic and real Nanosurf `.nhf` data, plus a live-ready `nanosurf` PyPI adapter.

## Cycle 4 — Live Valency MCP Polymer Attribution & Closed-Loop Tabor Audit
- Authenticated live to `https://labs.valency.io/mcp` (Streamable HTTP + OAuth 2.1) and chained `semantic_search_papers`, `find_similar_papers`, and `export_papers_bibtex`.
- Grounded blindly discovered phases in peer-reviewed polymer nanomechanics literature with verifiable DOIs, BibTeX export, and closed-loop per-phase **Tabor parameter $\mu_T$** (JKR vs. Maugis-Dugdale vs. DMT) verification.

## Cycle 5 — Six Novel Force-Spectroscopy Paradigms Prototype & Benchmark (`src/forceseg/paradigms/`)
- **P1 — Multi-Harmonic & Cantilever Ring-Down Spectral Fingerprinting:** Contact-point-free FFT harmonics + 77.8 kHz eigenmode ring-down band.
- **P2 — Trace–Retrace Contrastive SSL (Regularized CCA):** Learned `r1 = 0.978, r2 = 0.942` canonical correlation across `(Forward, Backward)` curve pairs, producing the sharpest noise-free circular PS-droplet segmentation (`K = 2, Sil = 0.502`).
- **P3 — Superpixel RAG + Eigengap:** Detected the 3% minority PS droplets on `106.0deg_09-00-56.nhf` (`SP-Sil = 0.559`) and achieved `ARI = 0.895` on the primary PS–LDPE scan.
- **P4 — Hyperspectral Unmixing (HySime + VCA Simplex):** Extracted pure VCA endmember force curves (`SNR = 10.49 dB`) and continuous physical interphase mixing maps $\alpha_k(x, y) \in [0, 1]$.
- **P5 — Cross-Scan Global Material Atlas (7 Real `.nhf` Scans):** Jointly aligned all 7 Nanosurf scans into one canonical atlas (`K_global = 3`), recovering `94.4% / 5.6%` LDPE/PS even on the minority-droplet zoom scan.
- **P6 — Nanosurf Trifecta Compression Ablation (1.13 + 1.14 + 1.15):** Proved **10× WaveMode curve compression (612 → 62 pts, 89.7% storage saved)** preserves exact `K = 2` (`ARI = 0.893`, `0.130 nN` curve RMSE, `1.09 nm` indentation shift) and pinpointed the Nyquist breakdown cliff at 20×.

