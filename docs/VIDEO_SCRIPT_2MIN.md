# ForceSeg-MCP — 2-Minute Video Script & Recording Guide (~265 Words)

**Target Length:** 1:55 – 2:00 (~135 words/min, relaxed pace)  
**Window to Record:** `d:\MS_HACKATHON_113\outputs\ForceSeg_Interactive_Explorer.html` (fullscreen browser, 100% zoom)

---

### 0:00 – 0:22 | Hook & Problem (~50 words)
**Screen:** Top of `ForceSeg_Interactive_Explorer.html` (KPI banner) → scroll to **Section 2**.
> "Nanosurf WaveMode records a full 612-point force curve at every pixel—over 260,000 curves per scan. Standard clustering fails on these polymer blends because blurred boundaries create fake phases, mid-scan tip jumps split one material in two, and soft versus stiff polymers obey different contact mechanics. We built **ForceSeg-MCP** to solve Challenge 1.13."

---

### 0:22 – 0:46 | Live Real-Data Demo & Unknown-K Engine (~55 words)
**Screen:** **Section 1 (Click-Any-Pixel Inspector)**: click a blue pixel, then click an orange droplet pixel.
> "From the 7 raw Nanosurf `.nhf` files, ForceSeg-MCP removes free-wave phase lag and extracts calibrated moduli, adhesion, dissipation, and curve shapes. Clicking any pixel shows its live approach and retract curve—clearly separating the soft matrix from stiff droplets. By clustering only domain interiors with BIC, ICL, and Potts-MRF—and checking Forward against Backward scans—we reliably recover *K* equals 2."

---

### 0:46 – 1:12 | `DTMicroscope` Digital Twin & Active Mapping (~55 words)
**Screen:** Scroll to **Section 3** → hover the 8 green stress-test bars, then let the **Active Mapping GIF** play.
> "Next, we mounted our data into the official `pycroscopy/DTMicroscope`. Across 8 blunt-tip, double-tip, and PID-lag regimes, ForceSeg-MCP preserved exact *K* equals 2 every time. Using the same digital twin, our autonomous active agent targets high-entropy boundaries—reconstructing real PS–LDPE maps with just 14 percent of the curves, saving 86 percent of scan time while beating uniform grids."

---

### 1:12 – 1:38 | Live Valency MCP & Closed-Loop Falsification (~55 words)
**Screen:** Scroll to **Section 4 (Valency MCP)** → then **Section 6 (Falsification Table)**.
> "To turn blind clusters into real materials, we connected live to **Valency MCP**, retrieving 40 peer-reviewed papers. Combining literature with per-phase Tabor parameters, the agent blindly identified **LDPE** in the JKR regime and **Polystyrene** in the Maugis-Dugdale regime. And on drifted scans with a third cluster, it automatically falsifies real-phase hypotheses and confirms a mid-scan tip jump."

---

### 1:38 – 2:00 | Beyond Segmentation & Close (~50 words)
**Screen:** Smooth scroll past **Section 5 & 6** (P2 SSL droplets, 10× compression chart, Radial Interphase, 24h tip forensics).
> "We also prototyped six bonus paradigms—including Trace–Retrace contrastive learning for streak-free droplets, 10× curve compression unifying Challenges 1.13 through 1.15, radial interphase metrology measuring a 100-nanometer boundary across 32 droplets, 24-hour tip-wear tracking, and 56-percent early stopping. Everything is open-source, interactive, and passes 7 of 7 automated tests. Thank you!"
