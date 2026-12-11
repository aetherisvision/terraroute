# TerraRoute Zenith Roadmap: Toward Peer-Reviewed Publication and Omni Gridder Integration

**Status:** Planned (no GitHub issues created yet; ready for roadmap review and fleet issue authoring)  
**Target Venues:** *Artificial Intelligence for the Earth Systems* (AIES, AMS) & *Geoscientific Model Development* (GMD, EGU)  
**Downstream Integration Target:** Omni Gridder (`crates/og-ml` / `terraroute.advisor.v1`)  
**Updated:** December 10, 2026 (US Central)

---

## 1. Executive Objective & Two-Paper + Engine Architecture

TerraRoute's December 3, 2026 baseline confirmatory study (`4e6b94e`, 72,616 held-out cases across 12,188 families) proved learned pre-execution routing skill (**H1**, Holm $p = 0.0015$) and calibrated 90% upper error bound coverage (**H2**, Holm $p = 0.020$), while revealing three clear gaps before peer-reviewed publication and production integration into Omni Gridder:

1. **H3 vacuity on synthetic fields:** Strict Tier A RMSE tolerances (`0.02`, `0.05`, `0.10`) sat far below achievable CQR bounds (validation median `0.451`), causing safe *validate first* abstention on `98%`–`100%` of Tier A cases and leaving composite H3 inconclusive (`Holm p = 1.0`).
2. **No operational applicability envelope (H4):** Coverage dropped to `79.30%`–`84.15%` on out-of-range Tier A designs 2, 4, and 5, confirming that split-conformal guarantees weaken under covariate shift when no pre-execution applicability gate is present.
3. **Scalar precipitation scope:** The baseline tested only scalar extensive/intensive rectilinear grids, deferring coarsening, non-nested/shifted complete-case H1, bounded fractions, categories, vectors, spherical pole/seam wrapping, unstructured meshes, and the blind **CERFACS** and **MIRA** benchmarks.

The Zenith expansion closes all three gaps across four cleanly separated deliverables:

- **Frozen Capstone Baseline (Study 1, December 3, 2026):** `data/holdout/` (`holdout-manifest.json` + `holdout-manifest.2.json`) and `data/confirmatory/` remain permanently intact and closed for confirmatory re-testing. All new studies freeze a fresh append-only held-out manifest first.
- **Paper 1 — AMS *Artificial Intelligence for the Earth Systems* (AIES):** Statistical and ML methodology, heteroscedastic conformal bounds (event- and family-level hierarchical), non-vacuous Conformal Risk Control (**H3**), and the operational covariate-shift applicability envelope (**H4**) on scalar meteorological and synthetic grids.
- **Paper 2 — EGU *Geoscientific Model Development* (GMD, *TerraRoute v1.0* Model Description Paper):** Versioned open-source software (MIT license + persistent Zenodo DOI), five-class spatial-support gating and metrics, exact linear weight-matrix diagnostics (Ullrich & Taylor 2015, 2016), spherical periodic/pole + unstructured ESMF `Mesh` operators, blind pre-recorded **CERFACS** and **MIRA** external benchmarks (**H5**), and operational latency/memory profiling. Both papers cite and disclose each other cleanly with zero overlapping confirmatory datasets or claims.
- **Omni Gridder Integration Seam (`terraroute.advisor.v1`):** Pinned `terraroute v1.0` open-source release consumed by Aetheris Vision's private Rust/Julia engine (`crates/og-ml` / `method: "auto"`), replacing Omni Gridder's static 10-row `SELECTION_TABLE` without exposing proprietary engine internals.

```mermaid
flowchart TD
    M0["M0: Fresh Append-Only Holdout Freeze & ATBD v2.0"] --> M1["M1: Spherical, Unstructured ESMF & Weight-Matrix Operators"]
    M1 --> M2["M2: Five-Class Dataset Estates (Amounts, Intensities, Bounded, Categories, Vectors)"]
    M2 --> M3["M3: Extended Model Ladder, Spectral Baseline & Two-Stage Envelope (Train/Val)"]
    M3 --> M4["M4: Preregistration v2, Single Calibration & Blind CERFACS/MIRA Hashing"]
    M4 --> M5["M5: Single Confirmatory Run (H1–H5) & Standalone Latency/Memory Benchmark"]
    M5 --> M6["M6: Paper 1 (AIES), Paper 2 (GMD + Zenodo DOI) & Omni Gridder v1 Seam"]
```

---

## 2. Formal Confirmatory Hypothesis Suite (H1–H5, Fresh Preregistered Holdout)

All five hypotheses are tested once on a freshly frozen, append-only held-out set using whole-family cluster bootstrap resamples and Holm-Bonferroni familywise error control ($\alpha = 0.05$).

| ID | Hypothesis | Core Estimator & Baseline Comparators | Formal Confirmatory Pass Criteria | Target Track |
|---|---|---|---|---|
| **H1** | **Learned Routing Skill** | Extended-budget (`>60`-epoch) multi-seed CNN, GBDT, and multi-scale/spectral fusion vs. strongest validation-chosen fixed rule **and** physics-informed baselines (**variogram estimation variance** + **spectral-extrapolation** Blu & Unser / RainFARM) | Strictly lower mean excess RMSE (`> 0`) against *both* fixed and physics-informed comparators across refinement, coarsening, non-nested, and shifted complete-case configurations; Holm-adjusted $p \le 0.05$ | AIES & GMD |
| **H2** | **Calibrated Upper Error Bounds** | Heteroscedastic 90% upper bounds (CQR vs. locally weighted vs. family-level hierarchical conformal per Lee et al. 2026) | Marginal coverage exceeds the `85%` confirmatory floor (`1 - alpha - 0.05`) across unseen regions, unseen years, and all quantity classes; family-level intervals ($K \ge 10$ families) and difficulty-decile reliability reported alongside | AIES & GMD |
| **H3** | **Non-Vacuous Conformal Risk Control** | Conformal Risk Control (Angelopoulos et al. 2024) over **domain-scaled tolerance grids** anchored to achievable validation RMSE quantiles + exact conservation, bound, class-drift, and wind tolerances | Joint execute-and-violate risk `< 15%` (target `10%`) **and** non-vacuous execution share (`>= 5%` floor, operationally useful execution rate) on *every* estate including Tier A | AIES & GMD |
| **H4** | **Operational Applicability Envelope & Covariate-Shift Selectivity** *(NEW)* | Two-stage pre-execution gate fitted strictly on train/validation: (a) feature-space OOD boundary (Mahalanobis / k-NN / density ratio over measured source & grid features, never family labels) + (b) physics-based extrapolated-variance dominance (Janjić / Matheron unresolved-scale + cross-term share) | (i) In-envelope 90% coverage remains `> 85%` even on out-of-range covariate-shift designs (remediating Tier A designs 4–5); (ii) flagged OOD cases show strictly worse coverage shortfall or error than in-envelope cases without collapsing in-distribution execution rate | AIES (primary) & GMD |
| **H5** | **Multi-Type Support Gating & Blind External Benchmark Transfer** *(NEW)* | **H5a:** Support-gated routing across all five quantity classes (bounded fractions, categories, vectors, amounts, intensities). **H5b:** Zero-shot pre-recorded predictions on untouched **CERFACS** (`10.5281/zenodo.5343166`) and **MIRA** (`10.5281/zenodo.5518065`) tables via ESMF spherical + `Mesh` | **H5a:** 100% deterministic refusal of invalid operators (e.g., averaging class codes, unbounded overshoot) and multi-metric tolerance violation rate `< 15%` where genuine trade-offs exist. **H5b:** Pre-hashed predictions computed *before* opening CERFACS/MIRA tables achieve positive rank/routing skill and calibrated 90% coverage | GMD |

---

## 3. Expanded Multi-Domain Dataset & Spatial-Support Matrix

Every dataset enters under strict `HoldoutGuard` spatial, temporal, and parameter isolation, with remapping provenance (native vs. already-interpolated) recorded on every row.

| Source | Quantity Class | Native Grid & Resolution | New Capabilities Tested | Required Handling & Metrics | Track |
|---|---|---|---|---|---|
| **Tier A v2 (Spectral Analytic)** | Amounts & Intensities; Bounded & Intermittent Synthetic | Spherical lat-lon, exact cell averages | Extended $\beta > 5$, anisotropy, coarsening + refinement, non-nested & shifted grids | Exact spherical cell means; distance-tie flags; domain-scaled H3 tolerances | AIES & GMD |
| **NOAA MRMS v12** | Amount (1 h QPE, mm) | Lat-lon, `0.01 deg`, hourly | Unseen windows + post-August 2026 held-out months; ASOS wet-hour discovery; coarsening | Exact linear conservation defect; wet-fraction shift, wet-day mean ratio, P95/P99 | AIES & GMD |
| **NCEP Stage IV** | Amount (1 h / 6 h QPE, mm) | Polar stereographic HRAP, ~4 km | Cross-projection precipitation transfer vs. lat-lon MRMS | Polar stereographic `GeoGrid` projection; exact conservation + distribution metrics | AIES & GMD |
| **NASA GPM IMERG V07B Final** | Intensity (mm/h, mm/day) | Lat-lon, `0.1 deg`, daily (Harmony subsets) | Non-nested and shifted complete-case H1 comparisons; expanded regional holdouts | Harmony spatial subsetting; strict window avoidance of poles and 0/360 deg seam | AIES & GMD |
| **GOES-19 ABI L1b** | Intensity (brightness temp) | Geostationary fixed grid, ~2 km | Non-rectilinear satellite reprojection error estimation | Fixed-grid projection coordinates; RMSE + gradient preservation | AIES & GMD |
| **MUR SST v4.1** | Intensity (SST, K / deg C) | Lat-lon, `0.01 deg`, daily (PO.DAAC Harmony) | Smooth geophysical spectrum ($k^{-4}$ to $k^{-5}$); scale-adaptive coarsening (`8x`, `16x`) | Coarsening factors chosen from Skamarock effective resolution; coastal missing-cell masking | AIES & GMD |
| **NOAA RTMA / URMA** | Intensity, Vector & Fraction | Lambert conformal (grid 184), `2.5 km` | Multi-variable analysis of observations (`2 m T`, `Td`, `10 m u/v`, cloud cover) | GRIB2 `uvRelativeToGrid` check; unified multi-variable feature extraction | AIES & GMD |
| **AMSR2 ASI / NSIDC CDR V6** | Bounded Fraction (`0–100%` sea ice) | Polar stereographic (`3.125 km` / `25 km`) | Bounds overshoot (cubic/high-order overshoot vs. monotone/clip-and-conserve) | Bound violation count & max overshoot; coastal/land mask isolation | GMD |
| **SMAP L3 SPL3SMP V9** | Bounded Fraction (`m^3/m^3` soil moisture) | EASE-Grid 2.0 (`EPSG:6933`), `36 km` | Equal-area cylindrical grid + bounded physical range | Bounded-fraction checks + EASE-Grid 2.0 projection coordinates | GMD |
| **Annual NLCD / ESA WorldCover** | Categorical (land cover classes) | Albers equal-area `30 m` / lat-lon `10 m` | Majority/mode & area-fraction operators vs. invalid numeric averaging | Class-share drift & pixel classification accuracy; deterministic refusal of averaging | GMD |
| **NOAA HRRR & CCMP V3.1** | Vector ($u, v$ winds, m/s) | Native Lambert conformal `3 km` / lat-lon `0.25 deg` | Hurricane/storm peak wind attenuation vs. calm-eye preservation; grid-relative wind rotation | Rotate `uvRelativeToGrid = 1` to east/north **before** coarsening; vector RMSE, peak ratio, direction error | GMD |
| **CERFACS & MIRA (External)** | Multi-package analytic & scalar | Spherical, cubed-sphere, icosahedral, MPAS meshes | Zero-shot blind external transfer across community regridding benchmarks | ESMF `Mesh` operators in Python; forecasts hashed **before** opening external metric tables | GMD |

---

## 4. Core Technical Upgrades to Reach Zenith

1. **Exact Weight-Matrix Diagnostics (Ullrich & Taylor 2015, 2016):** Extract row-sum defect (consistency), area-weighted column defect (conservation), negative-weight flag (monotonicity), polynomial reproduction order, and stencil reach directly from sparse ESMF weight matrices. Linear conservation defects become **exact computed outputs** rather than learned predictions.
2. **Intermittent-Field Distribution Metrics (Rajulapati et al. 2021):** Record wet-fraction change, wet-day mean ratio, and 95th/99th percentile ratios on every intermittent precipitation row so shifted half-cell plans that silently attenuate extremes are scored accurately.
3. **Spherical Topology & Unstructured ESMF `Mesh` Support:** Handle periodic `0/360 deg` longitude seams and polar cells cleanly, add coarsening and non-nested/shifted target geometries to eliminate the `2x2` nearest/conservative degeneracy, and support unstructured meshes via `esmpy.Mesh` for MIRA.
4. **Scale-Content & Provenance Features (Skamarock 2004):** Add measured 2D spectral slope, effective resolution roll-off diagnostics on windows $\ge 64$ cells, and explicit remapping-provenance flags (distinguishing native observations from already-interpolated analyses such as ERA5 or CCMP backgrounds).
5. **Extended Model Ladder & Spectral Comparator:** Raise CNN training budgets beyond 60 epochs with family-level stopping, compute whole-family bootstrap confidence intervals for the Tier A CNN, add a multi-scale/spectral fusion candidate, and add the Blu & Unser / RainFARM spectral-extrapolation comparator alongside variogram estimation variance.
6. **Standalone Operational Benchmarking:** Measure wall-clock latency (p50/p95/p99), peak memory, weight-generation vs. feature-extraction overhead, and graceful failure modes in a dedicated suite kept strictly separate from the scientific accuracy pass.

---

## 5. Pre-Integration Omni Gridder Contract (`terraroute.advisor.v1`)

Before `omni-gridder` wires TerraRoute into its runtime routing path (`crates/og-ml` / `method: "auto"`), `terraroute` will stabilize and test a versioned Python + ONNX/JSON contract:

- **Inputs (strictly pre-execution — never reads reference fields):**
  - Source quantity class (`amount`, `intensity`, `bounded_fraction`, `category`, `vector`) and bounds/units.
  - Measured coarse-field statistics (`features.frame` schema `0.8`), optional normalized coarse field + valid mask for the CNN scorer, and remapping provenance.
  - Candidate grid geometries and sparse weight-matrix diagnostics (stencil reach, row/column defects, negative-weight flag, distance-tie flag).
  - User tolerances (accuracy RMSE/MAE, relative conservation defect, bound violation limit, class-share drift, or vector speed/direction tolerances).
- **Outputs (`AdvisorResponse`):**
  - Per-candidate `predicted_error`, `upper_bound_90`, `exact_linear_conservation_defect` (when linear weights are supplied), and `extrapolated_variance_share`.
  - `applicability_status` (`in_envelope` vs. `out_of_envelope`) with structured `applicability_reasons`.
  - `decision`: cheapest supported candidate method or `"validate_first"` abstention.
  - Provenance: `advisor_version` (`terraroute.advisor.v1`), `model_sha256`, and `calibration_record_sha256`.
- **Shared Estimation-Variance Kernel:** Align TerraRoute's $W \Sigma W^{\mathsf{T}}$ estimation-variance calculation with Omni Gridder's planned uncertainty propagation (`W Sigma W^T`) so both packages share one verified mathematical specification.

---

## 6. Sequenced Milestones & Agent-Fleet Workstream Architecture

> **Issue Authoring Status:** **No GitHub issues have been created yet.** Once this roadmap is reviewed, each milestone below decomposes into `lane-task.yml` issues whose `### Allowed paths` map strictly to one disjoint workstream family below, ensuring parallel autonomous agent lanes never collide.

| Milestone | Scope & Gate | Primary Workstream Families |
|---|---|---|
| **M0 — Governance & Fresh Holdout Freeze** | Lock fresh append-only held-out manifest (new windows, post-Aug 2026 dates, Tier A v2 ranges, new product holdouts, CERFACS/MIRA DOIs); update `docs/ATBD.md` to v2.0 | `holdout-prereg`, `docs-manuscript` |
| **M1 — Spherical, Unstructured & Diagnostic Operators** | Periodic seam/pole handling, coarsening/non-nested/shifted geometries, ESMF `Mesh`, exact weight-matrix diagnostics, rotated winds (`uvRelativeToGrid = 1`) | `operators-mesh`, `features-metrics` |
| **M2 — Five-Class Dataset Estates & Contract v0.8** | Build & SHA-256-hash Stage IV, GOES-19 ABI, MUR SST, RTMA/URMA, AMSR2/NSIDC sea ice, SMAP, NLCD/WorldCover, HRRR, and CCMP estates under `HoldoutGuard` | `estates-ingest`, `features-metrics` |
| **M3 — Extended Model Ladder, Spectral Baseline & H4 Envelope** | Longer-budget CNNs, Tier A CNN bootstrap, spectral comparator, two-stage H4 applicability envelope, domain-scaled H3 tolerances selected on validation | `models-calibration`, `envelope-benchmarks` |
| **M4 — Preregistration v2, Calibration & Blind External Hashing** | Freeze Preregistration v2 (H1–H5), run single calibration pass, compute & SHA-256-hash blind CERFACS & MIRA forecasts before opening reference tables | `holdout-prereg`, `models-calibration`, `envelope-benchmarks` |
| **M5 — Single Confirmatory Run & Operational Benchmarks** | Execute single confirmatory run across fresh held-out estates (H1–H5) + separate latency/RAM/failure benchmark | `envelope-benchmarks` |
| **M6 — AIES & GMD Manuscripts, Zenodo DOI & `terraroute.advisor.v1`** | Export pinned `terraroute v1.0` + `terraroute.advisor.v1` contract, mint Zenodo DOIs, and submit Paper 1 (AIES) and Paper 2 (GMD) | `advisor-seam`, `docs-manuscript` |

### Planned Disjoint Agent-Fleet Path Families

| Family Name | Owned Paths (Non-Overlapping) | Companion Tests |
|---|---|---|
| `holdout-prereg` | `data/holdout/**`, `data/preregistration/**`, `src/terraroute/study/holdout.py`, `src/terraroute/study/preregistration.py` | `tests/test_study_holdout*.py`, `tests/test_study_preregistration*.py` |
| `operators-mesh` | `src/terraroute/study/operators/**` | `tests/test_study_operators*.py` |
| `features-metrics` | `src/terraroute/study/features/**`, `src/terraroute/eval/**`, `src/terraroute/data/contract.py` | `tests/test_study_features*.py`, `tests/test_contract*.py`, `tests/test_metrics.py` |
| `estates-ingest` | `src/terraroute/study/estates/**`, `src/terraroute/data/products/**` | `tests/test_estates*.py`, `tests/test_*_product.py` |
| `models-calibration` | `src/terraroute/study/baselines/**`, `src/terraroute/study/calibration/**` | `tests/test_study_baselines*.py`, `tests/test_study_calibration*.py` |
| `envelope-benchmarks` | `src/terraroute/study/envelope/**`, `src/terraroute/study/benchmarks/**`, `src/terraroute/study/confirmatory*.py` | `tests/test_study_envelope*.py`, `tests/test_study_benchmarks*.py`, `tests/test_study_confirmatory*.py` |
| `advisor-seam` | `src/terraroute/advisor/**` | `tests/test_advisor*.py` |
| `docs-manuscript` | `docs/**`, `README.md`, `notes/**` | — |
