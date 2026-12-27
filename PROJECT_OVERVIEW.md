# TerraRoute Project Overview & Publication Roadmap

**Simple Guide, Technical Architecture, Global Validation Scope & Tracked Issue Checklist**  
*Aetheris Vision LLC · Standalone Public Expansion of the USD AAI-590 Capstone*  
*Companion printable edition: [`TerraRoute_Project_Overview.pdf`](TerraRoute_Project_Overview.pdf) · Deep technical specification: [`docs/ZENITH_ROADMAP.md`](docs/ZENITH_ROADMAP.md)*

---

## 1. Executive Summary: What TerraRoute Does & Why It Matters

Every weather forecast, climate reanalysis, hydrology model, and satellite map lives on a different grid. Some maps sit on regular latitude-longitude squares; others follow curved map projections over North America (such as NOAA HRRR or Stage IV) or sweep outward from weather satellites in orbit. Whenever a scientist or forecasting pipeline moves data from one grid to another (**regridding**), it picks an operator—such as nearest-neighbor, bilinear, or area-conservative remapping—and introduces numerical error.

If an engineer picks a fast operator on a sharp storm front or an energy flux field without checking, total rainfall or surface energy is distorted before the downstream model even runs. Conversely, using the slowest high-order method blindly wastes hours across continental or global pipelines.

**TerraRoute is an automated preflight safety advisor.** Before running the full regridding transformation, a user gives TerraRoute a sample of the source data, candidate target grid specifications, and an allowable error budget. TerraRoute performs three fast checks:

1. **Inspects the geometry and physical quantity** (precipitation rate, 2D vector wind, radiative flux, ocean temperature, or satellite brightness temperature).
2. **Predicts added regridding error plus a calibrated upper safety bound** for each candidate method and estimates compute cost.
3. **Returns a trusted action:** **Execute** the safest cost-effective method when its calibrated upper error bound fits the budget, or **Abstain (*Validate First*)** when sharp gradients, physical boundaries, or unfamiliar regimes exceed safe confidence.

![TerraRoute Executive Overview](docs/figures/executive_overview.png)

### Where We Stand vs. Where We Are Going

| Milestone | Scope & Status | Verified Outcome / Target |
|---|---|---|
| **USD AAI-590 Capstone Baseline** | **Completed & Frozen (Dec 3, 2026)** | **72,616 held-out cases** across **12,188 families**; **H1** ranking skill confirmed ($p = 0.0015$), **H2** calibration confirmed ($p = 0.020$); **H3** inconclusive (Tier-A tolerances `0.02–0.10` sat far below `0.26–0.45` true median RMSE), **H4** OOD shift untested. |
| **Wave 1 — Paper 1 (AMS *AIES*)** | **Hardened 4-Regime Core (`#8`–`#10`, `#12`–`#17`, `#19`)** | **Tier A v2** analytic + **MRMS / Stage IV** precip + **HRRR** LCC Earth-rotated winds & `DSWRF` + **MUR SST v4.1** across coarsening & refinement, 4 operators (`nearest`, `bilinear`, `bicubic/patch`, `conservative`), split family CQR + LTT/RCPS selective risk, Ledoit-Wolf Mahalanobis + spread OOD, and **public-domain federal** `ARS Micronets` / `USCRN` / `SURFRAD` checks. |
| **Wave 2 — Paper 2 (EGU *GMD*)** | **Deferred Follow-On (`#11`, `#18`, `Zenodo v1.0`)** | `GOES-18/19 ABI` parallax & `VIIRS` swaths (`#11`), `CCMP V3.1`, `CERES SYN1deg`, `terraroute.lifecycle` (`#18`), HEALPix, unstructured ESMF meshes, spectral/kriging operators, ONNX export, and engine integration. |

---

## 2. Low-Level Technical Architecture

Expanding TerraRoute from a two-product lat-lon capstone into an omni-projection, multi-physics advisor requires coordinated upgrades across six layers—every module decomposed cleanly into non-overlapping code ownership lanes.

![TerraRoute Technical Architecture](docs/figures/technical_architecture.png)

### Key Scientific Upgrades in Plain Language

- **From Scalar Squares to Projected Grids, Vector Winds & Energy Fluxes:** Real weather models are rarely flat lat-lon boxes. NOAA's High-Resolution Rapid Refresh (**HRRR**) runs on a 3 km Lambert Conformal Conic grid whose 10-meter winds align to grid axes (`uvRelativeToGrid = 1`) rather than true East/North; naive interpolation without Earth-relative rotation bends wind direction and corrupts vorticity. Both `HRRR` and `Stage IV` use NCEP's spherical-Earth datum (`+nadgrids=@null`), preventing an ~18.5 km coordinate shift against WGS-84.
- **Quantity-Aware Data Contract (`Schema 0.8`):** Classifies every input strictly using the unified six-class enum (`smooth_intensive`, `flux_extensive`, `cell_total`, `bounded_fraction`, `categorical`, `vector`), lifts the Study 1 coarsening ban (`2x, 4x, 8x`), writes sharded Zarr/Parquet estates (<500 GCS objects), separates stationary physical features from temporal markers, and records `wall_time_ms` and `peak_rss_mb`.
- **Calibrated Routing + Valid Selective Risk:** Native quantile-loss GBDT and CUDA T4-ready CNN models estimate `(q10, q50, q90)` tails under physics priors across `{nearest, bilinear, bicubic/patch, conservative}`. Strictly held-out family-grouped split CQR uses dimensionless `NRMSE` tolerances and LTT/RCPS Clopper-Pearson upper bounds ($\lambda \ge 0$) rather than invalid cross-fitted CRC.
- **Isolated Cloud Execution & Diagnostics:** Heavy builds, Pixi CI (`cloudbuild/ci.yaml`), and Vertex AI Spot jobs (`vertex/submit_spot.py`) run strictly inside `av-terraroute-capstone` (`gs://av-terraroute-wave1-data`, `$200` budget alert). Exploratory validation diagnostics use `model_metrics` (`>=0.0.7a5`, `exploratory_only=True`) alongside whole-family cluster bootstrap + Holm-Bonferroni confirmatory inference.

---

## 3. Global Dataset & Independent Ground-Truth Strategy

In the original capstone, Tier B validation compared remapped radar/satellite precipitation (`MRMS` and `IMERG`) against coarse overlapped grid references—creating a methodological risk that two gridded products share smoothing assumptions rather than matching true weather on the ground.

**Wave 1 solves that directly through multi-state US and global independent in-situ ground truth**, paired across diverse climate regimes:

![Dataset Expansion and Global Independent Validation Matrix](docs/figures/dataset_regimes_matrix.png)

### Why Multi-State & Global Verification Matters

Testing solely on Oklahoma Mesonet only measures mid-latitude Great Plains storms over relatively gentle terrain. TerraRoute Wave 1 expands verification across geographically distinct weather regimes:

1. **Multi-State US Mesonets:** Pair Oklahoma Mesonet with **West Texas Mesonet** (arid high-plains drylines), **New York State Mesonet** (lake-effect snow, coastal storms, complex terrain), **Kentucky Mesonet** (Appalachian ridges and humid valleys), and regional Mesonet aggregates so operator rankings are stress-tested across contrasting orography and moisture profiles.
2. **Global Land Station Networks:** Cross-verify global land grids using **NOAA Integrated Surface Database (ISD) / Global Hourly METAR/ASOS** stations and **GHCN-Daily** precipitation gauges spanning tropics, subtropics, boreal forests, arid deserts, and coastal belts via Köppen-Geiger regime tags.
3. **Global Ocean Buoys & Drifters:** Validate coastal **MUR SST v4.1** and **CCMP V3.1** ocean winds against **NDBC** moored buoys, equatorial **TAO/TRITON/PIRATA/RAMA** arrays, and **Global Drifter Program (GDP)** Lagrangian tracks—explicitly isolating point-to-cell representativeness variance from numerical regridding error.

### Seven Hardened Scientific Safeguards Built Into Wave 1

1. **Public-Domain Federal Sensitivity Checks (`#14`):** Replaces restricted state Mesonets and MUR-assimilated buoys with redistributable `USDA ARS Micronets` (dense sub-grid gauge clusters), `NOAA USCRN`, `NOAA SURFRAD`, and cross-resolution coarsening (`1 km MRMS -> 4 km Stage IV`).
2. **Valid Split Conformal & Selective Risk (`#15`):** Replaces impossible Tier-A absolute tolerances and cross-fitted CRC with `NRMSE` tolerances, one-sided upper scores, split family-level CQR (`K_g >= 30`), and LTT/RCPS Clopper-Pearson upper bounds ($\lambda \ge 0$).
3. **Two-Stage Anti-Leakage Freeze (`#8`):** Freezes E0 holdout blocks (`>= 400 km`, `>= 7-day` gap) before fetch, and freezes E4b preregistration tolerances only after dev/validation completes.
4. **Regularized H4 OOD Gating (`#17`):** Replaces undefined Energy OOD and singular raw covariance with deterministic CRS/datum/vector vetoes, Ledoit-Wolf shrinkage Mahalanobis distance, and epistemic ensemble-spread gating.
5. **Coarsening + `bicubic/patch` + Constraint-Aware H1 (`#9`, `#10`, `#16`):** Lifts the Study 1 coarsening ban so conservative vs. bilinear/bicubic rank reversals actually occur under budget-feasible H1 scoring.
6. **Runtime, Datum & Sharded Storage Discipline (`#9`, `#10`, `#12`, `#13`):** Enforces `+nadgrids=@null` (`< 1 m`), logs `wall_time_ms`/`peak_rss_mb`, and writes sharded Zarr/Parquet estates (<500 GCS objects).
7. **Head-to-Head Ablation Suite (`#17`):** Evaluates Fixed vs. Physics Rule vs. Geostatistical vs. Uncalibrated ML vs. Calibrated TerraRoute under paired family-cluster bootstrap + Holm-Bonferroni tests.

---

## 4. Roadmap Checklist (Baseline Done -> Tracked Wave-1 & Wave-2 Milestones)

### Foundation & Governance (Completed on `main`)
- [x] Initial standalone public `terraroute` extraction, frozen Capstone baseline (`72,616` cases), and initial collaborator list — commit `e5c2885`
- [x] Omni-Parity roadmap (`docs/ZENITH_ROADMAP.md`), generic AI disclosure, and contributor spelling fix (Leon Shpaner / `lshpaner`) — PR `#1`, PR `#4`
- [x] Integrate `model-metrics>=0.0.7a5` as optional `[eval]` supplementary diagnostics (`numpy 2.5` / `pandas 3.1` compatible) — PR `#5`, PR `#6`
- [x] Phase 0–5 ATBD supplement & path-triggered currency audit (`scripts/check_atbd_currency.py`) — PR `#21`
- [x] Hardened Wave-1 4-regime scope, `main` ruleset, GCP IAM remediation, `gs://av-terraroute-wave1-data` + `$200` budget cap, and isolated Cloud Build CI / Vertex AI Spot runner — PR `#23` (pending merge)

### Wave 1 — AMS *AIES* Publication Track (10 Active Hardened Issues)
- [ ] **T1 (`holdout-prereg`):** E0 holdout manifest freeze (`>= 400 km` blocks, `>= 7-day` gap) + E4b post-validation preregistration — [Issue #8](https://github.com/aetherisvision/terraroute/issues/8)
- [ ] **T2 (`features-contract`):** Schema `0.8`, coarsening support, unified 6-class enum, `scale_src` NRMSE, sharded Zarr/Parquet `EstateWriter` — [Issue #9](https://github.com/aetherisvision/terraroute/issues/9)
- [ ] **T3 (`operators-projected`):** Projected LCC/Polar Stereo, `bicubic`/`patch`, `FRACAREA`/`DESTAREA`, `+nadgrids=@null`, HRRR vector wind rotation — [Issue #10](https://github.com/aetherisvision/terraroute/issues/10)
- [ ] **T5 (`estates-ingest`):** Tier A v2 analytic suite + stratified `MRMS`, `Stage IV`, and `HRRR` `.idx` byte-range winds/`DSWRF` — [Issue #12](https://github.com/aetherisvision/terraroute/issues/12)
- [ ] **T6 (`estates-ingest`):** `JPL MUR SST v4.1` coastal/frontal Harmony regional subsets (`4x`/`8x` coarsening + refinement) — [Issue #13](https://github.com/aetherisvision/terraroute/issues/13)
- [ ] **T7 (`estates-ingest`):** Public-domain federal sensitivity checks (`USDA ARS Micronets`, `NOAA USCRN`, `NOAA SURFRAD`) + cross-resolution coarsening — [Issue #14](https://github.com/aetherisvision/terraroute/issues/14)
- [ ] **T8 (`models-calibration`):** Fix H3 via `NRMSE` tolerances, one-sided split family CQR (`K_g >= 30`), and LTT/RCPS selective risk (`lambda >= 0`) — [Issue #15](https://github.com/aetherisvision/terraroute/issues/15)
- [ ] **T9 (`models-calibration`):** Quantile GBDT, CUDA T4-ready `cnn.py`, constraint-aware H1 regret, exploratory `model_metrics` — [Issue #16](https://github.com/aetherisvision/terraroute/issues/16)
- [ ] **T10 (`envelope-benchmarks`):** Ledoit-Wolf Mahalanobis + ensemble-spread H4 OOD gate & head-to-head ablation suite — [Issue #17](https://github.com/aetherisvision/terraroute/issues/17)
- [ ] **T12 (`docs-manuscript`):** AMS *AIES* manuscript (`ametsocV6.1.cls`), public-domain tables, and Zenodo DOI bundle — [Issue #19](https://github.com/aetherisvision/terraroute/issues/19)

### Wave 2 — EGU *GMD* & Deferred Follow-On
- [ ] `GOES-18/19 ABI` fixed-grid/parallax & `VIIRS` polar swaths (`operators-satellite`) — [Issue #11](https://github.com/aetherisvision/terraroute/issues/11)
- [ ] Versioned drift store & champion-challenger retraining harness (`lifecycle-mlops`; resolve PR `#2` defects post-Schema `0.8`) — [Issue #18](https://github.com/aetherisvision/terraroute/issues/18)
- [ ] `CCMP V3.1`, `CERES SYN1deg`, Spherical **HEALPix**, unstructured **ESMF meshes**, scattered kriging/RBF, blind **CERFACS/MIRA**, and `terraroute.advisor.v1` ONNX integration
