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
| **USD AAI-590 Capstone Baseline** | **Completed & Frozen (Dec 3, 2026)** | **72,616 held-out cases** across **12,188 families**; **H1** ranking skill confirmed ($p = 0.0015$), **H2** calibration confirmed ($p = 0.020$); **H3** conformal bounds were overly cautious (inconclusive, $0.451$ Tier-A median CQR bound), and **H4** OOD shift remains untested. |
| **Wave 1 — Paper 1 (AMS *AIES*)** | **Active Expansion (`#8`–`#19`)** | Fix H3 vacuous bounds, prove H4 OOD applicability, expand to **vector winds** (`HRRR` LCC with `uvRelativeToGrid = 1`, `CCMP V3.1`), **surface/TOA energy fluxes** (`DSWRF`, `SHTFL`, `LHTFL`, `CERES SYN1deg`), `MUR SST v4.1`, `Stage IV`, `GOES-18/19 ABI`, `VIIRS`, and **global + multi-state in-situ independent validation**. |
| **Wave 2 — Paper 2 (EGU *GMD*)** | **Planned Follow-On (`Zenodo v1.0`)** | Complete Spherical **HEALPix**, unstructured **ESMF meshes**, spectral transforms, point/kriging operators, ONNX export, immutable forecast ledger, and production engine integration. |

---

## 2. Low-Level Technical Architecture

Expanding TerraRoute from a two-product lat-lon capstone into an omni-projection, multi-physics advisor requires coordinated upgrades across six layers—every module decomposed cleanly into non-overlapping code ownership lanes.

![TerraRoute Technical Architecture](docs/figures/technical_architecture.png)

### Key Scientific Upgrades in Plain Language

- **From Scalar Squares to Projected Grids, Vector Winds & Energy Fluxes:** Real weather models are rarely flat lat-lon boxes. NOAA's High-Resolution Rapid Refresh (**HRRR**) runs on a 3 km Lambert Conformal Conic grid whose 10-meter winds are aligned to grid axes (`uvRelativeToGrid = 1`) rather than true East/North; naive interpolation without Earth-relative rotation bends wind direction and corrupts vorticity. Surface energy fluxes (`DSWRF`, `SHTFL`, `LHTFL`, `CERES SYN1deg`) obey area conservation laws where bilinear smoothing breaks energy budgets.
- **Quantity-Aware Data Contract (`Schema 0.8`):** Classifies every input strictly into one of six physical quantity types (`extensive_flux_rate`, `smooth_intensive`, `bounded_intensive`, `vector_2d`, `categorical_discrete`, `radiance_bt`), pairs physical shape descriptors cleanly apart from temporal drift variables, and records wall-clock runtime (`wall_time_ms`) and RAM (`peak_rss_mb`).
- **Calibrated Routing + Cost-Aware Ties:** Native quantile-loss tree models estimate `(q10, q50, q90)` tails conditioned on physics priors. Cross-fitted Mondrian Conformal Risk Control tracks both marginal risk $\Pr(\text{execute and violate}) \le \alpha$ and selective risk among executed runs $\Pr(\text{violate} \mid \text{execute})$ so bounds stay informative instead of triggering near-total abstention.
- **Model Evaluation with `model_metrics` & Versioned Lifecycle:** Primary classifier/calibration scoring uses Leon Shpaner's MIT-licensed `model_metrics` (`>=0.0.7a5`) under `[eval]` alongside a versioned drift store and champion-vs.-challenger shadow promotion harness (`terraroute.lifecycle`).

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

### Seven Scientific Safeguards Built Into Wave 1

1. **Independent In-Situ Truth (`#14`):** Eliminates Tier-B product self-reference bias with point-to-cell mismatch decomposition.
2. **Selective Risk Control (`#15`):** Audits $\Pr(\text{violate} \mid \text{execute})$ across quantity classes and geographies, preventing vacuous high-abstention passes.
3. **Spatial-Temporal Anti-Leakage Splits (`#8`):** Enforces regional blocking and temporal gaps across continuous 2020–2025 synoptic sequences.
4. **Covariance & Label-Shift OOD Gating (`#17`):** Replaces isotropic k-NN with correlated Mahalanobis + Energy OOD scoring and exceedance-rate shift detection.
5. **Quantile GBDT & Physics Priors (`#16`):** Enforces energy/mass conservation on fluxes and Earth-relative rotation on winds.
6. **Runtime & Memory Cost Telemetry (`#9`, `#10`):** Ties route decisions to accuracy bounds per millisecond of compute.
7. **Head-to-Head Ablation Suite (`#17`):** Compares uncalibrated heuristics vs. pure physics rules vs. full calibrated TerraRoute under locked Holm-Bonferroni family tests.

---

## 4. Roadmap Checklist (Baseline Done -> Tracked Wave-1 & Wave-2 Milestones)

### Foundation & Governance (Completed on `main`)
- [x] Extract public open-source `terraroute` package and freeze USD Capstone holdout/confirmatory records (`72,616` cases) — PR `#1`
- [x] Onboard project contributors (`denjcodes`, `vanbenschoten`, `lshpaner` / Leon Shpaner) and remove AI vendor-specific names — PR `#4`
- [x] Integrate `model-metrics>=0.0.7a5` as optional `[eval]` primary evaluation toolkit (`numpy 2.5` / `pandas 3.1` compatible) — PR `#5`, PR `#6`
- [x] Elevate NOAA HRRR LCC vector winds (`uvRelativeToGrid = 1`), HRRR/CERES surface energy fluxes, CCMP V3.1 ocean winds, and MUR SST v4.1 into Wave 1 (AMS AIES) — PR `#7`
- [x] File all 12 Wave-1 `lane-task.yml`-formatted GitHub issues (`#8`–`#19`) with pairwise disjoint `Allowed paths` across workstream families

### Wave 1 — AMS *AIES* Publication Track (`#8`–`#19`)
- [ ] **T1 (`holdout-prereg`):** Preregister Wave-1 AIES amendment, paired dataset splits, and spatial-temporal block CV — [Issue #8](https://github.com/aetherisvision/terraroute/issues/8)
- [ ] **T2 (`features-contract`):** Extend Schema `0.8` data contract with 6 quantity classes, vector curl/divergence features, temporal drift split, and cost telemetry — [Issue #9](https://github.com/aetherisvision/terraroute/issues/9)
- [ ] **T3 (`operators-projected`):** Add NOAA HRRR Lambert Conformal Conic + Stage IV Polar Stereographic operators and `uvRelativeToGrid = 1` Earth-relative vector wind rotation — [Issue #10](https://github.com/aetherisvision/terraroute/issues/10)
- [ ] **T4 (`operators-satellite`):** Add GOES-18/19 ABI geostationary fixed-grid, cloud-top parallax shift, and VIIRS polar swath operators — [Issue #11](https://github.com/aetherisvision/terraroute/issues/11)
- [ ] **T5 (`estates-ingest`):** Ingest multi-year (2020–2025) MRMS, IMERG V07, NCEP Stage IV, and NOAA HRRR 10-m winds & fluxes — [Issue #12](https://github.com/aetherisvision/terraroute/issues/12)
- [ ] **T6 (`estates-ingest`):** Ingest CCMP V3.1 ocean winds, NASA CERES SYN1deg fluxes, MUR SST v4.1, GOES ABI, and VIIRS swaths — [Issue #13](https://github.com/aetherisvision/terraroute/issues/13)
- [ ] **T7 (`estates-ingest`):** Build global & multi-state US in-situ independent validation (OK, W. TX, NY, KY Mesonets; NOAA ISD/METAR; GHCN-Daily gauges; NDBC/TAO/GDP ocean buoys) — [Issue #14](https://github.com/aetherisvision/terraroute/issues/14)
- [ ] **T8 (`models-calibration`):** Eliminate H3 vacuous bounds via cross-fitted Mondrian CQR and selective risk (`P(violate | execute)`) gates — [Issue #15](https://github.com/aetherisvision/terraroute/issues/15)
- [ ] **T9 (`models-calibration`):** Upgrade quantile-loss GBDT & physics-aware cost-constrained models evaluated via `model_metrics` — [Issue #16](https://github.com/aetherisvision/terraroute/issues/16)
- [ ] **T10 (`envelope-benchmarks`):** Upgrade H4 envelope to Mahalanobis + Energy OOD, label-shift monitoring, and head-to-head ablation benchmarks — [Issue #17](https://github.com/aetherisvision/terraroute/issues/17)
- [ ] **T11 (`lifecycle-mlops`):** Implement versioned drift store and champion-challenger automated retraining harness under `terraroute.lifecycle` — [Issue #18](https://github.com/aetherisvision/terraroute/issues/18)
- [ ] **T12 (`docs-manuscript`):** Author AMS AIES manuscript sections, multi-region in-situ validation tables, and open-science reproducibility bundle — [Issue #19](https://github.com/aetherisvision/terraroute/issues/19)

### Wave 2 — EGU *GMD* & Production Engine Integration (Follow-On)
- [ ] Add Spherical **HEALPix** (`ud_grade`, chordal vs. densified conservative), unstructured **ESMF meshes**, spherical harmonics, and scattered kriging/RBF operators (`operators-spherical-scattered`)
- [ ] Add categorical land-cover mode remapping (`NLCD` / `ESA WorldCover`), regional `CORDEX` climate projections, and blind external benchmark comparisons (`CERFACS`, `MIRA`)
- [ ] Freeze `terraroute v1.0` ONNX/JSON bundle with immutable `terraroute.advisor.v1` contract, mint Zenodo DOI archive, and wire into downstream regridding engines
