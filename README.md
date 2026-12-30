# TerraRoute: Calibrated, Support-Aware Risk Estimation for Earth-System Grid Transformations

TerraRoute is a preflight transformation-risk advisor for gridded Earth-system data. Given a source dataset, candidate target-grid and remapping plans (nearest-neighbor, bilinear, and first-order conservative), and explicit scientific and operational budgets, TerraRoute estimates the numerical error each plan would add before execution, pairs the prediction with a calibrated upper error bound, and advises the user either to run a recommended method or to validate the output directly against his tolerances (*validate first* abstention).

This repository holds the standalone public open-source TerraRoute package, frozen study manifests, specifications, and reproduction notebooks.

---

## Architecture, Scientific Workflow & Transparency Audit

For external peer review, reproducibility verification, and full module-to-evidence provenance across the unified **AMS *AIES*** Wave-1 pipeline:

- **System Architecture & Scientific Workflow:** [`docs/architecture/README.md`](docs/architecture/README.md) — End-to-end Mermaid architecture (`flowchart TB`), Stage E0–E5 anti-leakage scientific workflow (`flowchart LR`), statistical design summary (multi-seed Quantile GBDT, physics-prior admissibility masking, split family-level CQR with $K_g \ge 30$, LTT/RCPS selective risk, and 3-part H4 applicability envelope), and full module/test/ATBD traceability table.
- **Wave-1 Transparency Audit Dashboard:** [`docs/audit/wave1-transparency-dashboard.html`](docs/audit/wave1-transparency-dashboard.html) — Interactive pre-confirmatory visual orientation, coastline, and distribution audit strictly restricted to `train` and `validation` splits.
- **Wave-1 Operational Execution Ledger:** [`docs/atbd/wave1-execution-ledger.md`](docs/atbd/wave1-execution-ledger.md) — Pinned Stage E1 estate `manifest.json` SHA-256 digests, live federal archive adaptations, and Stage E2–E4a validation scoreboards.
- **Cloud Storage Provenance Buckets (GCP `aetherisvision-terraroute`):**
  - Development estates, trained models, and H4 envelopes: [`av-terraroute-wave1-data`](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-data)
  - Immutable one-shot confirmatory archive (`ifGenerationMatch=0`): [`av-terraroute-wave1-confirmatory`](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-confirmatory)

---

## Next Plans: Taking TerraRoute to Omni-Parity, Publication & Engine Integration

Before wiring a pinned `terraroute v1.0` release into downstream regridding engines such as Aetheris Vision's Omni Gridder, we are expanding TerraRoute along an **Omni-Parity Zenith Roadmap** (see [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) / [`TerraRoute_Project_Overview.pdf`](TerraRoute_Project_Overview.pdf) for the visual guide & checklist, and [`docs/ZENITH_ROADMAP.md`](docs/ZENITH_ROADMAP.md) for the full technical specification). The unified **AMS *AIES*** experiment & publication folds all Omni-Parity milestones together: the 4-regime core (`#8`–`#10`, `#12`–`#17`, `#19`) plus satellite GEO/LEO parallax (`#11`), `terraroute.lifecycle` MLOps (`#18`), full 6-class Omni-Parity, blind CERFACS/MIRA benchmarks (**H6b**), and the `terraroute.advisor.v1` seam. CI and heavy experiments run on isolated Google Cloud Build and Vertex AI Spot compute in `aetherisvision-terraroute`.

### 1. Confirmatory Hypothesis Zenith (H1–H6 on a Fresh Held-Out Set)

All expansion experiments freeze a **fresh append-only held-out manifest** first (leaving the December 3, 2026 baseline holdout permanently closed) and evaluate six formal hypotheses under Holm-Bonferroni control ($\alpha = 0.05$):

- **H1 — Learned Routing Skill:** Extended-budget (`>60`-epoch) multi-seed CNNs, GBDT, and spectral/multi-scale fusion beat both fixed rules and physics-informed baselines (**variogram estimation variance** and **spectral extrapolation**) across refinement, coarsening, non-nested, and shifted geometries.
- **H2 — Calibrated Upper Error Bounds:** 90% heteroscedastic conformal bounds (CQR, locally weighted, and family-level hierarchical conformal) exceed the `85%` coverage floor across unseen regions, unseen years, projections, satellite families, and all six quantity classes.
- **H3 — Non-Vacuous Split Conformal & Selective Risk (Closing Study 1 Gap):** Pre-execution scale-normalized `NRMSE` tolerances, strictly one-sided upper scores, split family-level CQR (`K_g >= 30`), and LTT/RCPS selective-risk control (`lambda >= 0`) hold risk `< 15%` with informative execution across *every* estate, including Tier A.
- **H4 — Operational Applicability Envelope & Covariate-Shift Selectivity:** A two-stage pre-execution gate—combining a feature-space OOD boundary with physics-based extrapolated-variance dominance plus deterministic CRS/datum/topology vetoes—keeps in-envelope 90% coverage above `85%` under out-of-range shifts.
- **H5 — Six-Class Spatial-Support Gating & Physical Refusal Integrity:** 100% deterministic refusal of invalid operator/quantity/datum/frame pairings (`smooth_intensive`, `flux_extensive`, `cell_total`, `bounded_fraction`, `categorical`, `vector`), separating `cell_total` from `flux_extensive` and refusing unrotated grid-relative winds (`uvRelativeToGrid = 1`), with `< 15%` multi-metric risk violation.
- **H6 — Omni Topology, Satellite Swath & Blind External Transfer:** (a) Metric-unit, topology-agnostic, and viewing-geometry features generalize calibrated routing across 10 map projections and geostationary/polar satellite swaths (`ewa`, `bucket_average`, `kdtree_nearest`, `kdtree_gauss`, `curvilinear_conservative`); (b) zero-shot pre-hashed predictions succeed on untouched **CERFACS** (`10.5281/zenodo.5343166`) and **MIRA** (`10.5281/zenodo.5518065`) ESMF `Mesh` benchmarks, HEALPix grids, and scattered station (`PointList`) estates.

### 2. Full Omni Surface: Techniques, Map Projections, Satellites & Data Types

- **~22 Regridding Techniques Across 5 Families:** Expand beyond `nearest`, `bilinear`, and 1st-order `conservative` (`FRACAREA` vs. `DESTAREA` + `src_mask`/`dst_mask`) to `bicubic`/`patch`, gradient-corrected `conservative2`, `mode`/`largest_area_fraction`, `monotone_conservative` (clip-and-assured-sum), earth-relative `vector_regrid`, swath operators (`ewa`, `bucket_average`, `kdtree_nearest`, `kdtree_gauss`, `curvilinear_conservative`), spherical/mesh operators (`ud_grade`, `bilinear_healpix`, chordal vs. boundary-densified `healpix_conservative`, `esmpy.Mesh`, `spherical_harmonic`), and scattered analysis (`idw`, `cressman`, `barnes`, `ordinary_kriging`, `rbf`), with reserved v2.0 seams for vertical, temporal, and multi-sensor compositing.
- **6 Topologies × 10 Projections & 5 CRS/Datum Traps:** Cover `rectilinear`, `curvilinear`, `healpix`, `unstructured` (UGRID cubed-sphere/MPAS/ICON), `reduced_gaussian`, and `point_list` across Geographic, LCC, Polar Stereographic, LAEA, Albers Equal-Area, `+proj=geos`, Rotated Pole, Sinusoidal, Equal-Earth, and EASE-Grid 2.0—guarding against GRIB2 sphere vs. WGS-84 datum shifts (`0.1669 deg` near 60 N), `uvRelativeToGrid = 1`, `PixelIsArea`/`PixelIsPoint`, `FRACAREA`/`DESTAREA`, and reconstructed cell-bounds errors.
- **Dedicated GEO/LEO Satellite & CTH Parallax Subsystem:** Navigate `+proj=geos` ABI/AHI/FCI scan angles with CF unpacking and off-disk masking alongside bow-tie VIIRS/MODIS swaths; model cloud-top-height (CTH) parallax displacement and post-parallax occlusion/coordinate-fold features where geometric parallax dominates interpolation RMSE.
- **Metric-Unit Pre-Execution Features & Weight Diagnostics:** Replace degree-scalar grid features with 4-block metric-unit features (`ds_km` quantiles, anisotropy, viewing zenith/parallax risk, texture/spectral slope, and exact Ullrich & Taylor weight diagnostics) under strict MIT/GPL dependency isolation.
- **Data Store, Model Drift & Retraining Lifecycle (`terraroute-lifecycle`):** Append-only SHA-256 Parquet snapshot store with `HoldoutGuard` protection and `gs://` sync, two-stream covariate/conformal/ledger drift monitor, shadow/champion/rollback model registry, and automated retraining harness supporting live data updates during training.

### 3. Unified AMS *AIES* Publication Scope & Engine Integration Seam (`terraroute.advisor.v1`)

1. **Unified AMS *AIES* Publication (*TerraRoute v1.0* + Zenodo DOI):** Combines the 4-regime core (`Tier A v2` analytic truth, `MRMS` + `NCEP Stage IV` Polar Stereo precip, `NOAA HRRR` 3 km LCC 10-m Earth-rotated winds `uvRelativeToGrid = 1` + `DSWRF`, and `JPL MUR SST v4.1` coastal `FRACAREA`/`DESTAREA`) together with full six-class MIT-licensed Omni-Parity (~22 horizontal/scattered operators), `GOES-18/19 ABI` + parallax / `VIIRS` swaths (`#11`), `CCMP V3.1`, `CERES SYN1deg`, `terraroute.lifecycle` (`#18`), weight-matrix diagnostics, constraint-aware H1 regret, split family-level CQR + LTT/RCPS selective risk (**H3**), Ledoit-Wolf Mahalanobis + ensemble-spread H4 OOD gating (**H4**), public-domain federal sensitivity checks (`USDA ARS Micronets`, `NOAA USCRN`, `NOAA SURFRAD`), blind **CERFACS/MIRA** benchmarks (**H6b**), latency/RAM profiling, and the engine-agnostic **`terraroute.advisor.v1`** ranking + immutable forecast-before-score ledger seam (advisor ranks risk; downstream host engine registries retain execution licensing authority).
2. **Post-v1.0 Horizon (*TerraRoute v2.0* 4D Extension):** Vertical column remapping, temporal axis resampling/aggregation, and multi-satellite GEO/LEO compositing + parallax uncertainty fusion.

### 4. Agent-Fleet Readiness (Pre-Issue Blueprint)

Workstreams are partitioned into **11 disjoint path families** in [`AGENTS.md`](AGENTS.md) and [`docs/ZENITH_ROADMAP.md`](docs/ZENITH_ROADMAP.md) (`holdout-prereg`, `operators-projected`, `operators-satellite`, `operators-spherical-scattered`, `features-contract`, `estates-ingest`, `models-calibration`, `envelope-benchmarks`, `lifecycle-mlops`, `advisor-seam`, `docs-manuscript`) so future `lane-task.yml` issues execute in parallel without path conflicts.

---

## Ecosystem Architecture: Upstream Preflight Risk Advisor

TerraRoute is designed to sit **upstream** of deterministic regridding engines (such as Omni Gridder or external Earth-system workflow orchestrators) as a calibrated, support-aware preflight transformation-risk advisor. It estimates **incremental discrepancy added by the transformation** - never total source observational error - and enforces one strict governance rule: **the advisor ranks risk; the host engine's registry retains sole execution-licensing authority.**

```mermaid
flowchart LR
    IN["Pre-Execution Request<br/>Source dataset + target grid +<br/>candidate methods + explicit tolerances"] --> GATE["1. Spatial-Support &<br/>CRS/Datum Veto<br/>(6 quantity classes)"]
    GATE --> FEAT["2. Pre-Execution Features<br/>4 metric-unit blocks<br/>(never reads reference)"]
    FEAT --> CAL["3. Error Model, CQR<br/>90% Upper Bound &<br/>OOD Applicability Gate"]
    CAL --> DEC{"4. Ranked Proposals<br/>or validate_first"}
    DEC -->|"terraroute.advisor.v1"| HOST["Downstream Host Engine<br/>(e.g., Omni Gridder / workflow API)<br/>Registry licenses & executes operator"]
    DEC -->|"prediction logged first"| LEDGER["Immutable Forecast-Before-Score<br/>Ledger (model & cal SHA-256)"]
    HOST -.->|"offline verification<br/>(binary violation {0,1})"| LEDGER
    LEDGER -.->|"Brier / coverage drift check"| CAL
```

- **Status:** The engine-agnostic `terraroute.advisor.v1` package module, satellite GEO/LEO parallax (`#11`), and `terraroute.lifecycle` drift monitor (`#18`) are folded directly into the unified AMS *AIES* (*TerraRoute v1.0*) publication scope alongside the 4-regime scientific core.
- **Details:** See [`docs/ARCHITECTURE.md#ecosystem-integration-seam-terrarouteadvisorv1`](docs/ARCHITECTURE.md#ecosystem-integration-seam-terrarouteadvisorv1) and [`docs/ZENITH_ROADMAP.md`](docs/ZENITH_ROADMAP.md).

---

## Installation and Verification

1. Clone the repository:

```bash
git clone https://github.com/aetherisvision/terraroute.git
cd terraroute
```

2. Install the reproducible environment. Use **Pixi** for the full test environment with Earth-system regridding engines (`esmpy`, `xESMF`, `Pyresample`), or **uv** for the lightweight engine-free environment used by the six notebooks:

```bash
pixi install --locked
# or, for the notebooks only (no conda-forge regridding engines):
uv sync --locked
```

3. Run the linter and fast test suite:

```bash
pixi run lint
pixi run test-fast
```

4. Execute the six notebooks against the committed, token-free `data/course_sample/` dataset:

```bash
for n in notebooks/0*.ipynb; do
  uv run jupyter nbconvert --to notebook --execute --inplace "$n"
done
```

## Baseline Confirmatory Record (December 3, 2026)

The baseline study executed its single preregistered confirmatory run on December 3, 2026 (Vertex AI job `5913047992285265920`, baseline commit `4e6b94e`) using frozen Phase 4 calibration bounds ([`data/calibration/phase4-record.json`](data/calibration/phase4-record.json)) and the frozen held-out manifest chain ([`data/holdout/`](data/holdout/)). Across **72,616 held-out cases** (12,188 families across 8 unseen U.S. windows, unseen year 2026, and six out-of-range Tier A synthetic designs; Holm familywise $\alpha = 0.05$):

- **H1 — Learned Routing Skill (`supported`, Holm $p = 0.0015$):** Learned routing beat both bilinear interpolation (the strongest fixed rule) and geostatistical expected error on Tier A via boosted trees (`+0.000803` vs. bilinear; `+0.002115` vs. expected error; component $p = 0.00050$) and on NASA GPM IMERG via the three-seed CNN (`+0.009020` vs. bilinear; `+0.009506` vs. expected error; component $p = 0.00050$). On NOAA MRMS, bilinear dominated and no learned model was declared for H1.
- **H2 — Upper Error Bound Coverage (`supported`, Holm $p = 0.020$, bound $> 85\%$):** 90% conformal bounds exceeded the 85% floor on all three datasets: Tier A CQR reached `85.75%` ($p = 0.0100$), MRMS locally weighted signed reached `92.12%` ($p = 0.00050$), and IMERG CQR reached `87.75%` ($p = 0.00050$).
- **H3 — Conformal Risk Control (`inconclusive`, Holm $p = 1.0$, bound $< 15\%$):** All six non-vacuous product tolerance levels passed at component $p = 0.00050$ (MRMS violation risk `9.64%`–`10.03%` at `44.28%`–`85.44%` executed; IMERG violation risk `1.41%`–`9.59%` at `22.66%`–`70.61%` executed). Tight Tier A tolerances (`0.02`, `0.05`, `0.10`) sat below the `0.451` validation median CQR bound, causing *validate first* abstention on `98%`–`100%` of Tier A cases and leaving the composite H3 gate vacuous.
- **H4 — Operational Applicability Envelope:** Recorded as not tested in the baseline confirmatory run, as preregistered.

> **Freeze Notice:** The December 3, 2026 held-out manifest (`data/holdout/`) has been opened once and is permanently closed for confirmatory re-testing. Any expanded publication experiments freeze a fresh append-only held-out manifest prior to estate generation and model fitting.

## Repository Map

| Path | Description |
|---|---|
| `src/terraroute/` | Core Python package (`data/`, `eval/`, `study/` phases 0–5, CLI entry points) |
| `tests/` | Automated pytest suite |
| `data/` | Committed `course_sample/`, frozen baseline `holdout/`, `estates/`, `preregistration/`, `calibration/`, `models/`, and `confirmatory/` records |
| `docs/` | Scientific and architectural documentation (`ZENITH_ROADMAP.md`, `ATBD.md`, `STUDY.md`, `ARCHITECTURE.md`, `VERIFICATION_MAP.md`, `ROADMAP.md`) |
| `notebooks/` | Six executed Jupyter notebooks (`01`–`06`) and exported PDFs |
| `scripts/` | Record-summary and reporting helpers (`results_from_record.py`) |
| `experiments/` | Focused standalone experiments (`geographic_regridding/`) |
| `notes/` | Research notes, clarifications, and design records |

## Contributors

- Marston S. Ward, Ph.D. (`marston@aetherisvision.com`)
- Dennis Johnson Arapurayil (`denjcodes`)
- Andrew Van Benschoten (`vanbenschoten`)
- Leon Shpaner (`lshpaner`, `lshpaner@sandiego.edu`)

## AI-Assisted Tools Disclosure

AI-assisted coding and editorial tools were used under author direction for code scaffolding, unit test authoring, verification checks, and editorial formatting. All scientific designs, statistical methodologies, data pipelines, confirmatory executions, source code, and reported claims were reviewed and verified by the human authors.

## License

Released under the [MIT License](LICENSE).
