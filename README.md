# TerraRoute: Calibrated, Support-Aware Risk Estimation for Earth-System Grid Transformations

TerraRoute is a preflight transformation-risk advisor for gridded Earth-system data. Given a source dataset, candidate target-grid and remapping plans (nearest-neighbor, bilinear, and first-order conservative), and explicit scientific and operational budgets, TerraRoute estimates the numerical error each plan would add before execution, pairs the prediction with a calibrated upper error bound, and advises the user either to run a recommended method or to validate the output directly against his tolerances (*validate first* abstention).

This repository holds the standalone public open-source TerraRoute package, frozen study manifests, specifications, and reproduction notebooks extracted from the completed University of San Diego AAI-590 Capstone (`usd-aa1-capstone` remains archived as the private course record).

---

## Next Plans: Taking TerraRoute to Publication & Omni Gridder Integration

Before wiring a pinned `terraroute v1.0` release into Aetheris Vision's private regridding engine (`omni-gridder`), we are expanding TerraRoute along a structured **Zenith Roadmap** (see [`docs/ZENITH_ROADMAP.md`](docs/ZENITH_ROADMAP.md) for the full technical specification). No GitHub issues are filed yet; this section defines the scope and repository layout so upcoming work decomposes cleanly for human contributors and autonomous agent-fleet lanes.

### 1. Confirmatory Hypothesis Zenith (H1–H5 on a Fresh Held-Out Set)

All expansion experiments freeze a **fresh append-only held-out manifest** first (leaving the December 3, 2026 baseline holdout permanently closed) and evaluate five formal hypotheses under Holm-Bonferroni control ($\alpha = 0.05$):

- **H1 — Learned Routing Skill:** Extended-budget (`>60`-epoch) multi-seed CNNs, GBDT, and spectral/multi-scale fusion beat both fixed rules and physics-informed baselines (**variogram estimation variance** and **spectral extrapolation**) across refinement, coarsening, non-nested, and shifted complete-case geometries.
- **H2 — Calibrated Upper Error Bounds:** 90% heteroscedastic conformal bounds (CQR, locally weighted, and family-level hierarchical conformal) exceed the `85%` coverage floor across unseen regions, unseen years, and all quantity classes.
- **H3 — Non-Vacuous Conformal Risk Control (Closing Capstone Gap):** Domain-scaled tolerance grids matched to achievable validation error scales hold joint execute-and-violate risk `< 15%` while maintaining non-vacuous execution (`>= 5%` floor) across *every* estate, including Tier A.
- **H4 — Operational Applicability Envelope & Covariate-Shift Selectivity:** A two-stage pre-execution gate—combining a **feature-space OOD boundary** (Mahalanobis / k-NN over measured pre-execution features) with **physics-based extrapolated-variance dominance**—keeps in-envelope 90% coverage above `85%` even under out-of-range shifts while flagging high-risk OOD inputs as *validate first*.
- **H5 — Multi-Type Support Gating & Blind External Transfer:** (a) Deterministic refusal of invalid operators (e.g., averaging categorical codes or unbounded sea-ice overshoot) plus multi-metric risk control across all five quantity classes; (b) zero-shot, pre-hashed blind predictions against untouched **CERFACS** (`10.5281/zenodo.5343166`) and **MIRA** (`10.5281/zenodo.5518065`) external benchmarks via ESMF spherical and unstructured `Mesh` operators.

### 2. Multi-Domain Dataset & Spatial-Support Expansion

- **Amounts & Intensities:** Expand beyond MRMS (`0.01 deg`) and IMERG (`0.1 deg`) to **NCEP Stage IV** (~4 km polar stereographic), **GOES-19 ABI L1b** (2 km geostationary fixed grid), **MUR SST v4.1** (`0.01 deg` smooth spectrum, scale-adaptive `8x`/`16x` coarsening), **NOAA RTMA/URMA** (`2.5 km` Lambert conformal), and spherical/coarsened **Tier A v2** spectral fields.
- **Bounded Fractions:** **AMSR2 ASI** (`3.125 km`) / **NSIDC Sea Ice CDR V6** (`25 km`) and **SMAP L3** (`36 km` EASE-Grid 2.0) with bound-overshoot tracking and monotone/clip-and-conserve checks.
- **Categories:** **Annual NLCD** (`30 m` Albers equal-area) and **ESA WorldCover** (`10 m`) with majority/area-fraction routing, class-share drift metrics, and hard refusal of numeric averaging.
- **Vectors:** **NOAA HRRR** (`3 km` Lambert conformal, rotating `uvRelativeToGrid = 1` winds to earth-relative east/north prior to coarsening) and **CCMP V3.1** (`0.25 deg` ocean winds) scoring peak wind attenuation, calm-eye preservation, and direction error.
- **Diagnostics & Operational Profiling:** Exact linear weight-matrix diagnostics (Ullrich & Taylor 2015, 2016), intermittent precipitation distribution metrics (wet-fraction shift, wet-day mean ratio, P95/P99), spherical seam/pole wrapping, and a standalone p50/p95/p99 latency/RAM benchmark.

### 3. Two-Paper Publication Split & Omni Gridder Integration Seam

1. **Paper 1 — AMS *Artificial Intelligence for the Earth Systems* (AIES):** Statistical/ML error estimation, non-vacuous conformal risk control (**H3**), and the operational covariate-shift applicability envelope (**H4**) on scalar meteorological grids.
2. **Paper 2 — EGU *Geoscientific Model Development* (GMD, *TerraRoute v1.0*):** Versioned MIT-licensed software archived with a persistent **Zenodo DOI**, five-class spatial-support gating, weight-matrix diagnostics, spherical/unstructured ESMF operators, and blind **CERFACS/MIRA** benchmarks (**H5**).
3. **Omni Gridder Integration (`terraroute.advisor.v1`):** Stabilize a clean, versioned advisor schema and exportable scorer bundle here first, then consume pinned `terraroute` releases inside private `omni-gridder` (`crates/og-ml`) to replace its static `SELECTION_TABLE`.

### 4. Agent-Fleet Readiness (Pre-Issue Blueprint)

Workstreams are partitioned into eight disjoint path families in [`AGENTS.md`](AGENTS.md) and [`docs/ZENITH_ROADMAP.md`](docs/ZENITH_ROADMAP.md) (`holdout-prereg`, `operators-mesh`, `features-metrics`, `estates-ingest`, `models-calibration`, `envelope-benchmarks`, `advisor-seam`, `docs-manuscript`) so future `lane-task.yml` issues run in parallel without path conflicts.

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

The baseline study executed its single preregistered confirmatory run on December 3, 2026 (Vertex AI job `5913047992285265920`, baseline capstone commit `4e6b94e`) using frozen Phase 4 calibration bounds ([`data/calibration/phase4-record.json`](data/calibration/phase4-record.json)) and the frozen held-out manifest chain ([`data/holdout/`](data/holdout/)). Across **72,616 held-out cases** (12,188 families across 8 unseen U.S. windows, unseen year 2026, and six out-of-range Tier A synthetic designs; Holm familywise $\alpha = 0.05$):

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

## AI-Assisted Tools Disclosure

AI assistants (Claude / Anthropic, Gemini / Google, GitHub Copilot, and Codex) were used under author direction for code scaffolding, unit test authoring, verification checks, and editorial formatting during baseline development. All scientific designs, statistical methodologies, data pipelines, confirmatory executions, source code, and reported claims were reviewed and verified by the human authors.

## License

Released under the [MIT License](LICENSE).
