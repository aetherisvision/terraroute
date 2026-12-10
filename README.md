# TerraRoute: Calibrated, Support-Aware Risk Estimation for Earth-System Grid Transformations

TerraRoute is a preflight transformation-risk advisor for gridded Earth-system data. Given a source dataset, candidate target-grid and remapping plans (nearest-neighbor, bilinear, and first-order conservative), and explicit scientific and operational budgets, TerraRoute estimates the numerical error each plan would add before execution, pairs the prediction with a calibrated upper error bound, and advises the user either to run a recommended method or to validate the output directly against his tolerances (*validate first* abstention).

This repository holds the standalone public open-source TerraRoute package, frozen study manifests, specifications, and reproduction notebooks extracted from the completed University of San Diego AAI-590 Capstone (`usd-aa1-capstone` remains archived as the private course record). It is the active home for expanding TerraRoute toward peer-reviewed publication in *Artificial Intelligence for the Earth Systems* (AIES) and *Geoscientific Model Development* (GMD), and for stabilizing versioned releases consumed by downstream engines such as Omni Gridder.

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
| `docs/` | Scientific and architectural documentation (`ATBD.md`, `STUDY.md`, `ARCHITECTURE.md`, `VERIFICATION_MAP.md`, `ROADMAP.md`) |
| `notebooks/` | Six executed Jupyter notebooks (`01`–`06`) and exported PDFs |
| `scripts/` | Record-summary and reporting helpers (`results_from_record.py`) |
| `experiments/` | Focused standalone experiments (`geographic_regridding/`) |
| `notes/` | Research notes, clarifications, and design records |

## Publication Roadmap (AIES & GMD)

Two complementary, non-overlapping publication tracks build on this baseline:

1. **Statistical Methodology & Operational Risk Control (AIES):** Operational covariate-shift applicability envelope, domain-scaled conformal risk control closing H3, extended-budget multi-seed CNNs, spectral-extrapolation comparators, coarsening and shifted geometries, and additional meteorological fields (NCEP Stage IV, GOES-19 ABI, MUR SST).
2. **Multi-Type Software Architecture & External Benchmarks (GMD):** Formal spatial-support gating and metrics across five quantity classes (amounts, intensities, bounded fractions, categories, and vectors), exact linear weight-matrix diagnostics, spherical periodic/pole and unstructured ESMF meshes, blind pre-recorded CERFACS and MIRA external benchmarks, and operational latency profiling.

## Contributors

- Marston S. Ward, Ph.D. (`marston@aetherisvision.com`)
- Dennis Johnson Arapurayil (`denjcodes`)
- Andrew Van Benschoten (`vanbenschoten`)

## AI-Assisted Tools Disclosure

AI assistants (Claude / Anthropic, Gemini / Google, GitHub Copilot, and Codex) were used under author direction for code scaffolding, unit test authoring, verification checks, and editorial formatting during baseline development. All scientific designs, statistical methodologies, data pipelines, confirmatory executions, source code, and reported claims were reviewed and verified by the human authors.

## License

Released under the [MIT License](LICENSE).
