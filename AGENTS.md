# Agent Conventions — TerraRoute

## Project

TerraRoute is an open-source, support-aware, calibrated pre-execution risk advisor for transformations of gridded Earth-system data.

- `docs/ZENITH_ROADMAP.md` is the canonical Omni-Parity expansion blueprint covering H1–H6, ~22 regridding techniques across 6 topologies × 10 projections, the GEO/LEO satellite + parallax subsystem, 6 physical quantity classes, the unified AMS *AIES* publication scope (with post-v1.0 4D horizon in v2.0), and the engine-agnostic `terraroute.advisor.v1` seam.
- `docs/ATBD.md` is the Algorithm Theoretical Basis Document and must stay synchronized in the same PR with any code change that alters an operator, reference construction, feature, metric, budget, estimator, uncertainty method, decision rule, or frozen threshold.
- `docs/STUDY.md` documents the December 3, 2026 baseline study.
- `docs/VERIFICATION_MAP.md` records the September 2026 development study and claim-to-test traceability.

## Scientific and Data-Integrity Constraints

- Estimate the incremental discrepancy and uncertainty contributed by a transformation, not total scientific uncertainty.
- Keep quantity semantics and spatial support explicit (point samples, cell means, cell integrals, bounded fractions, categories, and vectors are not interchangeable).
- Use analytic truth for confirmatory benchmarking; real Earth-system products are bounded case studies, not atmospheric truth.
- Do not derive pre-execution features from the reference field.
- Call `HoldoutGuard` before sampling or cropping any estate, and refuse held-out overlap, prohibited times, unsupported requests, or indeterminate guard decisions.
- Keep held-out manifests append-only and hash-linked. The December 3, 2026 held-out set (`data/holdout/`) is permanently closed for confirmatory re-testing; new publication studies must freeze a fresh held-out manifest before data generation or modeling.
- Freeze preregistration before calibration and run each confirmatory evaluation once.

## Planned Agent-Fleet Workstream Families

Future `lane-task.yml` GitHub issues must target exactly one family below and restrict `### Allowed paths` to non-overlapping files within that family so parallel lanes never collide in triage:

| `### Family` | Owned Source & Data Paths | Companion Test Paths |
|---|---|---|
| `holdout-prereg` | `data/holdout/**`, `data/preregistration/**`, `src/terraroute/study/holdout.py`, `src/terraroute/study/preregistration.py` | `tests/test_study_holdout*.py`, `tests/test_study_preregistration*.py` |
| `operators-projected` | `src/terraroute/study/operators/geographic.py`, `src/terraroute/study/operators/projected.py`, `src/terraroute/study/operators/vector.py`, `src/terraroute/study/operators/diagnostics.py`, `src/terraroute/study/operators/__init__.py` | `tests/test_study_operators.py`, `tests/test_operators_projected*.py`, `tests/test_operators_vector*.py` |
| `operators-satellite` | `src/terraroute/study/operators/satellite.py`, `src/terraroute/study/operators/geos.py`, `src/terraroute/study/operators/parallax.py`, `src/terraroute/study/operators/swath.py` | `tests/test_operators_satellite*.py`, `tests/test_operators_parallax*.py` |
| `operators-spherical-scattered` | `src/terraroute/study/operators/healpix.py`, `src/terraroute/study/operators/mesh.py`, `src/terraroute/study/operators/spectral.py`, `src/terraroute/study/operators/scattered.py` | `tests/test_operators_healpix*.py`, `tests/test_operators_mesh*.py`, `tests/test_operators_scattered*.py` |
| `features-contract` | `src/terraroute/study/features/**`, `src/terraroute/eval/**`, `src/terraroute/data/contract.py`, `src/terraroute/data/grid_ops.py` | `tests/test_study_features*.py`, `tests/test_contract*.py`, `tests/test_metrics.py` |
| `estates-ingest` | `src/terraroute/study/estates/**`, `src/terraroute/data/products/**` | `tests/test_estates*.py`, `tests/test_*_product.py` |
| `models-calibration` | `src/terraroute/study/baselines/**`, `src/terraroute/study/calibration/**` | `tests/test_study_baselines*.py`, `tests/test_study_calibration*.py` |
| `envelope-benchmarks` | `src/terraroute/study/envelope/**`, `src/terraroute/study/benchmarks/**`, `src/terraroute/study/confirmatory*.py` | `tests/test_study_envelope*.py`, `tests/test_study_benchmarks*.py`, `tests/test_study_confirmatory*.py` |
| `lifecycle-mlops` | `src/terraroute/lifecycle/**` | `tests/test_lifecycle*.py` |
| `advisor-seam` | `src/terraroute/advisor/**` | `tests/test_advisor*.py` |
| `docs-manuscript` | `docs/**`, `README.md`, `AGENTS.md`, `notes/**` | — |

### Ticket Authoring Rules

- Follow the `lane-task.yml` schema (`### Goal`, `### Family`, `### Allowed paths`, `### Acceptance checks`, `### Done when`, `### Deletion list (2026-11-09 row)`).
- Never touch `data/holdout/` baseline files (`holdout-manifest.json`, `holdout-manifest.2.json`) or `data/confirmatory/` baseline records when adding new publication manifests.
- Never start a prose line with `FIELD_LINE` keywords (`Role:`, `Model:`, `Review:`, `Closes:`, `Checks:`, `Grants:`, `Ruling:`, `Family:`, `Branch:`, `Base:`, `Issue:`, `Repository:`, `Allowed paths:`, `Budget:`).
- Never include local workstation filesystem paths in any file, issue, or PR.

## Engineering & Clean Code Standard

Every code change, refactor, and PR in TerraRoute follows these binding engineering rules:

- **TDD & Full Test Parity:** Follow Red-Green-Refactor (write a failing test first, verify failure, implement minimal clean code, then refactor while green). Maintain parity across **unit tests** (isolated logic, units, edge cases), **BDD behavioral specs** (Given/When/Then user/scientific outcomes), **integration tests** (real module/data/storage contracts), and **regression tests** (pinning every bug fix).
- **Agile Clean Code:** Apply **DRY** (extract shared helpers instead of duplicating logic), **SRP** (single clear responsibility per module, class, and function), **SOLID** (clean interfaces, dependency inversion, substitutable contracts), **KISS** (simplest clear design), **YAGNI** (no speculative dead abstractions), and the **Boy Scout Rule** (leave touched files cleaner strictly within PR scope).
- **File-Level & Function-Level Docstrings:** Every new or modified source file must start with a module docstring explaining its responsibility and boundary; every public or non-trivial function, method, and class must carry a docstring stating purpose, arguments, return values, physical units/CRS, invariants, and error contracts.
- **Architecture Diagram Currency:** Keep Mermaid architecture and pipeline diagrams in `docs/atbd/`, `docs/`, and `README.md` synchronized in the same PR whenever module boundaries, services, or data flows change.
- **Structured, Bounded Logging & Rotation:** Emit structured JSON logs with severity, event name, correlation/trace context, and actionable error details (via `terraroute.logging_utils.configure_structured_logging`). Never log secrets, tokens, PII, or unbounded raw payloads, and bound local file logs with `RotatingFileHandler` (`maxBytes` and `backupCount`).

## Development and Validation

The package requires Python 3.12 or newer. Its full test and CI environment is managed by Pixi (`pixi.toml`, `pixi.lock`), which provides ESMF (`esmpy`), xESMF, and Pyresample from conda-forge:

```bash
pixi install --locked
pixi run lint
pixi run test-fast
```

Keep Python code compatible with the Ruff configuration in `pyproject.toml` (100-character lines, Python 3.12 target).

## Repository Discipline

- **Local git identity:** `user.name = "Aetheris Vision"`, `user.email = "marston@aetherisvision.com"`.
- **Remote:** `git@github-business:aetherisvision/terraroute.git` (SSH only).
- Use feature branches and pull requests; never push unreviewed changes directly to `main`.
- Do not commit secrets, tokens, credentials, private client data, local workstation paths, or large binary run artifacts (`runs/`, `artifacts/`).
- **MIT/GPL License Isolation:** Never import or link GPL packages (e.g., `healpy`, `cdo`) inside MIT `src/terraroute/`; invoke GPL reference tools strictly as optional external benchmark subprocesses in isolated verification environments.
- Preserve existing scientific records, frozen checksums, and docstrings unrelated to a change.
