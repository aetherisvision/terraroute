# Agent Conventions — TerraRoute

## Project

TerraRoute is an open-source, support-aware, calibrated pre-execution risk advisor for transformations of gridded Earth-system data.

- `docs/ATBD.md` is the Algorithm Theoretical Basis Document and must stay synchronized with any code change that alters an operator, reference construction, feature, metric, budget, estimator, uncertainty method, decision rule, or frozen threshold.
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

## Development and Validation

The package requires Python 3.12 or newer. Its full test and CI environment is managed by Pixi (`pixi.toml`, `pixi.lock`), which provides ESMF (`esmpy`), xESMF, and Pyresample from conda-forge:

```bash
pixi install --locked
pixi run lint
pixi run test-fast
```

Keep Python code compatible with the Ruff configuration in `pyproject.toml` (100-character lines, Python 3.12 target).

## Repository Discipline

- Use feature branches and pull requests; never push unreviewed changes directly to `main`.
- Do not commit secrets, tokens, credentials, or large binary run artifacts (`runs/`, `artifacts/`).
- Preserve existing scientific records, frozen checksums, and docstrings unrelated to a change.
