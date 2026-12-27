# TerraRoute Algorithm Theoretical Basis Document (Phases 0 to 5 Supplement)

## 1. Scope and System Boundary

TerraRoute is a preflight transformation-risk advisor for gridded Earth-system data. It does not introduce a new remapping kernel. Given a source field on a defined grid, a target grid, quantity semantics, and declared accuracy and conservation tolerances, TerraRoute estimates the incremental numerical error a candidate transformation plan would inject prior to execution, computes finite-sample calibrated upper error bounds, and either recommends the lowest-cost supported candidate or abstains with `validate_first` when support is insufficient.

The system strictly separates four uncertainty sources:
1. **Incremental transformation discrepancy**: the error added by moving the fixed source field onto the target grid (`src/terraroute/eval/metrics.py`, `src/terraroute/study/estates/writer.py`).
2. **Pre-existing source error**: observational or retrieval error already present in the input product before regridding (out of scope for the advisor target).
3. **Reference imperfection**: real satellite and radar estates (`IMERG`, `MRMS`) score against an exact spherical-box self-reference (`reference_provenance = "product-self-reference"` in `src/terraroute/data/contract.py::LABEL_COLUMNS` and `src/terraroute/data/contract.py::REFERENCE_PROVENANCE_VALUES`, also written as a NetCDF global attribute by `src/terraroute/study/estates/writer.py::_pair_dataset`), never treating the product as atmospheric truth. Redesigned Phase 2 to Phase 5 spectral Tier A (`src/terraroute/study/estates/tier_a_spectral.py`) carries analytic spherical-box cell averages (`reference_provenance = "analytic-cell-average"`), whereas only the September 2026 planar manufactured benchmark (`src/terraroute/manufactured.py`) carried `"analytic-exact"`.
4. **Estimator and calibration uncertainty**: bounded by split-conformal quantile corrections (`src/terraroute/study/calibration/cqr.py::CqrUpperBound`, `src/terraroute/study/calibration/locally_weighted.py::LocallyWeightedQuantile`) and conformal risk control (`src/terraroute/study/calibration/risk_control.py::select_margin`).

The repository contains two distinct experimental generations under `src/terraroute/`:
- **September 2026 development study** (root package modules `src/terraroute/manufactured.py`, `src/terraroute/budgets.py`, `src/terraroute/model.py`, `src/terraroute/policy.py`, `src/terraroute/applicability.py`, `src/terraroute/frozen.py`, `src/terraroute/test_open.py`, and `src/terraroute/tierb_policy.py`): planar handwritten operators and exploratory test rows opened three times with full audit disclosure (`docs/VERIFICATION_MAP.md`). Those rows are development data only.
- **Redesigned confirmatory study, Phases 0 through 5** (`src/terraroute/study/`, documented in `docs/STUDY.md`): spherical ESMF/xESMF library operators (`src/terraroute/study/operators/geographic.py`), append-only hash-linked held-out guard (`src/terraroute/study/holdout.py`), spherical estates (`src/terraroute/study/estates/`), pre-execution feature frames (`src/terraroute/study/features/frame.py`), geostatistical and learned baseline ladder (`src/terraroute/study/baselines/`), upper-quantile CQR and conformal risk-control calibration (`src/terraroute/study/calibration/`), frozen canonical-JSON preregistration (`src/terraroute/study/preregistration.py`), and the single fail-closed confirmatory evaluation harness (`src/terraroute/study/confirmatory.py`, `src/terraroute/study/confirmatory_inputs.py`, `src/terraroute/study/confirmatory_statistics.py`).

### Documentation Currency Contract

`scripts/check_atbd_currency.py` enforces two invariants:
1. Citation audit (`--audit`): every repository path (`src/...`, `tests/...`, `docs/...`, `data/...`, `scripts/...`, `notes/...`, `experiments/...`, `notebooks/...`, `pixi.toml`, `pyproject.toml`, `README.md`, `AGENTS.md`) and every `<path>.py::<Symbol>` Python symbol cited in `docs/atbd/` must exist on disk.
2. Path-triggered currency (`--base` or `--paths-file`): any diff modifying governed algorithm modules under `src/terraroute/` (including `src/terraroute/test_open.py`) requires a paired update in `docs/atbd/`. Test-only edits under `tests/`, helper scripts under `scripts/`, notebooks, and general documentation outside `src/terraroute/` do not force ATBD churn.

---

## 2. Mathematical Formulation and Units/CRS Conventions

### 2.1 Coordinate Reference System, Units, and Grid Geometry

- **Horizontal coordinates**: `src/terraroute/study/operators/geographic.py::GeoGrid` stores strictly increasing 1-D longitude and latitude cell edges (`lon_edges`, `lat_edges`) in `EPSG:4326` degrees, with latitudes in `[-90.0, 90.0]` and longitude span at most `360.0` degrees (`periodic=True` requires `abs(span - 360.0) <= 1e-9`). Arrays are stored in row-major `[lat, lon]` order (`shape = (n_lat, n_lon)`), matching the `[y, x]` convention of `src/terraroute/manufactured.py::RectilinearGrid`.
- **Spherical cell areas**: `src/terraroute/study/operators/geographic.py::spherical_cell_areas` computes exact longitude-latitude spherical-box areas in square kilometers ($\text{km}^2$) on the IUGG mean sphere (`src/terraroute/study/operators/geographic.py::EARTH_RADIUS_KM`, $R = 6371.0088\ \text{km}$):

\[
A_{j,i} = R^2 \, (\lambda_{i+1} - \lambda_i) \, (\sin\phi_{j+1} - \sin\phi_j)
\]

where $\lambda$ and $\phi$ are converted from degrees to radians, so a full global grid sums to $4\pi R^2$.
- **Physical field units**: Tier A synthetic fields (`src/terraroute/study/estates/tier_a_spectral.py`) are dimensionless cell means; MRMS radar QPE (`src/terraroute/data/products/mrms.py`) and GPM IMERG V07 (`src/terraroute/data/products/imerg.py`) carry precipitation amounts/rates in millimeters ($\text{mm}$ or $\text{mm}\,\text{h}^{-1}$, registered with `semantics = "extensive"`). Timing metrics (`build_s`, `apply_s`, `runtime_s`) are in seconds ($\text{s}$), and memory metrics (`peak_mem_mb`) are in megabytes ($\text{MB}$).

### 2.2 Candidate Regridding Operators and `FRACAREA` vs `DESTAREA` Normalization

In the redesigned study, `src/terraroute/study/operators/geographic.py::OPERATORS` wraps ESMF (`esmpy`) through `xESMF` (`src/terraroute/study/operators/geographic.py::ESMF_METHODS`), caching built weights by `(method, source.key, target.key)` (`SHA-256` over edge bytes and periodicity flag) and separating weight-build latency from matrix-vector apply latency in `src/terraroute/study/operators/geographic.py::regrid_timed`:

| TerraRoute method | ESMF method | Periodicity and boundary policy | Missing-data and normalization convention |
| --- | --- | --- | --- |
| `nearest` | `nearest_s2d` | `periodic = source.periodic` | `unmapped_to_nan=True`. Single source center per target center; engine tie resolution is audited externally by `src/terraroute/study/operators/geographic.py::nearest_tie_fraction` (`NEAREST_TIE_REL_TOL = 1e-9`) under `per_axis` and `great_circle` rules. |
| `bilinear` | `bilinear` | `periodic = source.periodic`; `extrap_method=None` | `unmapped_to_nan=True`. No clamping outside outer source centers (bounded target grids lose their outer half-cell ring to `NaN`); periodic global grids use ESMF's default artificial-pole average beyond outermost centers. |
| `conservative` | `conservative_normed` | `periodic = False` (always bounded) | `unmapped_to_nan=True`. Uses ESMF `FRACAREA` normalization (`conservative_normed`), dividing overlap weights by the source-covered area of each target cell rather than full target area (`DESTAREA` / plain `conservative`). |

**`FRACAREA` vs `DESTAREA` and Great-Circle vs Spherical-Box Geometry.** Let $\Omega_{t,s}$ denote the spherical intersection area between target cell $t$ and source cell $s$, and let $A_t$ be the full area of target cell $t$. Under unnormalized `DESTAREA` (`ESMF_NORMTYPE_DESTAREA`), weights are $w^{\text{dest}}_{t,s} = \Omega_{t,s} / A_t$, conserving total extensive integral across partial boundary coverage at the cost of scaling down intensive cell means on partly covered cells. Under `FRACAREA` (`conservative_normed`, `ESMF_NORMTYPE_FRACAREA`), weights are normalized by covered target area:

\[
w^{\text{frac}}_{t,s} = \frac{\Omega_{t,s}}{\sum_{s'} \Omega_{t,s'}}
\]

so a constant field $f_s = c$ maps to $\hat{f}_t = c$ within $10^{-12}$ on every target cell with positive overlap, and cells with zero overlap become `NaN`. Because `xESMF`/`ESMF` models cell edges as **great-circle arcs** on the sphere whereas `GeoGrid` and `src/terraroute/study/estates/cases.py` define longitude-latitude cells bounded by **parallels of constant latitude** (small circles), ESMF polygon areas diverge from exact spherical-box areas by $1.5 \times 10^{-9}$ relative at $0.01^\circ$, $1.9 \times 10^{-7}$ at $0.1^\circ$, $5.1 \times 10^{-5}$ at $1^\circ$, and $5.0 \times 10^{-3}$ at $10^\circ$. Consequently, unlike the planar handwritten operators in `src/terraroute/manufactured.py::conservative_regrid` (where nested integer upsampling makes `conservative` bit-identical to `nearest`), spherical ESMF `conservative_normed` exhibits a bounded great-circle curvature leak relative to exact nested box injection (`< 1e-4` of field range at $0.01^\circ$, `< 1e-2` at $1^\circ$). Source `NaN` values propagate through every stencil without `skipna`.

### 2.3 Reference Construction and Outcome Metrics

- **Tier A continuous spectral reference**: `src/terraroute/study/estates/tier_a_spectral.py` evaluates exact closed-form integrals of truncated 2-D anisotropic Fourier series ($i, j \in \{1,\dots,6\}$, spectral slope $\beta$, anisotropy $\alpha$, wet-support square fraction $w$) over spherical longitude-latitude boxes, integrating $\cos(a\phi + c)\cos\phi\,d\phi$ analytically on the sphere so source and target grids share exact mass up to floating-point rounding.
- **Tier B spherical-box self-reference**: `src/terraroute/study/estates/cases.py::product_cases` constructs three geometries from native product windows:
  1. *Shifted* (factor 1, half-cell interior edge shift): exact spherical-box overlap mean $\bar{f}_t = (\sum_s A_{ts} f_s) / (\sum_s A_{ts})$. Marked `accuracy_discrimination = "vacuous-exact-agreement"` for `conservative` (`src/terraroute/data/contract.py::filter_discriminating_labels`).
  2. *Reconstruction* (integer coarsening factor $\ge 2$, regridded back to native grid).
  3. *Unnested* (odd `coarse_cells` coprime with and smaller than `factor`, such as $4:3$, breaking nested cell alignment).
- **Primary error and conservation metrics** (`src/terraroute/eval/metrics.py`, `src/terraroute/study/estates/writer.py`):
  - Weighted RMSE over valid scored target cells $c$ with spherical-box area weights $w_c$:

\[
\mathrm{RMSE} = \sqrt{\frac{\sum_c w_c (\hat{y}_c - y_c)^2}{\sum_c w_c}}
\]

  - Excess error (regret) across complete candidate sets $\mathcal{M}_c = \{\text{nearest}, \text{bilinear}, \text{conservative}\}$:

\[
\mathrm{regret}(c, m) = \mathrm{RMSE}(c, m) - \min_{k \in \mathcal{M}_c} \mathrm{RMSE}(c, k)
\]

  - Relative conservation defect (`conservation_defect_rel`), where `src/terraroute/study/estates/writer.py::EstateWriter._write_case` and `src/terraroute/study/estates/writer.py::EstateWriter._label_row` branch on `case.source.shape != case.target.shape`:
    - On same-shape rows in `EstateWriter` (`case.source.shape == case.target.shape`, i.e., Tier B shifted rows), domain-total integral defect normalized by the weighted $L_1$ reference integral (noting that the older September 2026 planar `src/terraroute/manufactured.py` study normalized by $|\sum_c w_c y_c|$):

\[
\mathrm{defect}_{\text{total}} = \frac{\bigl|\sum_c w_c (\hat{y}_c - y_c)\bigr|}{\max\bigl(\sum_c w_c |y_c|,\ \epsilon_{\text{tiny}}\bigr)}
\]

    - On different-shape rows (`case.source.shape != case.target.shape`, which includes all redesigned Phase 2 to Phase 5 Tier A spectral rows because `refinement in (1.5, 2.0, 3.0, 4.0)` in `src/terraroute/study/estates/tier_a_spectral.py`, as well as Tier B reconstruction and unnested coarsening rows), `src/terraroute/study/estates/writer.py::_block_conservation` computes the per-source-block valid-area $L_1$ re-aggregation defect over source cells $b$ with scored area $w_b$ and coarse source value $c_b$:

\[
\mathrm{defect}_{\text{block}} = \frac{\sum_b w_b |\mathrm{agg}_b(\hat{y}) - c_b|}{\max\bigl(\sum_b w_b |c_b|,\ \epsilon_{\text{tiny}}\bigr)}
\]

### 2.4 Log-Scale Conformalized Quantile Regression and Conformal Risk Control

1. **Train-only upper log-error quantile** (`src/terraroute/study/calibration/upper_quantile.py::UpperQuantile`): fits `HistGradientBoostingRegressor(loss="quantile", quantile=1 - alpha, early_stopping=False)` on training rows only for $y = \log(E + \varepsilon_m)$, with outcome-specific numerical floors fixed in `src/terraroute/study/calibration/upper_quantile.py::EPSILON`:
   - $\varepsilon_{\mathrm{rmse}} = 10^{-8}$
   - $\varepsilon_{\mathrm{conservation\_defect\_rel}} = 10^{-12}$
2. **One-sided CQR upper bound** (`src/terraroute/study/calibration/cqr.py::CqrUpperBound`, selected for Tier A and IMERG at $1 - \alpha = 0.90$): computes conformity scores $s_{u,m} = \log(E_{u,m} + \varepsilon) - \hat{q}_{1-\alpha}(u, m)$, reduces to one exchangeability-unit maximum $S_u = \max_{m} s_{u,m}$ per `config_id` (`src/terraroute/conformal.py::grouped_max_radius`), takes the finite-sample order statistic $\hat{Q}_{1-\alpha}$ at rank $\lceil (n + 1)(1 - \alpha) \rceil / n$ (`src/terraroute/conformal.py::finite_sample_quantile`, `+inf` when $n$ is too small), and returns:

\[
U_{\mathrm{CQR}}(u, m) = \exp\bigl(\hat{q}_{1-\alpha}(u, m) + \hat{Q}_{1-\alpha}\bigr) - \varepsilon
\]

3. **Locally weighted residual score** (`src/terraroute/study/calibration/locally_weighted.py::LocallyWeightedQuantile`, selected for MRMS; family-unit counterpart in `src/terraroute/study/calibration/hierarchical.py`): calibrates a dimensionless multiplier $\hat{M}_{1-\alpha}$ from unit maxima of scaled residuals $r_{u,m} / \hat{\sigma}_{u,m}$ (with spreads $\hat{\sigma}_{u,m} > 0$ floored at $10^{-8}$).
4. **Conformal risk control on execute-or-validate margins** (`src/terraroute/study/calibration/risk_control.py::select_margin`): for each tolerance level $\boldsymbol{\tau}$, defines per-row log headroom directly from `UpperQuantile` predictions (`src/terraroute/study/calibration/risk_control.py::headroom`):

\[
h(u, m) = \min_{o \in \mathcal{O}_{\mathrm{app}}(u)} \Bigl(\log(\tau_o + \varepsilon_o) - \hat{q}_{1-\alpha,o}(u, m)\Bigr)
\]

At margin $\lambda$ on `margin_grid` ($[-1.0, 3.0]$ in steps of $0.05$), candidate $m$ is supported iff $h(u, m) > \lambda$. The policy executes the cheapest supported candidate in `cost_order = ("nearest", "bilinear", "conservative")` and incurs raw event loss $L_{\mathrm{raw}}(u; \lambda) = \mathbb{1}[\text{executed} \wedge \exists o:\ E_{u,m^*,o} > \tau_o]$ (`src/terraroute/study/calibration/risk_control.py::raw_event_losses`). Because tightening $\lambda$ can drop a cheaper candidate in favor of a costlier one, raw loss is non-monotone and is monotonicized from the cautious right-hand side (`src/terraroute/study/calibration/risk_control.py::event_losses`):

\[
L_{\mathrm{mono}}(u; \lambda_k) = \max_{j \ge k} L_{\mathrm{raw}}(u; \lambda_j)
\]

`select_margin` picks the smallest $\lambda_k$ satisfying finite-sample corrected risk:

\[
\hat{R}_{\mathrm{corr}}(\lambda_k) = \frac{1 + \sum_{u=1}^{n} L_{\mathrm{mono}}(u; \lambda_k)}{n + 1} \le \alpha
\]

or $\lambda^* = +\infty$ (abstain on all cases) when no grid point qualifies.

---

## 3. Candidate Routing and Refusal/Abstention Rules

### 3.1 Pre-Execution Feature Boundary and Baseline/Model Ladder

All predictors read only pre-execution source-field and grid-pair features (`src/terraroute/study/features/frame.py::LADDER_NUMERIC_INPUTS` and `src/terraroute/study/features/frame.py::LADDER_CATEGORICAL_INPUTS`: 13 numeric descriptors from the coarse source field and grid geometry, plus 5 categorical variables). Reference fields, target coordinates, and family identifiers are excluded.

| Ladder component | Governing module and entry point | Routing / prediction rule |
| --- | --- | --- |
| Fixed baseline (`fixed_bilinear`) | `src/terraroute/study/baselines/physics_rule.py::select_baseline` | Selects `bilinear` across all three estates after validation excess-error comparison against `nearest`, `conservative`, and the semantics-only physics rule. |
| Geostatistical comparator (`expected_error`) | `src/terraroute/study/baselines/covariance_fit.py`, `src/terraroute/study/baselines/estimation_variance.py`, `src/terraroute/study/baselines/expected_error.py::route` | Fits an empirical spatial covariance model to the coarse source field in each pair `.nc` file, derives method estimation variance, routes to lowest expected error, breaks ties by `cost_order`, and falls back to `bilinear` if covariance fitting fails. |
| Additive spline model | `src/terraroute/study/baselines/additive.py` | Per-method cubic spline GAM with ridge penalty selected on training folds (eliminated at validation). |
| Boosted trees (`rung 3`) | `src/terraroute/study/baselines/gradient_boosting.py` | `HistGradientBoostingRegressor` (`max_iter=60`, `learning_rate=0.1`, `min_samples_leaf=12`, `early_stopping=False`); preregistered primary H1 model on Tier A (`seed=0`, pinned in `data/models/rung-3-tier-a/rung-3-tier-a-seed0.bin`). |
| Coarse-field CNN (`rung 4`) | `src/terraroute/study/baselines/cnn.py`, `src/terraroute/tierb_cnn.py` | Two $3 \times 3$ convolution layers (`16`, `32` filters) over normalized coarse field + validity mask, global average pooling joined with tabular inputs and one-hot method encoding (`64` units, `softplus` output, `AdamW`); 3-seed mean is the preregistered primary H1 model on IMERG (`seeds=(0, 1, 2)`). |

### 3.2 Runtime Abstention and Data-Integrity Refusal Gates

TerraRoute enforces two distinct classes of refusal:
1. **Scientific abstention (`validate_first`)**:
   - In Phase 4/5 conformal risk control (`src/terraroute/study/calibration/risk_control.py::raw_event_losses`), when no candidate satisfies $h(u, m) > \lambda^*$ (including whenever $\lambda^* = +\infty$, or when `CqrUpperBound` / `LocallyWeightedQuantile` returns `+inf` due to insufficient calibration units), no candidate is executed automatically and the advisor directs the caller to validate his output directly against his tolerances.
   - In the September study (`src/terraroute/policy.py::select_plan`, `src/terraroute/tierb_policy.py::route_with_applicability`), `src/terraroute/applicability.py::ApplicabilityModel` vetoes automatic routing whenever a categorical level is unseen, a calibration-constant feature drifts, or robust $k=5$ nearest-neighbor distance exceeds the 95% leave-one-out calibration quantile. (In the frozen confirmatory preregistration `data/preregistration/preregistration.json`, `envelope.in_analysis = false` and H4 is untested.)
2. **Fail-closed pipeline and data-hygiene refusals**:
   - `src/terraroute/study/holdout.py::HoldoutGuard` raises `src/terraroute/study/holdout.py::HeldOutDataError` on any overlap with the 8 held-out 1-degree regions (`data/holdout/holdout-manifest.json`, `data/holdout/holdout-manifest.2.json`), calendar year 2026, held-out Tier A parameter intervals (`src/terraroute/study/holdout.py::HeldOutRange`, half-open `(low_exclusive, high_inclusive]`), naive timestamps, missing Tier A draw parameters, or drifted window registries.
   - `src/terraroute/study/preregistration.py::freeze` and `src/terraroute/study/preregistration.py::cross_check` raise `src/terraroute/study/preregistration.py::PreregistrationError` or `FileExistsError` if canonical sorted-key JSON hashes (`data/preregistration/preregistration.json.sha256`), `data/estates/SHA256SUMS`, split salt/fractions (`src/terraroute/study/features/frame.py::SPLIT_SALT`, `"terraroute-ladder-split-v1"`, `60/20/20`), `EPSILON`, or pinned model SHA-256 digests disagree.
   - `src/terraroute/study/confirmatory.py` (`src/terraroute/study/confirmatory.py::RunRefused`, `src/terraroute/study/holdout.py::HeldOutDataError`) verifies `src/terraroute/study/confirmatory.py::CLARIFICATIONS_SHA256` (`data/preregistration/clarifications-2026-11-23.md`), `src/terraroute/study/confirmatory.py::AVAILABILITY_SHA256` (`data/preregistration/clarifications-2026-11-29.md`), clean git commit SHA, `src/terraroute/study/holdout.py::ConfirmatoryGuard` binding, and 180 `data/confirmatory/SHA256SUMS` digests across 45 exports before reading any held-out row, and writes `RUN-STARTED.json` create-only before staging so a confirmatory run cannot be repeated (`data/confirmatory/README.md`).
   - `src/terraroute/study/operators/geographic.py` raises `src/terraroute/study/operators/geographic.py::EngineUnavailable` when `xesmf`/`esmpy` is absent and `ValueError` on non-monotonic, non-finite, out-of-range, or invalidly periodic grid edges.

---

## 4. Benchmark and Oracle Evidence

### 4.1 Automated Unit and Engine Witnesses

| Claim / invariant | Reference or oracle | Tolerance / bar | Witness in `tests/` |
| --- | --- | --- | --- |
| Spherical-box areas tile sphere and match ESMF polygons at estate resolution | Closed-form $4\pi R^2$ and `xesmf.util.cell_area` (`xesmf 0.9.2`, `esmpy 8.9.1`) | $1.5 \times 10^{-9}$ rel at $0.01^\circ$; $5.1 \times 10^{-5}$ at $1^\circ$ | `tests/test_study_operators.py::test_spherical_cell_areas_tile_the_sphere_and_shrink_poleward`, `tests/test_study_operators.py::test_spherical_cell_areas_match_esmf_polygon_areas_at_estate_resolution` |
| `conservative_normed` (`FRACAREA`) preserves constants; `bilinear` leaves unmapped outer ring `NaN` | Analytic constant field; ESMF `extrap_method=None` | $10^{-12}$ constant preservation; 76 unmapped outer cells on $20 \times 20$ target | `tests/test_study_operators.py::test_constant_preserved_and_bilinear_leaves_the_outer_ring` |
| Spherical ESMF nested-refinement curvature leak vs planar bit-exact nesting identity | Exact nested factor-2 box injection | $< 10^{-4}$ of range at $0.01^\circ$; $< 10^{-2}$ at $1^\circ$ | `tests/test_study_operators.py::test_conservative_leak_on_a_nested_refinement_is_bounded`, `tests/test_products_geometry.py::test_exact_factor_two_nesting_makes_nearest_and_conservative_one_operator` |
| Coprime 4:3 unnested coarsening breaks `conservative == nearest` and separates block $L_1$ from domain total | Exact overlap self-reference | Block $L_1$ $0.160$ (`conservative`) vs rounding domain total | `tests/test_products_geometry.py::test_unnested_four_to_three_geometry_breaks_the_nesting_identity`, `tests/test_products_geometry.py::test_block_conservation_label_sits_beside_the_domain_total` |
| Sorted 4-candidate nearest-tie search and great-circle tie rule match dense / `cKDTree` references | Dense distance matrix (200 random grids) and `scipy.spatial.cKDTree` ($10^6$ cells) | Exact boolean tie-flag equality at `NEAREST_TIE_REL_TOL = 1e-9` | `tests/test_study_operators.py::test_sorted_axis_tie_search_matches_the_dense_search`, `tests/test_study_operators.py::test_great_circle_rule_matches_a_kd_tree_on_unit_vectors` |
| Append-only `HoldoutManifest` chain and `HoldoutGuard` fail-closed refusal | Canonical SHA-256 chain | 100% refusal on held-out windows, years, ranges, or drifted registries | `tests/test_study_holdout.py::test_guard_refuses_held_out_windows_by_name_and_by_ground`, `tests/test_study_holdout.py::test_guard_refuses_a_registry_that_drifted_from_the_frozen_windows` |
| One-sided log-CQR and locally weighted grouped unit coverage | Synthetic exchangeable multi-row events | Empirical unit coverage $\ge 1 - \alpha$; `+inf` bound when $n < 9$ at $0.90$ | `tests/test_study_calibration_cqr.py::test_units_are_covered_at_the_nominal_level_over_many_seeds`, `tests/test_study_calibration_locally_weighted.py::test_weighted_radius_covers_both_families_where_the_constant_radius_misses_one` |
| Monotone conformal risk-control margin selection | Angelopoulos et al. (2024) Corollary 1 finite-sample bound | $\hat{R}_{\mathrm{corr}}(\lambda^*) \le \alpha$; raw loss non-monotonicity repaired | `tests/test_study_calibration_risk_control.py::test_the_raw_loss_rises_when_a_more_cautious_margin_changes_the_cheapest_plan`, `tests/test_study_calibration_risk_control.py::test_the_margin_is_the_least_cautious_one_whose_corrected_risk_is_at_most_alpha` |
| Confirmatory Holm step-down familywise error and bootstrap stream determinism | Preregistered $B = 2000$ whole-family resamples (`seed = 20261122`) | 12-decimal bound rounding (`0.85`, `0.15`); pre-marker fail-closed refusal | `tests/test_study_confirmatory_statistics.py::test_one_generator_draws_the_matrices_in_per_estate_order_for_every_estate`, `tests/test_study_confirmatory.py::test_an_unknown_or_dirty_commit_is_refused_before_the_marker` |

### 4.2 Single Held-Out Confirmatory Record and External Benchmark Reservations

As recorded in `README.md`, `data/preregistration/preregistration.json`, `data/calibration/phase4-record.json`, `data/confirmatory/README.md`, `data/confirmatory/SHA256SUMS`, and `scripts/results_from_record.py`, the single held-out confirmatory run executed once on December 3, 2026 across 45 available exports (72,616 cases across 12,188 families: 12,000 Tier A cases/families across 6 out-of-range designs; 45,280 MRMS cases across 124 families; 15,336 IMERG cases across 64 families; 1 held-out MRMS window excluded prior to testing via `data/preregistration/clarifications-2026-11-29.md` due to zero station precipitation):
- **H1 (RMSE regret skill, supported, Holm $p = 0.0015$)**: Tier A `rung 3` boosted trees beat `fixed_bilinear` by $+0.000803$ RMSE and `expected_error` by $+0.002115$ RMSE; IMERG 3-seed `rung 4` CNN beat `fixed_bilinear` by $+0.009020$ RMSE and `expected_error` by $+0.009506$ RMSE (MRMS excluded from H1 at preregistration).
- **H2 (90% signed upper-bound event coverage vs $> 85\%$ bar, supported, Holm $p = 0.020$)**: Tier A CQR $85.75\%$ ($p = 0.0100$), MRMS signed locally weighted $92.12\%$ ($p = 0.00050$; descriptive unsigned coverage $88.42\%$), IMERG CQR $87.75\%$ ($p = 0.00050$).
- **H3 (Execute-or-validate violation rate vs $< 15\%$ bar, composite verdict inconclusive, Holm $p = 1.0$)**: all 6 MRMS and IMERG tolerance levels passed ($1.41\%$ to $10.03\%$ violation risk at $22.66\%$ to $85.44\%$ execution share, component $p = 0.00050$), whereas all 3 Tier A levels had execution shares below the $5\%$ non-vacuity floor ($0.00\%$, $0.00\%$, $1.99\%$).
- **External MIRA and CERFACS reservations** (`data/holdout/holdout-manifest.json`, `src/terraroute/study/holdout.py::proposed_manifest`, `docs/STUDY.md`): the frozen held-out manifest reserves MIRA (`10.5281/zenodo.5518065`, including its regular longitude-latitude $2^\circ \to 1^\circ$ `90x180` to `180x360` sample fields `AnalyticalFun1`, `AnalyticalFun2`, `CloudFraction`, `Topography`, and `TotalPrecipWater`) and CERFACS (`10.5281/zenodo.5343166`) as `external_tests`, deferred to the Omni-Parity expansion (`docs/ZENITH_ROADMAP.md`).

**What this evidence does not show:** real atmospheric ground-truth accuracy for IMERG or MRMS; coverage guarantees under covariate/distribution shift beyond calibration exchangeability (Tier A design 5 dropped to $79.30\%$ individually while pooled Tier A reached $85.75\%$); non-vacuous automatic execution on Tier A under strict RMSE tolerances; unstructured mesh, curvilinear swath, polar/projected CRS, vector, categorical, or bounded-fraction regridding; or confirmatory skill on external MIRA/CERFACS tables.

---

## 5. Audited Discrepancies and Bounded Limitations

Auditing `src/terraroute/` and `tests/` against `docs/ATBD.md`, `docs/STUDY.md`, `docs/VERIFICATION_MAP.md`, and `data/` identified seven concrete algorithmic nuances and scope boundaries:

1. **Historical `docs/ATBD.md` ends at Version 1.7 (November 8, 2026) and omits Phases 2 through 5.** Sections 7 through 12 of `docs/ATBD.md` document only the September 2026 development study (`ManufacturedBudgets`, `TIERB_REGISTERED_BUDGETS`, isotonic pass-probability ECE, `ApplicabilityModel`, `select_plan`, `FROZEN`, and the September 3, 2026 test-open reanalysis). None of the redesigned-study modules under `src/terraroute/study/features/frame.py`, `src/terraroute/study/baselines/` (including geostatistical `src/terraroute/study/baselines/covariance_fit.py`, `src/terraroute/study/baselines/estimation_variance.py`, and `src/terraroute/study/baselines/expected_error.py`), `src/terraroute/study/calibration/` (`src/terraroute/study/calibration/upper_quantile.py`, `src/terraroute/study/calibration/cqr.py`, `src/terraroute/study/calibration/locally_weighted.py`, `src/terraroute/study/calibration/hierarchical.py`, and `src/terraroute/study/calibration/risk_control.py`), `src/terraroute/study/preregistration.py`, or `src/terraroute/study/confirmatory.py` (`src/terraroute/study/confirmatory_inputs.py`, `src/terraroute/study/confirmatory_statistics.py`) appear in historical `docs/ATBD.md`. This supplement (`docs/atbd/README.md`) supplies the Phase 0 through Phase 5 theoretical record while preserving historical Version 1.7 intact.
2. **H2 calibrated upper bounds vs H3 `UpperQuantile` risk-control headroom.** Informally describing H3 as checking whether a candidate's 90% calibrated upper bound clears every applicable tolerance would misstate the implementation. In `src/terraroute/study/calibration/risk_control.py::headroom` and `src/terraroute/study/confirmatory_inputs.py`, H3 never inputs the H2 CQR additive correction (`CqrUpperBound.correction`) or MRMS's `LocallyWeightedQuantile` spread multiplier; instead, H3 evaluates raw train-fitted `UpperQuantile` log predictions $\hat{q}_{0.9}(u, m) + \lambda < \log(\tau + \varepsilon)$ across all three estates (including MRMS) and calibrates $\lambda^*$ directly in `data/calibration/phase4-record.json` so calibration rows are not double-used between H2 and H3.
3. **Two-sided calibration vs one-sided confirmatory evaluation on MRMS locally weighted bounds.** `src/terraroute/study/calibration/locally_weighted.py::LocallyWeightedQuantile.calibrate` rejects negative residuals and calibrates its multiplier on unsigned two-sided absolute errors $|E - \hat{E}| / \hat{\sigma}$, whereas `src/terraroute/study/confirmatory_statistics.py` (bound by `data/preregistration/clarifications-2026-11-23.md`) evaluates H2 on MRMS via the one-sided signed upper inequality $(E - \hat{E}) / \hat{\sigma} \le \hat{M}_{0.9}$ ($92.12\%$ signed vs $88.42\%$ unsigned). Calibrating on $|E - \hat{E}|$ and testing on $(E - \hat{E})$ makes the one-sided upper bound conservative when under-predictions occur.
4. **Dual mathematical meaning of `conservation_defect_rel` and `FRACAREA` boundary behavior.** As noted in Section 2.2 and Section 2.3, `ESMF_METHODS["conservative"] = "conservative_normed"` uses `FRACAREA` normalization rather than `DESTAREA` (`src/terraroute/study/operators/geographic.py`), and `src/terraroute/study/estates/writer.py::EstateWriter._write_case` branches on `case.source.shape != case.target.shape`: same-shape Tier B shifted rows store global domain-total integral error normalized by $\max(\sum_c w_c |y_c|, \epsilon_{\text{tiny}})$ (`src/terraroute/study/estates/writer.py::EstateWriter._label_row`), whereas all different-shape rows (including all redesigned Phase 2 to Phase 5 Tier A spectral rows with `refinement in (1.5, 2.0, 3.0, 4.0)` as well as Tier B reconstruction and unnested rows) store per-source-block $L_1$ re-aggregation error (`src/terraroute/study/estates/writer.py::_block_conservation`, `tests/test_products_geometry.py::test_block_conservation_label_sits_beside_the_domain_total`). On unnested 4:3 coarsening, first-order conservative remapping conserves global mass to machine precision while incurring a $0.160$ per-block $L_1$ defect, exceeding all three preregistered conservation tolerances (`0.001`, `0.01`, `0.05`).
5. **Tier A H3 vacuity at the floor of `decision.margin_grid`.** In `data/preregistration/preregistration.json`, `decision.margin_grid` starts at $\lambda = -1.0$, and Phase 4 calibration (`data/calibration/phase4-record.json`) selected $\lambda^* = -1.0$ for all three Tier A tolerance levels. Because Tier A's `UpperQuantile` predictions remain large relative to $\tau \in \{0.02, 0.05, 0.10\}$ even after subtracting $1.0$ log unit, Tier A executed only $0.00\%$, $0.00\%$, and $1.99\%$ of held-out configs (below `min_execution_share = 0.05`), forcing composite H3 to `inconclusive` (`Holm p = 1.0`).
6. **Legacy `terra_downscale.study.*` module names in frozen preregistration JSON.** `data/preregistration/preregistration.json` records `terra_downscale.study.baselines.gradient_boosting`, `terra_downscale.study.baselines.cnn`, and `terra_downscale.study.calibration.upper_quantile` from before the package rename to `terraroute`. `src/terraroute/study/preregistration.py::resolve_module` (`src/terraroute/study/preregistration.py::_LEGACY_MODULES`) rewrites those prefixes at import check time so the frozen SHA-256 digest (`data/preregistration/preregistration.json.sha256`) remains valid.
7. **External MIRA/CERFACS and non-rectilinear scope boundaries.** `src/terraroute/study/holdout.py::proposed_manifest` (`data/holdout/holdout-manifest.json`) reserves MIRA (`10.5281/zenodo.5518065`) and CERFACS (`10.5281/zenodo.5343166`) metric tables as `external_tests`, but neither is wired into `src/terraroute/study/confirmatory.py`. Evaluating global regular longitude-latitude $2^\circ \to 1^\circ$ grids with the planar September operators (`src/terraroute/manufactured.py`) rather than spherical `src/terraroute/study/operators/geographic.py` introduces artificial pole and $0^\circ/360^\circ$ seam discrepancies (`0.5` to `0.6` units vs interior error). Unstructured meshes, curvilinear GOES ABI swaths, `pyresample` operators (installed in `pixi.toml` and queried by `src/terraroute/study/operators/geographic.py::engine_versions` but uncalled in candidate routing), categorical fields, bounded fractions, and vector fields remain tracked under `docs/ZENITH_ROADMAP.md`.

---

## 6. References

- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). Conformal risk control. *International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.2208.02814
- Bulgin, C. E., Thomas, C. M., Waller, J. A., & Woolliams, E. R. (2022). Representation uncertainty in the Earth sciences. *Earth and Space Science*, 9, e2021EA002129. https://doi.org/10.1029/2021EA002129
- Huffman, G. J., Bolvin, D. T., Braithwaite, D., Hsu, K.-L., Joyce, R. J., Kidd, C., Nelkin, E. J., Sorooshian, S., Stocker, E. F., Tan, J., Wolff, D. B., & Xie, P. (2020). Integrated Multi-satellitE Retrievals for GPM (IMERG), version 06. In *Satellite Precipitation Measurement* (Vol. 1, pp. 343-353). Springer. https://doi.org/10.1007/978-3-030-24568-9_19
- Jones, P. W. (1999). First- and second-order conservative remapping schemes for grids in spherical coordinates. *Monthly Weather Review*, 127(9), 2204-2210. https://doi.org/10.1175/1520-0493(1999)127<2204:FASOCR>2.0.CO;2
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association*, 113(523), 1094-1111. https://doi.org/10.1080/01621459.2017.1307116
- Mahadevan, V. S., Guerra, J. E., Jiao, X., Kuberry, P., Li, Y., Ullrich, P. A., Marsico, D. H., Jacob, R., Bochev, P., & Jones, P. W. (2022). Metrics for intercomparison of remapping algorithms (MIRA) protocol applied to Earth system models. *Geoscientific Model Development*, 15, 6601-6635. https://doi.org/10.5194/gmd-15-6601-2022
- Romano, Y., Patterson, E., & Candes, E. (2019). Conformalized quantile regression. *Advances in Neural Information Processing Systems*, 32, 3543-3553.
- Taylor, K. E. (2024). Truly conserving with conservative remapping methods. *Geoscientific Model Development*, 17, 415-430. https://doi.org/10.5194/gmd-17-415-2024
- Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic learning in a random world*. Springer.
- Zhang, J., Howard, K., Langston, C., Kaney, B., Qi, Y., Tang, L., Grams, H., Wang, Y., Cocks, S., Martinaitis, S., Arthur, A., Cooper, K., Brogden, J., & Kitzmiller, D. (2016). Multi-Radar Multi-Sensor (MRMS) quantitative precipitation estimation: Initial operating capabilities. *Bulletin of the American Meteorological Society*, 97(4), 621-638. https://doi.org/10.1175/BAMS-D-14-00174.1
