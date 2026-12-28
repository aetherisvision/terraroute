# TerraRoute ATBD Supplement — Wave 1 Model Ladder, Quantile GBDT, CUDA CNN & Constraint-Aware H1 Regret

## 1. Scope and Backward Compatibility

Wave 1 (AMS *AIES*) upgrades the four-rung TerraRoute model ladder and its validation tolerance anchoring without altering any Study 1 (`0.2`–`0.7`) public API or confirmatory baseline invariant:

- Study 1 Rung 1 (`src/terraroute/study/baselines/physics_rule.py::PHYSICS_RULE`, `src/terraroute/study/baselines/physics_rule.py::score_choice`, `src/terraroute/study/baselines/physics_rule.py::select_baseline`), Rung 2 (`src/terraroute/study/baselines/additive.py::AdditiveModel`), Rung 3 (`src/terraroute/study/baselines/gradient_boosting.py::BoostedModel`), Rung 4 (`src/terraroute/study/baselines/cnn.py::CnnModel` with default `src/terraroute/study/baselines/cnn.py::MAX_EPOCHS` = 60 and 2-channel `[field, mask]` input), geostatistical expected-error routing (`src/terraroute/study/baselines/expected_error.py::route`), and MRMS/IMERG RMSE tolerance calculation (`src/terraroute/study/calibration/tolerance_levels.py::run`) retain their exact Study 1 signatures and behavior.
- Wave 1 adds native quantile-loss GBDT `(q10, q50, q90)` with physics conservation/rotation priors, CUDA T4 GPU-ready multi-channel CNN training with cosine learning-rate scheduling and whole-family cluster bootstrap CIs, constraint-aware (budget-feasible) H1 regret evaluation, explicit covariance fit-failure telemetry and vector refusal in geostatistical expected-error routing, Schema `0.8` feature support across the additive and boosted rungs, and dimensionless `NRMSE` plus physical/conservation tolerance grids.

---

## 2. Constraint-Aware (Budget-Feasible) H1 Regret & Physical Admissibility

### 2.1 Six-Class Physical Admissibility (`src/terraroute/study/baselines/physics_rule.py`)

Unconstrained RMSE regret can reward physically invalid operators—for example, non-conservative bilinear smoothing on `flux_extensive` precipitation fields, numeric averaging on `categorical` land-cover classes, non-monotone higher-order overshoot on `bounded_fraction` fields, or unrotated scalar averaging of `grid_relative` (`uvRelativeToGrid = 1`) horizontal winds.

`src/terraroute/study/baselines/physics_rule.py::PhysicalConstraints` and `src/terraroute/study/baselines/physics_rule.py::admissible_row_mask` evaluate per-row admissibility across all six normalized `src/terraroute/data/contract.py::QUANTITY_CLASSES` (mapped from legacy `0.2`–`0.7` semantics via `src/terraroute/data/contract.py::normalize_quantity_class`):

| Quantity Class | Default Pre-Execution Admissible Set | Optional Outcome Budget Check |
| --- | --- | --- |
| `flux_extensive`, `cell_total` | `src/terraroute/study/baselines/physics_rule.py::CONSERVATIVE_METHODS` (when `require_conservative_for_extensive=True`) | `abs(conservation_defect_rel) <= max_abs_conservation_defect` |
| `categorical` | `src/terraroute/study/baselines/physics_rule.py::DISCRETE_METHODS` | — |
| `bounded_fraction` | `src/terraroute/study/baselines/physics_rule.py::MONOTONE_BOUNDED_METHODS` | `bound_overshoot <= max_bound_overshoot` |
| `vector` | Refuses `unrotated_*`/`scalar_*` methods and unrotated candidates when `vector_frame='grid_relative'` or `uv_relative_to_grid=True` | — |
| `smooth_intensive` | All candidate interpolation/conservative methods | — |

Pre-execution routing priors call `admissible_row_mask(..., include_outcome_budgets=False)`, reading strictly `frame.inputs` with zero reference or outcome leakage. The six-class default physics rule is provided by `src/terraroute/study/baselines/physics_rule.py::WAVE1_PHYSICS_RULE` and `src/terraroute/study/baselines/physics_rule.py::wave1_physics_rule`.

### 2.2 Budget-Feasible H1 Regret (`src/terraroute/study/baselines/physics_rule.py::score_constrained_choice`)

For each configuration $c$ with non-empty feasible candidate set $\mathcal{F}(c)$ (under `include_outcome_budgets=True`), let $y^*_{\text{feas}}(c) = \min_{m \in \mathcal{F}(c)} y(c, m)$ denote the budget-feasible oracle and $y_{\text{worst}}(c) = \max_{m \in \mathcal{M}(c)} y(c, m)$ denote the worst candidate outcome:

\[
\mathrm{regret}_{\text{feas}}(c, m_{\text{chosen}}) =
\begin{cases}
y(c, m_{\text{chosen}}) - y^*_{\text{feas}}(c) \ge 0, & m_{\text{chosen}} \in \mathcal{F}(c), \\
\pi_{\text{infeas}}, & m_{\text{chosen}} \notin \mathcal{F}(c),
\end{cases}
\]

where $\pi_{\text{infeas}}$ is the caller's positive `infeasible_penalty` when supplied, or $\max\bigl(y_{\text{worst}}(c) - y^*_{\text{feas}}(c),\, y^*_{\text{feas}}(c),\, 1.0\bigr)$ by default. `score_constrained_choice` reports `feasible_choice_rate` and `infeasible_choice_rate` alongside `mean_regret`, `median_regret`, `max_regret`, and `zero_regret_rate` (counting only feasible zero-regret selections). `src/terraroute/study/baselines/physics_rule.py::select_constrained_baseline` and `src/terraroute/study/baselines/additive.py::compare_with_constrained_baseline` apply this criterion on complete validation configurations.

---

## 3. Native Quantile-Loss GBDT & Schema `0.8` Additive Compatibility

### 3.1 Quantile GBDT `(q10, q50, q90)` (`src/terraroute/study/baselines/gradient_boosting.py::QuantileBoostedModel`)

`QuantileBoostedModel` fits one `HistGradientBoostingRegressor(loss="quantile", quantile=q, categorical_features="from_dtype", early_stopping=False)` per level in `src/terraroute/study/baselines/gradient_boosting.py::QUANTILE_LEVELS` (`(0.10, 0.50, 0.90)`) strictly on `train` rows under the OpenMP cap of `src/terraroute/compute_threads.py::fit_threads`:

- **Monotonic quantile crossing protection (`src/terraroute/study/baselines/gradient_boosting.py::enforce_monotonic_quantiles`)**: independent pinball fits can occasionally cross in sparse feature regions. Row-wise Chernozhukov rearrangement (`np.sort(raw, axis=1)`) plus optional lower clipping at zero guarantees $0 \le \hat{q}_{10} \le \hat{q}_{50} \le \hat{q}_{90}$ for every row while remaining optimal in $L_p$ rearrangement distance.
- **Physics priors in routing**: `QuantileBoostedModel.route` applies `PhysicalConstraints` pre-execution masking (`use_physics_priors=True` by default) so inadmissible candidates are excluded before selecting the lowest predicted quantile (`decision_quantile=0.50` default, or `0.90` for upper-quantile risk-averse routing).
- **Schema `0.8` auto-detection**: both `QuantileBoostedModel.fit` and `src/terraroute/study/baselines/additive.py::AdditiveModel.fit` automatically read `src/terraroute/study/features/frame.py::SCHEMA_08_NUMERIC_INPUTS` and `src/terraroute/study/features/frame.py::SCHEMA_08_CATEGORICAL_INPUTS` when present in `frame.inputs`, while preserving the exact Study 1 18-input contract on Schema `0.2`–`0.7` frames.

---

## 4. CUDA-Ready Multi-Channel CNN & Family-Cluster Bootstrap CIs

### 4.1 Device Placement, Cosine LR Schedule & Multi-Channel Inputs (`src/terraroute/study/baselines/cnn.py`)

- **Device resolution (`src/terraroute/study/baselines/cnn.py::resolve_device`)**: `device="auto"` (or `None`) selects `cuda` on NVIDIA T4 / GPU workers when `torch.cuda.is_available()` is `True` and falls back cleanly to `cpu` in CPU-only CI runners. Explicit `device="cuda"` fails closed with `RuntimeError` when CUDA is unavailable. `CnnModel.save` moves tensors to CPU before serialization and `CnnModel.load` maps checkpoints onto the resolved target device with `weights_only=True`.
- **Wave-1 training budget & cosine annealing (`src/terraroute/study/baselines/cnn.py::CnnModel.fit_wave1`)**: Wave 1 targets `src/terraroute/study/baselines/cnn.py::WAVE1_EPOCH_RANGE` (`(120, 150)`) with default `src/terraroute/study/baselines/cnn.py::WAVE1_MAX_EPOCHS` (`150`, overridable for fast unit tests) and `lr_schedule="cosine"` (`CosineAnnealingLR` decaying to `learning_rate * min_lr_ratio`), recording per-epoch learning rates in `lr_history`.
- **Multi-channel image inputs (`src/terraroute/study/baselines/cnn.py::INPUT_MODES`)**:
  1. `scalar_mask` (2 channels `[field, mask]`): Study 1 architecture (`src/terraroute/tierb_cnn.py::_TierBCNNNet`, 8,145 parameters on all 13 numeric inputs + 3 methods).
  2. `scalar_metric` (4 channels `[field, mask, dx_km, dy_km]` via `src/terraroute/study/baselines/cnn.py::build_scalar_metric_image`): appends `log1p(dx_km)` and `log1p(dy_km)` channels read from 2-D pair arrays when available or broadcast from `src_dx_km`/`src_dy_km`.
  3. `vector_mask` (3 channels `[u, v, mask]` via `src/terraroute/study/baselines/cnn.py::read_vector_coarse` and `src/terraroute/study/baselines/cnn.py::build_vector_mask_image`): normalizes `(u_coarse, v_coarse)` by joint isotropic vector dispersion $\sqrt{\mathbb{E}[(u - \bar{u})^2 + (v - \bar{v})^2]}$ over jointly finite cells, preserving wind direction and component aspect ratios.

### 4.2 Whole-Family Cluster Bootstrap CIs (`src/terraroute/study/baselines/cnn.py::family_cluster_bootstrap_ci`)

`family_cluster_bootstrap_ci` computes percentile confidence intervals (`src/terraroute/study/baselines/cnn.py::FamilyBootstrapCI`, `unit="family"`) for mean regret or paired excess skill $\mathrm{regret}(\text{comparator}) - \mathrm{regret}(\text{chosen})$ (both unconstrained and constraint-aware) strictly by resampling whole `family` clusters with replacement, matching the whole-family confirmatory inference unit in `src/terraroute/study/confirmatory_statistics.py`.

---

## 5. Geostatistical Expected-Error Telemetry & Scalar Scope (`src/terraroute/study/baselines/expected_error.py`)

Isotropic scalar variogram fitting and $W \Sigma W^{\mathsf{T}}$ variance propagation in `src/terraroute/study/baselines/expected_error.py` are strictly scoped to 2-D scalar grids:

- **Vector field refusal (`src/terraroute/study/baselines/expected_error.py::UnsupportedVectorFieldError`)**: `route`, `route_with_telemetry`, `read_pair`, and `expected_errors` fail closed whenever `frame.inputs["semantics"] == "vector"`, the pair file carries root attribute `semantics="vector"`, the pair stores `u_coarse`/`v_coarse` without scalar `coarse`, or `coarse.ndim != 2`.
- **Explicit fit-failure telemetry (`src/terraroute/study/baselines/expected_error.py::FitFailureTelemetry`, `src/terraroute/study/baselines/expected_error.py::route_with_telemetry`)**: counts succeeded vs. failed scalar covariance fits (`covariance_fit_failed`, `operator_weights_refused`, `non_finite_expected_error`), computes `fit_failure_rate = n_failed / n_configs`, logs structured summaries via `logging`, caches the latest record in `src/terraroute/study/baselines/expected_error.py::last_route_telemetry`, and prints the failure rate in CLI output.

---

## 6. Wave-1 `NRMSE` + Physical Tolerance Grids & Exploratory Diagnostic Boundary

- **Pre-execution scale-normalized tolerances (`src/terraroute/study/calibration/tolerance_levels.py`)**: `src/terraroute/study/calibration/tolerance_levels.py::wave1_nrmse_tolerance`, `src/terraroute/study/calibration/tolerance_levels.py::wave1_physical_tolerances`, and `src/terraroute/study/calibration/tolerance_levels.py::build_wave1_tolerance_record` anchor dimensionless `nrmse` percentiles strictly on `train` rows (`scale_normalized=True`, rejecting `"reference"`/`"truth"` normalization bases via `src/terraroute/study/preregistration.py::Wave1ToleranceLevels`) and pair them with matched-length `conservation_defect_rel` and optional vector physical tolerance grids.
- **Confirmatory vs. exploratory separation**: all confirmatory hypothesis tests (`H1`–`H6a`) rely strictly on whole-family cluster bootstrap and Holm-Bonferroni familywise control (`src/terraroute/study/confirmatory_statistics.py`). Optional `model_metrics` outputs from `src/terraroute/study/model_metrics_adapter.py` remain strictly labeled `exploratory_only=True` (`src/terraroute/study/model_metrics_adapter.py::EXPLORATORY_NOTE`) and are never used for confirmatory claims.

---

## 7. Verification Witnesses

| Invariant | Witness in `tests/` |
| --- | --- |
| Constraint-aware H1 regret blocks non-conservative `flux_extensive` smoothing | `tests/test_study_baselines_physics_rule.py::test_constrained_h1_regret_does_not_reward_non_conservative_smoothing_on_flux_extensive` |
| Unrotated `grid_relative` vector, categorical averaging, and bound overshoot refusal | `tests/test_study_baselines_physics_rule.py::test_constrained_h1_regret_refuses_unrotated_vectors_categorical_and_bounds` |
| Native quantile GBDT `(q10, q50, q90)` with monotonic rearrangement | `tests/test_study_baselines_gradient_boosting.py::test_quantile_boosted_model_predicts_monotonic_q10_q50_q90_on_noisy_data`, `tests/test_study_baselines_gradient_boosting.py::test_enforce_monotonic_quantiles_eliminates_crossings_and_clips_negative` |
| Quantile GBDT conservation & vector rotation priors + Schema `0.8` constrained gate | `tests/test_study_baselines_gradient_boosting.py::test_quantile_boosted_model_respects_conservation_and_vector_rotation_priors`, `tests/test_study_baselines_gradient_boosting.py::test_quantile_boosted_model_supports_schema_08_inputs_and_constrained_gate` |
| CUDA/CPU device resolution, cosine LR schedule, and 150-epoch Wave-1 CNN preset | `tests/test_study_baselines_cnn.py::test_resolve_device_selects_cuda_when_available_and_falls_back_to_cpu_in_ci`, `tests/test_study_baselines_cnn.py::test_wave1_cosine_lr_schedule_and_default_epoch_budget` |
| Multi-channel `[field, mask, dx_km, dy_km]` and `[u, v, mask]` CNN roundtrip + family bootstrap CIs | `tests/test_study_baselines_cnn.py::test_multichannel_scalar_metric_inputs_fit_predict_and_roundtrip`, `tests/test_study_baselines_cnn.py::test_multichannel_vector_mask_inputs_fit_predict_and_roundtrip`, `tests/test_study_baselines_cnn.py::test_family_cluster_bootstrap_ci_computes_deterministic_whole_family_bounds` |
| Geostatistical expected-error fit-failure logging/telemetry & vector refusal | `tests/test_study_baselines_expected_error.py::test_route_with_telemetry_logs_and_counts_covariance_fit_failures`, `tests/test_study_baselines_expected_error.py::test_expected_error_cleanly_refuses_vector_fields_in_frame_and_pair_files` |
| Schema `0.8` additive model compatibility & Wave-1 `NRMSE`/conservation tolerances | `tests/test_study_baselines_additive.py::test_additive_model_supports_schema_08_inputs_and_constrained_routing`, `tests/test_study_calibration_tolerance_levels.py::test_wave1_nrmse_and_conservation_tolerance_grids` |
| Exploratory-only labeling of `model_metrics` validation diagnostics | `tests/test_study_model_metrics.py::test_dev_split_guard_rejects_test_and_calibration` |
