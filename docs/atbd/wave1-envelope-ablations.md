# Wave-1 Three-Part H4 Applicability Envelope, Ablation Ladder, and Confirmatory Evaluator

## 1. Motivation and Architectural Scope

Study 1's single-stage standardized Euclidean k-NN heuristic (`src/terraroute/applicability.py`) left H4 unbuilt in the confirmatory run, and empirical coverage dropped under out-of-range covariate shifts. Wave 1 (AMS *Artificial Intelligence for the Earth Systems*, AIES) replaces that heuristic with a strictly pre-execution, three-part H4 applicability envelope paired with a locked five-rung ablation ladder and Holm-Bonferroni confirmatory evaluator across `H1`, `H2`, `H3`, `H4`, and `H6a`.

Two methodological traps are explicitly excluded:

1. **No Energy OOD:** Energy-based OOD scores require multi-class classifier logits that do not exist in TerraRoute's continuous error/quantile regression pipeline; Energy OOD is omitted completely.
2. **Zero Post-Execution Leakage:** Residual drift, reference fields, and label-shift indicators require executing the candidate transform against reference truth and cannot enter a pre-execution applicability gate. `src/terraroute/study/envelope/mahalanobis_ood.py::assert_strictly_pre_execution` inspects *every* input column or mapping key against `src/terraroute/study/envelope/mahalanobis_ood.py::FORBIDDEN_POST_EXECUTION_COLUMNS` and forbidden post-execution tokens, raising `src/terraroute/study/envelope/mahalanobis_ood.py::PreExecutionLeakageError` immediately if any reference, truth, or residual column is supplied to `fit()`, `calibrate()`, `distances()`, or `score()`.

Historical Study 1 records under `data/holdout/` and `data/confirmatory/` remain permanently closed and are protected against overwrite by `src/terraroute/study/confirmatory_wave1.py::guard_study1_immutability`.

---

## 2. Three-Part Pre-Execution H4 Applicability Envelope

The unified gate is implemented in `src/terraroute/study/envelope/ensemble_spread.py::ThreePartApplicabilityEnvelope`. A candidate task is admitted (`in_envelope`, `recommended_action = "execute"`) if and only if all three parts pass; any failure yields `out_of_envelope` (`recommended_action = "validate_first"`) with machine-readable reason codes.

### 2.1 Part 1 — Deterministic Physical, CRS, Datum, and Vector-Frame Vetoes

Implemented in `src/terraroute/study/envelope/mahalanobis_ood.py::DeterministicVetoPolicy` and `src/terraroute/study/envelope/mahalanobis_ood.py::evaluate_deterministic_vetoes`:

- **CRS validity and unseen CRS (`invalid_src_crs`, `invalid_dst_crs`, `unseen_src_crs`, `unseen_dst_crs`):** Candidate `src_crs` and `dst_crs` values are validated via `pyproj.CRS` and canonicalized; any unparseable CRS or CRS absent from the training/calibration set is deterministically vetoed regardless of numeric feature distance.
- **Unrotated grid-relative vectors (`unrotated_grid_relative_vector`):** Any candidate declaring GRIB2 `uvRelativeToGrid = 1` (`uv_relative_to_grid` / `uvRelativeToGrid`) or `vector_frame = "grid_relative"` without prior Earth-relative rotation (`vector_rotated = True`), or presenting contradictory metadata (`uvRelativeToGrid = 1` paired with `vector_frame = "earth_relative"` and `vector_rotated = False`), is deterministically vetoed before averaging can corrupt direction, divergence, or vorticity.
- **Spherical-Earth vs. WGS-84 datum conflation (`crs_datum_mismatch`):** PROJ.4 definitions are audited with `src/terraroute/study/operators/projected.py::check_proj4_datum_policy` (flagging spherical radii paired with `+towgs84` or lacking `+nadgrids=@null` without `explicit_transform`), and `src_datum` / `dst_datum` metadata conflating NCEP/HRAP spheres with ellipsoidal datums without safe authorization is deterministically vetoed.
- **Forbidden quantity / operator pairings (`forbidden_quantity_operator`):** Semantics are normalized through `src/terraroute/data/contract.py::normalize_quantity_class`. Averaging or spline interpolation on `categorical` quantities, non-conservative interpolation on `cell_total` quantities, non-monotone overshooting operators (`bicubic`, `patch`, `spectral`) on `bounded_fraction`, and label `mode` on `vector` fields are deterministically vetoed.
- **Unseen categorical levels (`unseen_category:<col>`):** Non-CRS configured categorical columns veto unseen levels deterministically.

### 2.2 Part 2 — Feature-Screened Yeo-Johnson / Log Ledoit-Wolf Mahalanobis Distance

Implemented in `src/terraroute/study/envelope/mahalanobis_ood.py::MahalanobisOODModel`:

1. **Constant feature screening (`src/terraroute/study/envelope/mahalanobis_ood.py::FeatureScreeningSummary`):** Any numeric feature with calibration range or standard deviation within $\tau_{\text{const}} \max(1, |\text{median}|)$ (default $\tau_{\text{const}} = 10^{-9}$, such as `mask_fraction = 0` on inland CONUS estates) is removed from covariance estimation so it cannot create a zero eigenvalue. At `score()` time, candidates deviating from the calibration constant beyond tolerance are flagged `off_constant_feature:<col>`.
2. **Near-collinear deduplication:** Over the remaining non-constant features, pairs with $|\rho| \ge 0.995$ (e.g., $\rho = 0.9997$ between redundant grid-spacing descriptors) are deterministically deduplicated in column order, recording each dropped feature and its retained partner.
3. **Marginal normalization:** Retained features undergo Yeo-Johnson power transformation (`transform = "yeo-johnson"`, standardized) or signed $\operatorname{sign}(x)\log(1 + |x|)$ standardization (`transform = "log1p"`) fitted strictly on the training split.
4. **Ledoit-Wolf shrinkage covariance:** Fits $\hat{\Sigma}_{\text{LW}} = (1 - \hat{\delta}) S + \hat{\delta}\mu_{\text{tr}} I$ via `sklearn.covariance.LedoitWolf`, guaranteeing a well-conditioned, strictly positive-definite precision matrix $\hat{\Sigma}_{\text{LW}}^{-1}$ without singular-matrix failures. For a transformed candidate vector $z$, the Mahalanobis distance is:

\[
d_M(z) = \sqrt{(z - \hat{\mu})^\top \hat{\Sigma}_{\text{LW}}^{-1} (z - \hat{\mu})}.
\]

5. **Split-family calibration (`src/terraroute/study/envelope/mahalanobis_ood.py::MahalanobisOODModel.calibrate`):** On a disjoint calibration split with family identifiers, the distance threshold $\tau_M$ is computed via `src/terraroute/study/calibration/hierarchical.py::family_quantile` so every calibration family carries equal weight $1 / (K + 1)$.

### 2.3 Part 3 — Split-Family Calibrated Epistemic Ensemble-Spread / Unresolved-Variance Gate

Implemented in `src/terraroute/study/envelope/ensemble_spread.py::EnsembleSpreadGate`:

- Computes unbiased sample standard deviation across $M \ge 2$ pre-execution ensemble member predictions via `src/terraroute/study/envelope/ensemble_spread.py::compute_epistemic_spread` (optionally normalized by pre-execution `scale_src`), and optionally tracks a pre-execution physics-based `unresolved_variance_ratio`.
- `src/terraroute/study/envelope/ensemble_spread.py::EnsembleSpreadGate.calibrate` enforces at least $K \ge 30$ disjoint calibration families (`src/terraroute/study/envelope/ensemble_spread.py::MIN_CALIBRATION_FAMILIES`) and calibrates $\tau_{\text{spread}}$ (and optional $\tau_{\text{unres}}$) via `src/terraroute/study/calibration/hierarchical.py::family_quantile`.
- Inside `src/terraroute/study/envelope/ensemble_spread.py::ThreePartApplicabilityEnvelope.fit_and_calibrate`, the overall false-alarm budget $\alpha$ (default $0.10$) splits evenly across Part 2 and Part 3 ($1 - \alpha/2 = 0.95$ each), which is finite-sample certifiable at $K \ge 30$ since $K / (K + 1) \ge 30 / 31 \approx 0.9677 > 0.95$.

---

## 3. Wave-1 Confirmatory Evaluator, Ablation Ladder, and Stratification

Implemented in `src/terraroute/study/confirmatory_wave1.py`:

### 3.1 Paired Whole-Family Cluster Bootstrap & Holm-Bonferroni Control

- `src/terraroute/study/confirmatory_wave1.py::evaluate_wave1_confirmatory` consumes one `src/terraroute/study/confirmatory_wave1.py::Wave1EstateInput` per estate and a frozen `src/terraroute/study/confirmatory_wave1.py::Wave1EvaluationConfig` (constructible directly from a Stage E4b `src/terraroute/study/preregistration.py::Wave1Preregistration`).
- A single `numpy.random.default_rng(bootstrap_seed)` generates one $(B \times K)$ whole-family resample matrix per estate so all paired comparisons share identical family draws.
- `src/terraroute/study/confirmatory_wave1.py::paired_family_cluster_bootstrap` computes resampled weighted means $(C \cdot \text{sum}_f) / (C \cdot n_f)$ and one-sided conservative p-values $(1 + \#\{T^* \text{ unfavourable}\}) / (B + 1)$.
- Five hypotheses enter the step-down `src/terraroute/study/confirmatory_wave1.py::holm_bonferroni` family at familywise $\alpha = 0.05$:
  - **H1:** Paired primary-error gain `error(comparator) - error(calibrated_terraroute) > h1_min_effect` across baseline comparators on complete configs.
  - **H2:** Empirical coverage of calibrated upper bounds `> coverage_target - coverage_margin` ($0.85$).
  - **H3:** Selective risk violation rate `< risk_alpha + risk_margin` ($0.15$) on every non-vacuous tolerance level with non-negative margin $\lambda \ge 0$ and execution share $\ge \text{min\_execution\_share}$.
  - **H4:** Intersection-union test requiring (i) in-envelope coverage $> 0.85$ and (ii) out-of-envelope miscoverage strictly exceeding in-envelope miscoverage ($\text{miscov}_{\text{OOD}} - \text{miscov}_{\text{in}} > \text{h4\_min\_selectivity}$), subject to non-empty strata and minimum `in_envelope_share`.
  - **H6a:** Cross-projection / projected-CRS transfer requiring (i) positive paired routing gain over the static baseline and (ii) calibrated coverage $> 0.85$ on cross-projection configs.

### 3.2 Locked Head-to-Head Ablation Ladder

`src/terraroute/study/confirmatory_wave1.py::evaluate_ablation_ladder` evaluates all five locked rungs in `src/terraroute/study/confirmatory_wave1.py::ABLATION_LADDER`:

1. `fixed`
2. `physics_rule`
3. `geostatistical`
4. `uncalibrated_ml`
5. `calibrated_terraroute`

Each rung reports mean/median primary error, mean/median regret, zero-regret rate, mean absolute conservation defect, and (when supplied) empirical coverage, selective risk rate, and execution share, alongside paired whole-family cluster bootstrap deltas and Holm-adjusted p-values comparing every baseline rung against `calibrated_terraroute`.

### 3.3 Pre-Execution Active Wet/Frontal vs. All-Dry/Flat Stratification

`src/terraroute/study/confirmatory_wave1.py::classify_activity_stratum` separates all-dry / flat windows (`std(coarse) < eps`, default `src/terraroute/study/confirmatory_wave1.py::DEFAULT_FLAT_STD_EPS` $= 10^{-6}$) as `dry_flat` from active wet / frontal windows (`std(coarse) >= eps`) as `active_wet_frontal`. Both strata are reported separately per estate (counts, coverage, selective risk, envelope share, and full ablation ladder) so zero-variance fields never obscure active-regime performance.

### 3.4 Study 1 Immutability Protection

`src/terraroute/study/confirmatory_wave1.py::write_wave1_confirmatory_record` invokes `src/terraroute/study/confirmatory_wave1.py::guard_study1_immutability` to refuse any write targeting `data/holdout/` or `data/confirmatory/`, writes canonical sorted-key JSON exclusively once, and emits a `sha256sum -c`-compatible `.sha256` sidecar.

---

## 4. Automated Verification Witnesses

| Invariant | Witness in `tests/` |
| --- | --- |
| Constant `mask_fraction` screening + near-collinear `rho = 0.9997` stability via Ledoit-Wolf shrinkage (`yeo-johnson` and `log1p`) | `tests/test_study_envelope_ood.py::test_constant_mask_fraction_and_near_collinear_rho_09997_are_stable`, `tests/test_study_envelope_ood.py::test_off_constant_mask_fraction_flags_out_of_envelope_while_constant_passes` |
| Zero reference / residual / label-shift leakage in `fit()`, `calibrate()`, and `score()` | `tests/test_study_envelope_ood.py::test_score_fit_and_calibrate_refuse_all_reference_or_residual_inputs` |
| Deterministic unseen CRS, unrotated `uvRelativeToGrid = 1`, datum conflation, and forbidden quantity/operator vetoes | `tests/test_study_envelope_ood.py::test_deterministic_vetoes_crs_unrotated_vector_datum_and_quantity_operator` |
| Split-family (`K >= 30`) calibrated ensemble-spread / unresolved-variance gating and unified 3-part verdict | `tests/test_study_envelope_ood.py::test_ensemble_spread_gate_enforces_k_ge_30_and_flags_high_epistemic_or_unresolved`, `tests/test_study_envelope_ood.py::test_three_part_envelope_unifies_all_three_gates_end_to_end` |
| Exact Holm-Bonferroni step-down & paired family-cluster bootstrap equivalence | `tests/test_study_confirmatory_wave1.py::test_holm_bonferroni_exact_step_down_and_monotonicity`, `tests/test_study_confirmatory_wave1.py::test_paired_family_cluster_bootstrap_matches_bruteforce_loop` |
| Full H1/H2/H3/H4/H6a evaluation, locked 5-rung ablation ladder, active vs. dry/flat stratification, and Study 1 immutability | `tests/test_study_confirmatory_wave1.py::test_evaluate_wave1_confirmatory_supports_h1_h2_h3_h4_h6a_with_holm_and_ablations`, `tests/test_study_confirmatory_wave1.py::test_unfavourable_and_inconclusive_verdicts_follow_wave1_precedence`, `tests/test_study_confirmatory_wave1.py::test_study1_immutability_guard_and_canonical_record_writer`, `tests/test_study_confirmatory_wave1.py::test_wave1_config_from_preregistration_and_envelope_integration` |
