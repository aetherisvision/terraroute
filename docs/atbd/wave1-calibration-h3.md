# Wave-1 Calibration and H3 Risk Control: Per-Outcome Floors, Stratified Split Family CQR, and LTT/RCPS Selective-Risk Bounds

## 1. Motivation and Study 1 Defects Addressed

Study 1 (December 3, 2026) surfaced four H3 calibration limitations on real and analytic Earth-system estates:

1. **Unscaled scalar floors and impossible Tier-A absolute tolerances:** Study 1 declared only `rmse` (`1e-8`) and `conservation_defect_rel` (`1e-12`) in `src/terraroute/study/calibration/upper_quantile.py::EPSILON`, while Tier-A absolute RMSE tolerances (`0.02`, `0.05`, `0.10`) sat below achievable CQR upper bounds, driving near-complete abstention.
2. **Unsigned-vs-signed calibration mismatch:** Study 1 calibrated `locally_weighted` and `constant_radius` on unsigned absolute residuals $|E - \hat{y}|$ while evaluating signed upper excess $E - \hat{y}$, inflating upper bounds whenever a point predictor over-predicted skewed precipitation errors.
3. **Marginal CRC vs. conditional selective risk:** Marginal Conformal Risk Control (`src/terraroute/study/calibration/risk_control.py::select_margin`, Angelopoulos et al., 2024) controls only the joint execute-and-violate probability $\mathbb{P}(\text{execute} \land \text{violate}) \le \alpha$. When the execution share is small, conditional selective risk $\mathbb{P}(\text{violate} \mid \text{execute})$ can substantially exceed $\alpha$.
4. **Brittle `0.90` validation cliff in score selection:** Study 1's hard eligibility cutoff at validation coverage $1 - \alpha$ could reject a well-calibrated score over sampling noise of $< 0.5\%$ in favor of a far wider score.

Wave 1 (AMS *Artificial Intelligence for the Earth Systems*, AIES) resolves all four defects while preserving 100% backward compatibility for Study 1's frozen records, constants, and confirmatory pipelines.

---

## 2. Per-Outcome and Physical-Unit Log-Transform Floors

`src/terraroute/study/calibration/upper_quantile.py::UpperQuantile` fits the $(1 - \alpha)$ upper quantile of the log-transformed error $y = \log(E + \epsilon)$ on `train` split rows only (`src/terraroute/study/calibration/upper_quantile.py::log_error`).

To keep Study 1 frozen invariants byte-compatible, `src/terraroute/study/calibration/upper_quantile.py::EPSILON` remains `{"rmse": 1e-8, "conservation_defect_rel": 1e-12}`. Wave 1 adds:

- **Per-outcome registry (`src/terraroute/study/calibration/upper_quantile.py::OUTCOME_EPSILON`):** Declares numerical floors for dimensionless `nrmse` (`1e-8`), `vector_rmse` / `vector_nrmse` / `speed_bias` (`1e-8`), differential-operator vector errors `vorticity_rmse` / `vector_curl_rmse` / `divergence_rmse` / `vector_divergence_rmse` (`1e-12`, matching $\mathcal{O}(10^{-7}\text{--}10^{-3})\ \text{s}^{-1}$ scales), and conservation/bound diagnostics `conservation_defect_rel` / `mass_defect_rel` / `bound_violation` (`1e-12`).
- **Physical-unit floors (`src/terraroute/study/calibration/upper_quantile.py::UNIT_EPSILON`):** Declares scale-appropriate floors for `mm/h` (`1e-8`), `m/s` (`1e-8`), `W/m^2` (`1e-6`), `K` (`1e-6`), `s^-1` (`1e-12`), and `dimensionless` (`1e-8`) so raw-unit and normalized errors transform cleanly without log distortion around exact zeros.
- **Deterministic precedence (`src/terraroute/study/calibration/upper_quantile.py::resolve_epsilon`):** Resolves explicit `epsilon` $\succ$ preregistered mapping `epsilons[outcome]` $\succ$ physical `unit` $\succ$ `OUTCOME_EPSILON[outcome]`, failing closed with `ValueError` for undeclared outcomes or non-positive/non-finite values.

---

## 3. Strictly One-Sided Upper Conformity Scores and Stratified Split Family CQR

### 3.1 Strictly One-Sided Conformity Scores

Every Wave-1 score uses a **strictly signed one-sided upper conformity score** so over-predictions ($E < \hat{y}$ or $\log(E + \epsilon) < \hat{q}$) yield negative conformity scores rather than inflating the upper bound:

- **Log-quantile CQR (`src/terraroute/study/calibration/cqr.py::conformity_scores`):**
  $$S_r^{\text{CQR}} = \log(E_r + \epsilon) - \hat{q}_{1-\alpha}(x_r)$$
  with calibrated upper bound $U_r = \exp(\hat{q}_{1-\alpha}(x_r) + \hat{c}) - \epsilon$ (`src/terraroute/study/calibration/cqr.py::CqrUpperBound`).
- **Signed residual and locally weighted upper scores (`src/terraroute/study/calibration/cqr.py::one_sided_residual_scores`, `src/terraroute/study/calibration/cqr.py::OneSidedResidualBound`):**
  $$S_r^{\text{CR}} = E_r - \hat{y}(x_r), \qquad S_r^{\text{LW}} = \frac{E_r - \hat{y}(x_r)}{\hat{s}(x_r)}$$
  where $\hat{s}(x_r) \ge \epsilon$ is the positive spread predictor fitted strictly on training rows. Negative corrections are retained whenever the base predictor over-covers, eliminating Study 1's unsigned-vs-signed mismatch in `src/terraroute/study/calibration/compare.py::score_fold` and `src/terraroute/study/calibration/run.py::calibrate_wave1_estate`.

### 3.2 Stratified Hierarchical Split Conformal Theorem ($K_g \ge 30$)

Let $\mathcal{D}_{\text{train}}$ and $\mathcal{D}_{\text{cal}}$ be strictly disjoint sets of families (`src/terraroute/study/calibration/cqr.py::SplitFamilyCqr.fit_and_calibrate` refuses any family overlap and refuses pooling calibration or test rows into base model training). Within a coarse physical stratum $g$ containing $K_g$ calibration families $F_1, \dots, F_{K_g}$, let family $k$ contain $N_k \ge 1$ candidate-plan units (configs), and assign each unit $j \in F_k$ its worst-case row score $S_{k,j} = \max_{r \in U_{k,j}} S_r$.

Assigning exact hierarchical conformal probability masses (Lee et al., 2026, Eq. 6; implemented in `src/terraroute/study/calibration/hierarchical.py::family_quantile`):

$$w_{k,j} = \frac{1}{(K_g + 1)\, N_k}, \qquad w_{\infty} = \frac{1}{K_g + 1}$$

gives every family equal total weight $1 / (K_g + 1)$ regardless of cluster size $N_k$. Let $\hat{c}_g$ be the $(1 - \alpha)$ quantile of $\sum_{k=1}^{K_g} \sum_{j=1}^{N_k} w_{k,j}\,\delta_{S_{k,j}} + w_{\infty}\,\delta_{+\infty}$.

**Theorem 1 (Finite-Sample Stratified Family Split CQR Coverage).** *Suppose base quantile model $\hat{q}_{1-\alpha}$ is fitted exclusively on $\mathcal{D}_{\text{train}}$ independent of $\mathcal{D}_{\text{cal}}$. Within coarse physical stratum $g$, if calibration families $F_1, \dots, F_{K_g}$ and a new family $F^*$ are exchangeable and units within each family are exchangeable, then for a unit $U^*$ drawn uniformly from $F^*$:*

$$\mathbb{P}\!\left(\forall r \in U^*,\; \log(E_r + \epsilon) \le \hat{q}_{1-\alpha}(x_r) + \hat{c}_g \;\middle|\; G = g\right) \ge 1 - \alpha$$

*with $\hat{c}_g < +\infty$ whenever $\frac{K_g}{K_g + 1} \ge 1 - \alpha$.*

### 3.3 Coarse Physical Strata Minimum ($K_g \ge 30$) and Ancillary Coarsening

To prevent high-variance Mondrian slivers, `src/terraroute/study/calibration/hierarchical.py::stratified_family_quantile` enforces `src/terraroute/study/calibration/hierarchical.py::MIN_STRATUM_FAMILIES` ($K_g \ge 30$, giving finite-sample certifiable coverage $\ge 30/31 \approx 0.9677$ and low Beta quantile variance):

- Under `on_undersized="fail_closed"` (default), any stratum with $K_g < 30$ receives $\hat{c}_g = +\infty$ (validate first).
- Under `on_undersized="coarsen"`, undersized strata coarsen strictly by **ancillary family counts $K_g$** (never by observed conformity scores or errors) to an optional parent physical stratum (`coarsen_to`) when $K_{\text{parent}} \ge 30$, else to `src/terraroute/study/calibration/hierarchical.py::GLOBAL_STRATUM` when $K_{\text{global}} \ge 30$, else fail closed to $+\infty$.
- Any unseen stratum at inference time fails closed to $+\infty$ (`src/terraroute/study/calibration/hierarchical.py::StratifiedFamilyQuantile.quantile_for`).

---

## 4. LTT/RCPS Family-Level Selective-Risk Control

### 4.1 Exact Family-Cluster Clopper-Pearson Upper Bound

At candidate margin $\lambda \ge 0$, plan row $r$ is supported when its headroom satisfies $h_r = \min_{m \in \mathcal{M}_r} \bigl(\log(\tau_m + \epsilon_m) - \hat{q}_{1-\alpha,m}(x_r)\bigr) > \lambda$ (`src/terraroute/study/calibration/risk_control.py::headroom`). Each event $e$ executes its cheapest supported plan (if any), yielding indicators $E_e(\lambda) \in \{0, 1\}$ and $V_e(\lambda) = E_e(\lambda)\,\mathbb{I}(\text{breaks tolerance}) \in \{0, 1\}$.

Aggregating to independent/exchangeable family clusters $f \in \{1, \dots, K\}$ (`src/terraroute/study/calibration/risk_control.py::family_selective_counts`):

$$A_f(\lambda) = \mathbb{I}\!\left(\sum_{e \in f} E_e(\lambda) > 0\right), \qquad B_f(\lambda) = \mathbb{I}\!\left(\sum_{e \in f} V_e(\lambda) > 0\right)$$

Let $K_{\text{exec}}(\lambda) = \sum_{f=1}^K A_f(\lambda)$ and $V_{\text{exec}}(\lambda) = \sum_{f=1}^K B_f(\lambda)$. Conditional on $K_{\text{exec}}(\lambda) = m > 0$, exchangeability of families implies $V_{\text{exec}}(\lambda) \mid \{K_{\text{exec}}(\lambda) = m\} \sim \operatorname{Binomial}\bigl(m, p_{\text{fam}}(\lambda)\bigr)$ where $p_{\text{fam}}(\lambda) = \mathbb{P}(B_F(\lambda) = 1 \mid A_F(\lambda) = 1)$. Moreover, $B_f(\lambda)$ upper-bounds the within-family event violation rate on every executing family, so $p_{\text{fam}}(\lambda) \ge \mathbb{E}[\bar{v}_F(\lambda) \mid A_F(\lambda) = 1]$.

The exact one-sided $(1 - \delta_{\text{test}})$ Clopper-Pearson upper confidence bound (`src/terraroute/study/calibration/risk_control.py::clopper_pearson_upper`) is:

$$U_{\text{CP}}(v, n; \delta_{\text{test}}) = \begin{cases} 1.0 & \text{if } n = 0 \text{ or } v = n, \\ F^{-1}_{\operatorname{Beta}(v + 1,\; n - v)}(1 - \delta_{\text{test}}) & \text{if } 0 \le v < n. \end{cases}$$

For $v = 0$ and $\delta = 0.05$, $U_{\text{CP}}(0, 30; 0.05) = 1 - 0.05^{1/30} \approx 0.0950 \le 0.10$, whereas $n \le 28$ cannot certify $\alpha = 0.10$ even with zero violations.

### 4.2 Multiple Testing Across Non-Negative Margin Grids ($\lambda \ge 0$)

`src/terraroute/study/calibration/risk_control.py::select_selective_margin` enforces strictly increasing **non-negative** grids $\Lambda = \{0 \le \lambda_1 < \dots < \lambda_M\}$ and family-cluster support $K_{\text{exec}}(\lambda_j) \ge K_{\min}$ (`src/terraroute/study/calibration/risk_control.py::MIN_EXECUTED_FAMILIES` $= 30$):

**Theorem 2 (LTT/RCPS Finite-Sample Selective-Risk Control).** *For exchangeable calibration families and target selective risk $\alpha \in (0, 1)$ at confidence $1 - \delta \in (0, 1)$, let $\hat{\lambda} \in \Lambda \cup \{+\infty\}$ be selected by either:*

1. **Bonferroni LTT (`multiple_testing="bonferroni"`, default):** *$\hat{\lambda}$ is the smallest $\lambda_j \in \Lambda$ satisfying $K_{\text{exec}}(\lambda_j) \ge K_{\min}$ and $U_{\text{CP}}\bigl(V_{\text{exec}}(\lambda_j), K_{\text{exec}}(\lambda_j); \delta / M\bigr) \le \alpha$ (or $+\infty$ if none qualifies);*
2. **Fixed-sequence LTT (`multiple_testing="fixed_sequence"`):** *stepping from $j = M$ downward at unadjusted $\delta$, stopping at the first failure of $K_{\text{exec}}(\lambda_j) \ge K_{\min}$ or $U_{\text{CP}}(\cdot; \delta) \le \alpha$.*

*Then, without requiring monotonicity of $p_{\text{fam}}(\lambda)$ in $\lambda$:*

$$\mathbb{P}\!\left(\hat{\lambda} < +\infty \;\land\; p_{\text{fam}}(\hat{\lambda}) > \alpha\right) \le \delta.$$

### 4.3 Separation from Marginal CRC and Cluster-Bootstrap Audits

Marginal CRC (`src/terraroute/study/calibration/risk_control.py::select_margin`) bounds $\mathbb{P}(\text{execute} \land \text{violate}) \le \alpha$ only and **never** bounds $\mathbb{P}(\text{violate} \mid \text{execute})$. Whenever marginal CRC is reported alongside LTT/RCPS in `src/terraroute/study/calibration/run.py::calibrate_wave1_estate`, it is explicitly flagged `controls_selective_risk = False` and paired with `src/terraroute/study/calibration/risk_control.py::audit_selective_risk`, which computes both the exact family-cluster Clopper-Pearson upper bound and a deterministic family-cluster bootstrap upper bound on conditional selective risk.

---

## 5. Proper Upper-Quantile Score Selection and Wave-1 Calibration Pipeline

To replace Study 1's brittle `0.90` validation coverage cliff, `src/terraroute/study/calibration/compare.py` introduces strictly proper upper-quantile scoring rules:

- **Pinball (check) loss** (`src/terraroute/study/calibration/compare.py::pinball_loss`):
  $$\rho_{1-\alpha}(E, U) = \max\!\bigl((1 - \alpha)(E - U),\; \alpha(U - E)\bigr), \qquad \rho_{1-\alpha}(E, +\infty) = +\infty.$$
- **One-sided upper Winkler score** (`src/terraroute/study/calibration/compare.py::winkler_score`):
  $$W_{\alpha}(E, U) = U + \frac{1}{\alpha}\max(E - U, 0) = \frac{1}{\alpha}\,\rho_{1-\alpha}(E, U) + E, \qquad W_{\alpha}(E, +\infty) = +\infty.$$

Because $\alpha > 0$ and $\bar{E}$ are fixed across candidate conformity scores on the same validation set, mean pinball loss and mean one-sided Winkler score induce identical rankings, penalize under-coverage smoothly by $1 / \alpha$, and have the true $(1 - \alpha)$ upper quantile as unique Bayes-optimal minimizer. `src/terraroute/study/calibration/compare.py::compare_scores` computes `pinball_loss`, `winkler_score`, `execution_rate`, `marginal_risk`, and `selective_risk` (plus `family_selective_risk` and `clopper_pearson_upper` when `family` is present), and `src/terraroute/study/calibration/compare.py::choose` minimizes `winkler_score` / `pinball_loss` by default while preserving legacy cliff selection only for Study 1 summary tables lacking proper-score columns or explicit `method="cliff"`.

`src/terraroute/study/calibration/run.py::calibrate_wave1_estate` orchestrates Wave-1 estate calibration on frozen `src/terraroute/study/preregistration.py::Wave1Preregistration` documents over pre-execution scale-normalized `nrmse` plus physical/conservation tolerance grids, normalizing Schema 0.8 and legacy quantity classes via `src/terraroute/data/contract.py::normalize_quantity_class`.

---

## 6. Caveats and Non-Goals

1. **No K-fold CV+ cross-fitting for confirmatory guarantees:** CV+ yields only $1 - 2\alpha$ coverage and breaks split exchangeability required by Theorems 1 and 2. Base quantile/point models are always fitted strictly on `train` families disjoint from calibration families.
2. **Exchangeability scope:** Theorems 1 and 2 guarantee coverage and selective risk for new families drawn exchangeably with the calibration families. Severe domain shift (unseen synoptic regimes, unrotated CRS/datum mismatches) is gated separately by the H4 applicability envelope.
3. **Ancillary coarsening only:** Coarsening undersized strata ($K_g < 30$) is valid only when driven by label-free family counts $K_g$; inspecting conformity scores or errors to merge strata would break finite-sample validity.
4. **Simultaneous tolerance levels:** Theorem 2 holds per tolerance level $\tau$; joint control across all levels simultaneously requires an outer familywise adjustment across levels (handled in the confirmatory Holm-Bonferroni family).

---

## 7. Automated Verification Witnesses

| Invariant | Witness in `tests/` |
| --- | --- |
| Per-outcome & physical-unit `epsilon` floors (`mm/h`, `m/s`, `W/m^2`, `K`, `s^-1`, `nrmse`, vector) while preserving Study 1 `EPSILON` | `tests/test_study_calibration_upper_quantile.py::test_epsilon_is_the_measured_floor_of_each_outcome`, `tests/test_study_calibration_upper_quantile.py::test_wave1_outcome_epsilons_resolve_per_outcome_floors`, `tests/test_study_calibration_upper_quantile.py::test_fit_supports_wave1_nrmse_vector_and_multi_unit_scales` |
| Strictly one-sided signed residual conformity scores avoid unsigned `abs` inflation | `tests/test_study_calibration_cqr.py::test_one_sided_residual_scores_preserve_negative_overprediction_without_abs`, `tests/test_study_calibration_cqr.py::test_one_sided_residual_bound_is_tighter_than_unsigned_abs_under_overprediction`, `tests/test_study_calibration_compare.py::test_score_fold_uses_strictly_one_sided_signed_residuals_not_unsigned_abs` |
| Strictly held-out `SplitFamilyCqr` blocks family overlap and split leakage | `tests/test_study_calibration_cqr.py::test_split_family_cqr_fits_train_only_and_calibrates_on_disjoint_strata`, `tests/test_study_calibration_cqr.py::test_split_family_cqr_refuses_family_overlap_and_split_leakage` |
| 500-trial clustered-family split CQR Monte Carlo hits $\ge 1 - \alpha$ across strata ($K_g \ge 30$) | `tests/test_study_calibration_hierarchical.py::test_split_family_cqr_hits_nominal_coverage_across_500_clustered_family_trials` |
| Undersized strata ($K_g < 30$) fail closed or coarsen cleanly by ancillary counts | `tests/test_study_calibration_hierarchical.py::test_stratified_family_quantile_fails_closed_or_coarsens_when_below_30_families` |
| Exact Clopper-Pearson upper bounds, $\lambda \ge 0$, $K_{\text{exec}} \ge K_{\min}$, and LTT/RCPS confidence $1 - \delta$ | `tests/test_study_calibration_risk_control.py::test_clopper_pearson_upper_matches_exact_binomial_tails`, `tests/test_study_calibration_risk_control.py::test_select_selective_margin_enforces_non_negative_margins_and_min_executed_families`, `tests/test_study_calibration_risk_control.py::test_select_selective_margin_controls_selective_risk_at_confidence_1_minus_delta` |
| Marginal CRC vs. conditional selective risk separation and cluster-bootstrap audit | `tests/test_study_calibration_risk_control.py::test_marginal_crc_does_not_bound_selective_risk_whereas_ltt_rcps_and_audit_expose_it` |
| Pinball/Winkler proper-score selection replaces `0.90` cliff and reports marginal + selective risk | `tests/test_study_calibration_compare.py::test_pinball_loss_and_winkler_score_are_affine_equivalent_and_handle_infinity`, `tests/test_study_calibration_compare.py::test_proper_score_selection_replaces_brittle_ninety_percent_validation_cliff`, `tests/test_study_calibration_compare.py::test_compare_scores_reports_both_marginal_and_selective_risk_with_tolerance` |
| Wave-1 estate calibration on `NRMSE` + conservation grids with LTT/RCPS + marginal CRC audit | `tests/test_study_calibration_run.py::test_calibrate_wave1_estate_runs_nrmse_grid_stratified_cqr_and_ltt_rcps`, `tests/test_study_calibration_run.py::test_calibrate_wave1_estate_refuses_family_overlap_and_bad_splits` |
