# TerraRoute scientific thesis and MVP protocol

## Thesis

Users do not merely choose an interpolation method. They commit to a complete
transformation plan without direct evidence that its target grid, coordinate
reference system (CRS), resolution, method, and computational cost are suitable
for the variable and scientific requirement. TerraRoute should estimate the
distribution of numerical error injected by that plan before production
execution, report the estimate and its limits for every candidate, and identify
which plans meet a predeclared decision rule. If the available evidence cannot
support automatic routing, it should require validation.

Uncertainty is unavoidable in every transformation. A selected plan still has
uncertainty, and passing a budget is a probabilistic statement rather than a
claim of correctness. TerraRoute's primary target is the incremental numerical
uncertainty introduced by the transformation. It must distinguish that from:

- uncertainty already present in the source observations or model field;
- uncertainty created by incomplete or imperfect reference data;
- uncertainty in TerraRoute's outcome and probability estimates; and
- residual or uncharacterized uncertainty outside the experiment's scope.

TerraRoute can estimate total propagated uncertainty only when defensible
source-uncertainty information is supplied. Otherwise it reports
transformation-induced error and estimator uncertainty without presenting them
as the total uncertainty of the final scientific product.

The strongest form of the product is a two-layer decision system:

1. **Grid suitability advisor:** compare candidate target grids, projections,
   resolutions, and alignments, then forecast the transformation-induced error
   distribution of each.
2. **Conditional method router:** for a proposed grid, compare eligible
   transformation methods and identify plans whose estimated probability of
   satisfying the user's accuracy, conservation, structure, latency, and memory
   budgets exceeds a declared threshold.

These layers should be developed and validated separately before they are
combined. Otherwise a good method can hide a bad target grid, and a good grid
can hide a weak router.

## Falsifiable claims

### H1: transformation-error predictability

For held-out transformation events, a model using only pre-execution features
predicts normalized accuracy error more accurately than the strongest
registered training-only empirical or physics-informed baseline. The minimum
baseline set includes a per-method mean and a shrinkage lookup or simple model
conditioned on method, field support, field family, grid family, and resolution
relationship where those variables are available.

Primary endpoint: event-level mean absolute error (MAE) skill. Evidence requires
a positive event-block bootstrap interval for the reduction in absolute error.

### H2: calibrated transformation-risk estimates

Prediction intervals for transformation outcomes and plan-pass probabilities
retain acceptable calibration on held-out events. Calibration must also be
reported by scientifically meaningful group, including variable semantics,
projection family, resolution ratio, and in-domain versus out-of-domain status.
This hypothesis concerns TerraRoute's estimates. It does not imply that all
sources of uncertainty in the final Earth-system product have been measured.

### H3: conditional recommendation value

This hypothesis is tested only in strata where a validation-only opportunity
gate finds material rank reversals or oracle advantage. At or above a
predeclared automatic-coverage floor, an abstaining TerraRoute policy reduces
the joint-budget violation rate relative to both:

- the best global method selected only from training data; and
- a registered deterministic metadata rule.

Comparisons use the same automatically routed events. Coverage cannot be traded
away after test results are inspected.

### H4: operational value

After H1 through H3 are supported with numerical outcomes, TerraRoute reduces
validation executions, latency, memory, or compute cost without increasing the
predeclared scientific violation rate. Timing must be measured on a controlled
system with warm-up, repeated trials, and recorded hardware and software state.

## Stop conditions

TerraRoute does not have a learned-routing use case in an experiment when any
of the following holds:

- methods rarely change rank across events;
- the event-wise oracle has no material advantage over the training-only fixed
  method;
- forecast skill is non-positive or its uncertainty interval includes no
  improvement;
- the router fails the coverage floor;
- it does not reduce violations against both registered incumbents; or
- uncertainty calibration collapses on a held-out scientific group.

These are boundary findings, not reasons to change endpoints after the fact.

## Current exact manufactured-field MVP

The benchmark generates affine, wave, front, and pulse fields whose rectangular
cell means can be calculated analytically. It obtains exact source-cell means
and exact target-cell means independently. The source is transformed with real
nearest-neighbor, bilinear, and conservative-overlap implementations.

Each candidate is scored on:

- normalized accuracy error;
- absolute bias;
- relative conservation defect;
- spectral deviation;
- measured cold latency; and
- measured peak memory.

The event, rather than an individual method row, is the sampling and split
unit. All candidates for an event stay together. Training selects the fixed
baseline and fits models, calibration sets probability and conformal quantities,
and test is used once for the claims.

The primary routing experiment holds the target grid fixed within each event.
Target-grid suitability is the next, separate experiment. This separation is
important because the proposed product eventually advises users about both
grid and method, but the scientific contribution of each must be identifiable.

## Initial untouched test result

The default seed-0 run used 320 events: 192 training, 64 calibration, and 64
test events, with three methods per event. The validation set passed the
exploratory opportunity gate:

- method rank-reversal rate: 46.9 percent;
- oracle joint-pass advantage over the fixed method: 4.7 percentage points;
- mean relative accuracy advantage of the event-wise oracle: 12.4 percent.

On the untouched test set, the accuracy-error model achieved MAE 0.007658
versus 0.024874 for the registered training-only per-method-mean baseline. MAE
skill was 69.2 percent, and the event-bootstrap interval for MAE improvement
was 0.01283 to 0.02215. The original registered endpoint therefore passed.

A subsequent robustness audit found that the endpoint was too weak for the
scientific claim. A training-only lookup indexed by method, field family, and
source-grid size achieved MAE 0.008501. The model's improvement was 0.000843,
or 9.91 percent skill, with an event-block bootstrap interval of -0.000354 to
0.002066. Because the interval crosses zero, H1 is not supported under the
stronger benchmark. This audit does not rewrite the frozen result. It changes
the interpretation and the baseline required for future confirmation.

The original routing endpoint, now treated as conditional H3, was not
supported. The current policy automatically routed 31 of 64 events, or 48.4
percent, below the 50 percent coverage floor. Its joint-budget
violation rate on those events was 3.23 percent, exactly the same as both
incumbents. The absolute violation reduction was zero. Lowering the threshold
after seeing this test set would not constitute confirmation.

The result isolates the current scientific gap: method, field family, and grid
scale contain substantial forecastable signal, but this experiment does not
yet show that the learned model extracts additional generalizable information
over a strong lookup. The present lowest-latency-among-passing selection policy
also does not turn its forecasts into a better decision. Timing in this run
used one repetition and remains an engineering measurement, not evidence for
H4.

## Initial multi-CRS diagnostic result

The first production-backed CRS diagnostic used a 1-degree EPSG:4326 CONUS
source, four analytic fields, four target CRS families, and nearest-neighbor or
bilinear interpolation. All 32 plans executed through Omni Gridder with full
coverage. Complete-plan normalized-RMSE spread reached 2,644.7 percent, and
within-method spread across target CRSs reached 24.3 percent.

Those sensitivity results do not establish H3. Among the two tested
point-sampling kernels, geographic bilinear won every continuous analytic
field, and the best fixed plan's regret relative to the event oracle was 0.0
percent. The adaptive opportunity gate therefore failed. The defensible
finding is that these CRS and nearest-versus-bilinear choices affect measured
error in this experiment, but the registered event set provides no evidence
that an adaptive router would improve on one fixed plan. The experiment did
not compare conservative remapping, EWA, bucket averaging, higher-order
interpolation, categorical routing, or vector-aware methods and cannot support
a general method-superiority claim.

The diagnostic also clarified the next endpoint. Scoring each target against
analytic truth at that target's own cell centers is valid for transformation
error, but it confounds CRS suitability with source-target sampling alignment.
The next grid-advisor experiment must register a common downstream scientific
task and compare plans at a common physical-resolution, representation, or
cost budget. Projection-specific metrics must be matched to the variable and
task. Examples include cell-area error for extensive quantities, metric-aware
gradient and front geometry for sharp fields, and vector rotation for winds.

The transparently revised audit artifact is retained at
`notes/experiments/terraroute-crs-opportunity-v0.1.json`.

## Frozen v0.2 controlled uncertainty protocol

The next experiment does not modify or rerun the v0.1 routing hypothesis. It
adds a known source-error ensemble to the same exact manufactured-field layer.
For source truth $S$, source member $S_i$, transformation $T_m$, and exact
target $Y$, it records three fields for every candidate method $m$:

$$e_{T,m} = T_m(S) - Y$$

$$e_{S,m,i} = T_m(S_i) - T_m(S)$$

$$e_{O,m,i} = T_m(S_i) - Y = e_{T,m} + e_{S,m,i}$$

Consequently, mean-square total error is

$$MSE_O = MSE_T + MSE_S + 2E[e_T e_S].$$

The interaction term is retained and measured. The experiment does not assume
independence, add RMSE values, or describe the selected plan as
uncertainty-free.

The source ensemble has paired correlated random perturbations plus a known
spatial bias model. Its provenance and parameters are recorded. This is an
identifiability and propagation test under a supplied uncertainty model, not
evidence that the same model describes a satellite or NWP product.

The predeclared mechanism gates are:

1. memberwise attribution and the MSE decomposition close to $10^{-12}$;
2. at least 50 percent of events have a between-method random-uncertainty-gain
   spread of at least 0.02, and bilinear attenuates random uncertainty relative
   to nearest neighbor in at least 75 percent of events; and
3. omitting the interaction changes scalar total RMSE by at least 5 percent in
   at least 10 percent of plans.

The primary forecasting endpoint is held-out total-output-RMSE MAE versus a
development-only per-method mean. Evidence requires the event-block bootstrap
interval for MAE improvement to exclude zero. The target test events are not
used to choose features, model settings, perturbation ranges, or thresholds.

Even if all v0.2 gates pass, this remains controlled planar mechanism evidence.
It does not establish calibration of TerraRoute's estimator intervals, the
validity of a real source-product uncertainty model, or CRS-aware performance.

## Frozen v0.2 untouched test result

The seed-17 run used 240 events, 32 paired source-error members per event, and
three candidate methods. The split contained 192 development events and 48
untouched test events. All predeclared settings and gates were held fixed.

Three findings were supported:

- attribution closed to a maximum memberwise residual of
  $2.08\times10^{-16}$ and a maximum MSE-decomposition residual of
  $8.13\times10^{-18}$;
- 67.9 percent of events met the predeclared between-method uncertainty-gain
  spread, above the 50 percent gate, and bilinear attenuated propagated random
  uncertainty relative to nearest neighbor in every event; and
- the held-out total-output-RMSE forecast achieved MAE 0.01099 versus 0.02553
  for the registered development-only per-method mean, a 56.9 percent MAE
  skill score. The event-block bootstrap interval for MAE improvement was
  0.00953 to 0.01949, so the registered primary endpoint passed. A stronger
  support-aware baseline has not yet been applied to v0.2, so this result does
  not independently establish the revised H1.

The predeclared covariance-materiality claim was not supported. Omitting the
measured interaction term changed scalar total RMSE by at least 5 percent in
7 of 720 plans, or 0.97 percent, below the required 10 percent. This is a
negative result for the stated frequency claim under this controlled bias and
correlation model. It is not evidence that interaction is mathematically absent
or can be dropped in future experiments. The exact decomposition still retains
and reports it.

Because one predeclared gate failed, the combined v0.2 claim is not supported.
The scientifically defensible thesis is narrower: candidate transformations
can measurably modify supplied source uncertainty, and the registered model
beat a per-method mean for total output error in this controlled mechanism
layer. Whether it beats a strong support-aware baseline remains open.
TerraRoute should measure the interaction where source ensembles permit it,
but its contribution must not depend on assuming that the interaction is
usually large.

The audit bundle is retained locally at
`runs/uncertainty-v0.2-seed17/`. The `runs/` directory is intentionally
gitignored; the summary and frozen interpretation are preserved here.

## Event-block bootstrap power analysis (2026-08-24)

The v0.1 and v0.2 results above report bootstrap confidence intervals but
never justified the event count that produced them. `terraroute.power`
closes this: a simulation-based design-power method (Arnold, Hogan, Colford,
& Hubbard, 2011; Kleinman & Huang, 2016) that simulates per-event
improvement draws under an assumed effect, runs the same percentile
bootstrap the evaluation code already uses, and measures how often the
interval excludes zero.

Calibrated to the v0.1 pilot's own strong-baseline H1 result (mean
improvement 0.000843, bootstrap CI [-0.000354, 0.002066] at 64 test events,
giving a derived per-event standard deviation of approximately 0.00494):
detecting an effect this size at 80% power needs approximately 300 test
events. The measured power curve: 40 events, 21%; 60, 27%; 80, 35%; 100,
42%; 150, 56%; 200, 69%; 300, 85%.

The proposal's 720-event contract at a 60/20/20 split yields 144 test
events -- approximately 55% power against this specific effect size. This
is not a defect in the contract's total size so much as an unstated
consequence of the split ratio: the design was never checked against the
one effect size that is actually in evidence (the pilot's own). Three
honest paths, not yet chosen: grow the total budget so the 20% test slice
reaches ~300 (roughly 1,500 events total); shift the split toward test at
the same total (e.g., 60/10/30 gives ~216 test events, ~70% power, still
short of 80%); or keep the current contract and explicitly report it as
underpowered for an effect this small, so a marginal or null H1 result
reads as expected rather than as evidence the design failed. Whichever path
is chosen, restate the reasoning in Methods 4.9 rather than leaving the
720-event figure looking like a power-justified number it currently is
not.

## How to strengthen and expand TerraRoute

### 1. Target-grid and CRS suitability

Construct events in which the candidates include complete plans, not only
methods: native or alternative projection, target resolution, grid alignment,
and transformation operator. Initial families should include geographic
latitude-longitude, Lambert conformal conic, polar stereographic, an equal-area
projection, and a native sensor geometry where a lawful reference can be
constructed.

Score projection-dependent distortion and transformation error separately.
The advisor should return an error vector and uncertainty for each candidate,
not a universal claim that one CRS is best.

### 2. Variable semantics

Register different eligible methods and metrics for intensive scalars,
extensive quantities or fluxes, vector components, circular direction,
categorical fields, and bounded fractions. A scientifically invalid method must
be excluded before ranking rather than merely assigned a low score.

### 3. Coarse-to-fine smoothing

Test the specific claim that default bilinear interpolation can produce a
visually finer grid without recovering fine-scale information. Use spectral
power loss, gradient attenuation, extreme-value attenuation, front displacement,
and object or event statistics in addition to pointwise error. Include a
bilinear-only negative-control study so the result cannot be attributed to the
router.

### 4. Out-of-distribution validation

Hold out complete scientific groups, one at a time: field family, variable
semantics, projection family, source product, region, and resolution-ratio
band. Report coverage and error within every group. Add label-permutation and
feature-ablation controls. If uncertainty is not reliable in a held-out group,
the correct behavior is abstention.

### 5. Real transformation sweeps

Consume an exported, course-safe sweep from Omni Gridder through a versioned
data contract. TerraRoute should not depend on the proprietary implementation.
The export must record source and target grids, CRS definitions, method
parameters, variable semantics, software versions, hardware, masks, units,
reference provenance, and all measured outcomes.

For numerical verification, prefer analytic or independently computed
high-order references. Observational and analysis products may be useful
comparators, but an already interpolated product must not be labeled as truth.

### 6. Downscaling as a later candidate

The learned downscaler is not the thesis of TerraRoute. After deterministic
routing value is established, it can enter as another eligible plan for
coarse-to-fine tasks. It must meet the same budgets and also be tested for
invented structure, spectral behavior, extreme preservation, conservation, and
out-of-distribution failure. It receives no privileged status because it is
learned.

### 7. Decision policy research

Use the current result only for hypothesis generation. Candidate improvements
include optimizing expected scientific loss rather than latency after a pass
threshold, modeling the margin to each budget, and distinguishing preventable
violations from unavoidable events. Any revised policy must be frozen and
evaluated on newly generated events, not the seed-0 test set.

## Evidence ladder

1. **Engineering smoke:** planted signal verifies software and audit mechanics.
2. **Exact numerical verification:** manufactured fields test mechanisms and
   falsify weak routing policies.
3. **CRS-aware sweep:** complete grid and method plans test the intended
   transformation domain.
4. **Scientific external validation:** held-out source products, variables,
   projections, and regions test generalization.
5. **Operational validation:** controlled service experiments test cost and
   latency value.

The project becomes publication-ready only when it supplies reproducible
evidence at least through the CRS-aware and external-validation layers. The
current MVP is strong enough to define the contribution and expose a failed
policy, but not yet to establish the full TerraRoute claim.

## Next build sprint

1. Retain the frozen v0.1 and v0.2 results, including their failed gates and the
   post hoc strong-baseline audit.
2. Extend the Omni Gridder schema with physical support, vector basis, mask
   semantics, complete-plan parameters, eligibility, and refusal reasons.
3. Add MIRA-inspired verification plus spectral, front, extrema, categorical,
   and vector metrics appropriate to each scientific stratum.
4. Generate exact or independently verified multi-CRS cases with comparable
   physical-resolution, representation, or downstream-task budgets.
5. Register strong lookup, shrinkage, simple-regression, and physics-informed
   baselines before fitting a higher-capacity model.
6. Evaluate multimetric error prediction and calibration on held-out support,
   field, grid, projection, region, and resolution-ratio families.
7. Test routing only in strata that pass a validation-only oracle-opportunity
   gate, using a frozen scientific-loss policy at matched coverage.
8. Publish the OG risk-card output, audit bundle, course-safe corpus, and
   reproducible analysis.

The supporting literature survey and path comparison are in
`notes/literature-survey-and-capstone-paths.md`.
