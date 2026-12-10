# TerraRoute literature survey and capstone decision

**Decision date:** August 8, 2026
**Recommended capstone:** *TerraRoute: Support-Aware, Calibrated Risk
Estimation for Earth-System Regridding*

## Executive decision

The strongest capstone is not a learned router and not a downscaler. It is a
support-aware error and uncertainty advisor built on Omni Gridder's execution
and verification engine. Given a source field and several scientifically
eligible transformation plans, TerraRoute should estimate the incremental
error vector each complete plan is likely to inject, quantify uncertainty in
that estimate, and abstain when the evidence does not transfer. A routing
recommendation is a conditional downstream feature. It is justified only when
the candidate set has meaningful oracle opportunity and the recommendation
improves on strong non-ML baselines at matched coverage.

This direction benefits Omni Gridder directly. It turns OG from a regridding
executor into a measurable scientific decision system with declared field
support, stronger verification, reusable benchmark exports, and auditable risk
reports. It also retains a defensible applied-AI component: calibrated
pre-execution prediction of multimetric transformation outcomes.

The current experiments do not yet support the broader routing claim. The
seed-0 predictor's apparent 69.2 percent MAE skill was measured against a weak
per-method mean. Against a training-only lookup indexed by method, field
family, and source-grid size, skill falls to 9.91 percent and the event-block
bootstrap interval for improvement, -0.000354 to 0.002066, crosses zero. The
router also missed its coverage gate and did not reduce violations. These are
useful design findings, not a failed capstone. They show why the scientific
contribution should be risk estimation and verification first, with routing
earned by evidence.

## Scope and method

This is a structured narrative survey of primary research closely related to
TerraRoute and Omni Gridder. It is not an exhaustive systematic review. The
search emphasized conservative and non-conservative remapping, field support,
representation uncertainty, regridding effects on extremes, remapping
benchmarks, target-grid dependence, and the grid interfaces used by modern
machine-learning weather models. Journal articles and their official pages
were preferred over secondary summaries.

## What the literature establishes

| Finding | Evidence | Consequence for TerraRoute and OG |
|---|---|---|
| Conservation, consistency, monotonicity, and feature preservation are distinct properties. | Jones (1999), Ullrich and Taylor (2015), and Mahadevan et al. (2022) formalize different remapping properties and tests. | OG must report a vector of scientific outcomes. A single RMSE or a single `best method` label is not adequate. |
| A method's behavior depends on resolution direction, field character, and implementation details. | Jones (1999) reports diffusion from repeated first-order conservative remapping. Taylor (2024) shows that masks, area conventions, and weight application can defeat intended conservation. Marsico and Ullrich (2023) show that monotone and conservative choices involve field-dependent tradeoffs. | Candidate eligibility and expected loss must depend on field semantics and support. Method name alone is too coarse a predictor. |
| Coarse-to-fine interpolation does not restore unresolved information. | Jones (1999) distinguishes first-order behavior from higher-order and bilinear behavior. MIRA includes feature and extrema preservation because aggregate error does not describe structural loss. | OG should measure spectral power, gradients, fronts, extrema, and object statistics. TerraRoute must never describe a visually finer output grid as recovered resolution. |
| Regridding can materially alter scientific conclusions, especially distribution tails. | Rajulapati et al. (2021) find spatially varying changes in precipitation statistics and larger differences at high quantiles across common regridding methods. | Extreme-value and event-based metrics belong in the benchmark, not only pointwise error. |
| Representation mismatch is itself an uncertainty source. | Bulgin et al. (2022) distinguish representation uncertainty at the comparison interface from uncertainty in the source. Point measurements, cell averages, and gridded estimates do not represent identical quantities. | Every OG field and reference needs declared support. Comparing a cell mean with a point sample without an observation operator is scientifically invalid. |
| Regridding uncertainty can be estimated and propagated. | Bailey et al. (2023) model interpolation uncertainty for solar-radiation downscaling and show that target proximity and interpolation structure affect uncertainty. | A calibrated plan-level uncertainty estimate is a plausible scientific product. It must be validated by group and must not be called total product uncertainty unless a defensible source-uncertainty model is supplied. |
| No universal remapping method is best across all criteria. | MIRA evaluates grid independence, conservation, monotonicity, extrema, and feature preservation. The protocol exists precisely because algorithms trade properties differently. | TerraRoute should expose a risk vector and Pareto set before applying a user-specific loss or budget. |
| ML weather models still depend on explicit grid interfaces. | GenCast represents inputs and outputs on a 0.25-degree equiangular latitude-longitude grid, maps to an internal refined icosahedral mesh, and maps back (Price et al., 2025). | CRS, support, and remapping do not disappear when the forecast core is learned. GenCast is not an LCC model. Its architecture illustrates multiple grid interfaces that should be documented and tested. |

## Gap and proposed contribution

The surveyed literature provides rigorous remapping algorithms, property-based
benchmarks, examples of downstream scientific sensitivity, and one
application-specific model of regridding uncertainty. It does not, in the
papers reviewed here, provide a unified service that:

1. declares the physical support and semantics of the source and target;
2. enumerates complete, scientifically eligible plans across grid, CRS,
   resolution, alignment, mask handling, and operator;
3. predicts a multimetric vector of transformation-induced errors before the
   expensive production execution;
4. calibrates those predictions on held-out scientific groups;
5. exposes uncertainty, provenance, and abstention; and
6. recommends a plan only when the candidate set and the forecast demonstrate
   decision value over strong empirical and physics-informed baselines.

That statement is an inference from this focused survey, not a claim that no
such system exists anywhere. A publishable paper should use a broader formal
search before making a novelty claim. The defensible contribution for the
capstone is the integration and empirical evaluation of these properties in
OG, with TerraRoute as the calibrated pre-execution advisor.

## Alternative capstone paths

Scores use 1 for weak and 5 for strong. For risk, 5 means high delivery or
scientific risk.

| Path | Scientific strength | Direct OG benefit | Applied-AI fit | Risk | Decision |
|---|---:|---:|---:|---:|---|
| A. Support-aware benchmark and verification corpus | 5 | 5 | 2 | 2 | Required foundation |
| B. Calibrated pre-execution error advisor | 5 | 5 | 5 | 3 | Recommended core contribution |
| C. Source-uncertainty propagation through remapping | 4 | 4 | 3 | 4 | Valuable extension when valid ensembles exist |
| D. Spectral, front, extrema, and object preservation diagnostics | 4 | 5 | 2 | 2 | Include in the benchmark |
| E. Learned method or grid router | 3 | 3 | 5 | 5 | Conditional only; current evidence is insufficient |
| F. Adaptive local blending of remapping operators | 4 | 3 | 5 | 5 | Future research, too large for the core capstone |
| G. Differentiable remapping for end-to-end AI training | 5 | 3 | 5 | 5 | Publishable long-term path, not the first MVP |
| H. Downstream-task-aware grid selection | 5 | 4 | 4 | 5 | Strong follow-on once one task and reference are fixed |

### Why A plus B is the best combination

Path A repairs the scientific foundation. Path B provides the applied-AI
research question without asking a model to solve a decision problem that may
have no adaptive opportunity. Together they produce useful OG assets even if
the learned model fails: benchmark cases, support declarations, validation
metrics, strong baselines, and risk reports remain valuable. A learned router
alone produces little scientific value when one simple plan wins most events.

Path C is scientifically attractive but cannot be generalized from an
arbitrary noise generator. It should be an extension using product-provided
ensembles, error covariance, or a clearly bounded analytic mechanism test.
Path H could become a strong paper because it asks whether regridding changes a
real downstream quantity, but it requires choosing one task and establishing a
lawful reference. It is too broad to combine with every variable type in the
first capstone.

## Research question and hypotheses

**Research question.** On held-out variable, support, grid, and projection
families, can pre-execution plan features predict transformation-induced error
better than strong empirical and physics-informed baselines; and, only where
oracle opportunity exists, can calibrated selective recommendations reduce
scientific-budget violations at matched coverage?

**H1, multimetric predictability.** A model using only pre-execution information
improves event-block MAE and proper probabilistic scores over the best
registered training-only baseline for each outcome.

**H2, calibration and abstention.** Prediction intervals and budget-pass
probabilities meet predeclared marginal and groupwise calibration tolerances on
held-out scientific families. Coverage must fall, rather than confidence rise,
for unsupported cases.

**H3, conditional decision value.** In strata where a validation-only oracle
opportunity gate passes, a frozen policy reduces budget violations or expected
scientific loss relative to strong fixed and lookup policies at matched
automatic coverage. H3 is not tested where the opportunity gate fails.

**H4, operational value.** After H1 through H3 pass, preflight screening reduces
full validation executions or compute cost without exceeding the registered
scientific risk tolerance.

## Minimum experiment that can answer the question

### Unit of analysis

One event is a source field plus a scientific requirement and a set of complete
candidate plans. A plan contains source and target support, target grid and
CRS, physical resolution, alignment, mask policy, remapping operator, and all
operator parameters. Every candidate for an event remains in the same split.

### Benchmark strata

- intensive scalar point samples;
- intensive scalar cell means;
- extensive or flux cell integrals;
- bounded fractions and masks;
- categorical fields;
- vector fields with rotation-aware verification;
- geographic, equal-area, conformal, and polar grid families; and
- coarse-to-fine, fine-to-coarse, shifted, and partially overlapping cases.

Not every method is eligible for every stratum. Eligibility is a scientific
constraint enforced before prediction and selection.

### Outcome vector

At minimum, OG should measure normalized RMSE, bias, conservation defect,
coverage and missing-value bleed, extrema error, gradient or front displacement,
spectral-power deviation, runtime, and peak memory. Vector and categorical
strata require their own metrics. References should be analytic, independently
computed at high order, or explicitly described as imperfect comparators.

### Strong baselines

The model must beat the strongest applicable development-only alternatives,
not only a global mean:

- method-only mean;
- method by field-support and field-family lookup;
- method by field-support, resolution-ratio, alignment, and grid-family lookup
  with shrinkage for sparse cells;
- a physics-informed heuristic registered before testing; and
- a simple regularized regression or generalized additive model.

If a lookup or simple model is statistically indistinguishable from the ML
model, the simpler advisor is the result.

### Splits and falsifiers

Use grouped training, calibration, and untouched test splits. In addition to a
random grouped test, hold out complete variable, support, projection, region,
and resolution-ratio families. Use event-block bootstrap intervals. Stop the
routing experiment when rank reversals are rare, oracle regret is negligible,
forecast improvement is uncertain, groupwise calibration fails, coverage is
below the floor, or the selective policy does not improve both registered
incumbents.

## Concrete OG deliverables

1. **Support-aware schema.** Add source and target support, quantity class,
   vector basis, mask semantics, CRS family, effective physical resolution,
   reference provenance, and method eligibility with reasons.
2. **Verification suite.** Add MIRA-inspired property tests plus spectral,
   front, extreme, categorical, and vector diagnostics.
3. **Complete-plan sweep.** Generate reproducible multi-CRS cases through OG,
   including refusals and software provenance.
4. **Risk card.** For each candidate, report measured or predicted error
   vector, calibrated interval, applicability status, and scientific-budget
   pass probability.
5. **Pareto report.** Show scientifically eligible non-dominated plans before
   applying user priorities. Do not hide tradeoffs behind one score.
6. **Course-safe corpus.** Export the benchmark through the existing versioned
   TerraRoute contract without exposing proprietary OG code.
7. **Optional selective recommendation.** Enable only after the opportunity,
   skill, calibration, and matched-coverage gates pass.

## Claims to avoid

- Do not claim that bilinear is generally inferior or superior. The tested
  event distribution and metric determine the observed rank.
- Do not claim that a finer output grid is downscaled information.
- Do not call an interpolated analysis or satellite product truth.
- Do not treat point values, cell means, and cell integrals as interchangeable.
- Do not call prediction intervals total scientific uncertainty unless source,
  representation, model, and estimator components are actually included.
- Do not claim that AI weather models use LCC as a class. GenCast uses a
  latitude-longitude input/output grid and an internal icosahedral mesh.
- Do not report learned routing value against a weak baseline when a simple
  support-aware lookup explains the same signal.

## 2026-10-22 addendum: novelty-survey follow-up

A follow-up search (Copilot-assisted, this date) re-ran the novelty question
after M3/M4 closed, specifically targeting regridding-uncertainty quantification,
support-aware interpolation, conformal prediction in remote sensing, and
multi-method regridding selection. No published paper, tool, or commercial
product was found that combines all four of TerraRoute's defining properties:
(a) scores a transformation plan before execution, (b) targets
transformation-induced discrepancy specifically, (c) is support-typed, and (d)
routes or abstains among candidate plans with calibrated risk. The finding
above stands and is not weakened by the wider search.

Two results sharpen rather than change the executive decision:

- NVIDIA's Stormscope, a diffusion nowcaster trained on GOES ABI, MRMS, and GLM
  lightning (Pathak et al., 2026, already cited via the `nvidia` and `pathak`
  keys), itself bilinearly regrids its gridded lightning input with no
  discrepancy accounting in its published reference implementation. This is a
  live, SOTA-system illustration of exactly the unaddressed gap this document
  describes, in the same product family (GOES, MRMS) Tier B already uses.
- A separate, adjacent literature calibrates neural weather and climate model
  output with conformal prediction (Gopakumar et al., 2024; Harris & Sriver,
  2024). It is the closest methodological precedent for TerraRoute's own
  conformal layer, but it calibrates forecast uncertainty about a future
  atmospheric state, never transformation uncertainty in an already-observed
  field, so it does not close the gap above either. Its most direct use here is
  as a named fix for the corrected pass's own open problem (ATBD Section 12;
  VERIFICATION_MAP Section 13): the single global conformal radius over-covers
  smooth families and fails calibration transfer on every held-out family
  tested. A per-family or weighted, covariate-shift-aware conformal radius
  (Tibshirani, Barber, Candès, & Ramdas, 2019) is the concrete, citable next
  step already named in the report's future-work section, not a new finding,
  just now attached to its specific method.

Separately, in the exact IMERG product family Tier B uses, Li et al. (2026)
finds that sparse rain-gauge density, not retrieval deficiency, drives most
apparent GPM IMERG discrepancy in ground validation, i.e., support mismatch
(point gauge vs. areal product) being mistaken for method error. This is
independent domain evidence for the representation-uncertainty premise
(Bulgin et al., 2022) this document already rests on, in TerraRoute's own
product family rather than a different one.

## References

Bailey, M. D., Nychka, D., Sengupta, M., Habte, A., Xie, Y., &
Bandyopadhyay, S. (2023). Regridding uncertainty for statistical downscaling of
solar radiation. *Advances in Statistical Climatology, Meteorology and
Oceanography, 9*, 103-120. https://doi.org/10.5194/ascmo-9-103-2023

Bulgin, C. E., Thomas, C. M., Waller, J. A., & Woolliams, E. R. (2022).
Representation uncertainty in the Earth sciences. *Earth and Space Science,
9*, e2021EA002129. https://doi.org/10.1029/2021EA002129

Gopakumar, V., Oskarsson, J., Gray, A., Zanisi, L., Pamela, S., Giles, D.,
Kusner, M., & Deisenroth, M. (2024). Valid error bars for neural weather
models using conformal prediction. *arXiv*. https://doi.org/10.48550/arXiv.2406.14483

Harris, T., & Sriver, R. (2024). Quantifying uncertainty in climate
projections with conformal ensembles. *arXiv*. https://doi.org/10.48550/arXiv.2408.06642

Jones, P. W. (1999). First- and second-order conservative remapping schemes for
grids in spherical coordinates. *Monthly Weather Review, 127*(9), 2204-2210.
https://doi.org/10.1175/1520-0493(1999)127%3C2204:FASOCR%3E2.0.CO;2

Li, Y., Han, B., Chen, L., Zhou, R., & Li, R. (2026). Refine the uncertainty
of GPM IMERG precipitation product accounting for the inherent error from
rain gauges estimations. *Earth and Space Science, 13*, e2025EA004745.
https://doi.org/10.1029/2025EA004745

Mahadevan, V. S., Guerra, J. E., Jiao, X., Kuberry, P., Li, Y., Ullrich,
P. A., Marsico, D. H., Jacob, R., Bochev, P., & Jones, P. W. (2022). Metrics
for Intercomparison of Remapping Algorithms (MIRA) protocol applied to Earth
system models. *Geoscientific Model Development, 15*, 6601-6635.
https://doi.org/10.5194/gmd-15-6601-2022

Marsico, D. H., & Ullrich, P. A. (2023). Strategies for conservative and
non-conservative monotone remapping on the sphere. *Geoscientific Model
Development, 16*, 1537-1551. https://doi.org/10.5194/gmd-16-1537-2023

Pathak, J., Abbas, M. S., Harrington, P., Hu, Z., Brenowitz, N., Ravuri, S.,
Carpentieri, A., Leinonen, J., Adams, C., Hennigh, O., Geneva, N., Durran, D.,
& Pritchard, M. (2026). Learning accurate storm-scale evolution from
observations. *arXiv*. https://doi.org/10.48550/arXiv.2601.17268

Price, I., Sanchez-Gonzalez, A., Alet, F., Andersson, T. R., El-Kadi, A.,
Masters, D., Ewalds, T., Stott, J., Mohamed, S., Battaglia, P., Lam, R., &
Willson, M. (2025). Probabilistic weather forecasting with machine learning.
*Nature, 637*, 84-90. https://doi.org/10.1038/s41586-024-08252-9

Rajulapati, C. R., Papalexiou, S. M., Clark, M. P., & Pomeroy, J. W. (2021).
The perils of regridding: Examples using a global precipitation dataset.
*Journal of Applied Meteorology and Climatology, 60*(11), 1561-1573.
https://doi.org/10.1175/JAMC-D-20-0259.1

Taylor, K. E. (2024). Truly conserving with conservative remapping methods.
*Geoscientific Model Development, 17*, 415-430.
https://doi.org/10.5194/gmd-17-415-2024

Tibshirani, R. J., Barber, R. F., Candès, E. J., & Ramdas, A. (2019).
Conformal prediction under covariate shift. *Advances in Neural Information
Processing Systems, 32*. https://arxiv.org/abs/1904.06019

Ullrich, P. A., & Taylor, M. A. (2015). Arbitrary-order conservative and
consistent remapping and a theory of linear maps: Part I. *Monthly Weather
Review, 143*(6), 2419-2440. https://doi.org/10.1175/MWR-D-14-00343.1

Ullrich, P. A., Devendran, D., & Johansen, H. (2016). Arbitrary-order
conservative and consistent remapping and a theory of linear maps: Part II.
*Monthly Weather Review, 144*(4), 1529-1549.
https://doi.org/10.1175/MWR-D-15-0301.1
