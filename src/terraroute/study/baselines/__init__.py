"""Phase 3: the baselines H1 is tested against (publication plan, Section 4.5).

Modules:

* ``estimation_variance`` - each linear plan's expected squared error from
  block-to-block covariances under an exponential or Gaussian model
  (Matheron, 1963), and the share that a nugget at native support adds.
  Promoted from ``notes/worked-examples/geostat_baseline.py``.
* ``covariance_fit`` - the fit of that model to the coarse source field alone,
  and the predicted RMSE of a plan under the fitted model. Its specification
  will be frozen in the preregistration.
* ``physics_rule`` - rung 1 of the ladder. One method per config from the
  quantity's semantics (conservative for extensive quantities), the regret
  score every rung shares, and the choice of the ladder's baseline between the
  rule and each fixed method on validation rows only.
* ``additive`` - rung 2 of the ladder. One ridge curve per method on cubic
  splines of the pre-execution inputs, fitted on train rows only, a routing to
  the method with the lowest prediction, and the comparison with the ladder's
  baseline on validation rows.
* ``gradient_boosting`` - rung 3 of the ladder. One pooled gradient-boosted
  model with ``method`` as an input, fitted on train rows only under the
  thread cap of ``terraroute.compute_threads``, with the same routing and the
  same comparison with the ladder's baseline.

Planned modules:

* ``strongest_september`` - the stronger of the support-aware lookup and the
  per-method training mean, chosen on validation data (defect 5), not on
  test outcomes.
"""
