"""Phase 4: bounds and the execute-or-validate decision (publication plan, Section 4.6).

Modules:

* ``upper_quantile`` - the ``1 - alpha`` quantile of ``log(E + epsilon)``
  for one outcome, fitted on train rows with rung 3's estimator and the
  pinball loss, and one epsilon per outcome at its numerical floor.
* ``cqr`` - the primary score, one-sided conformalized quantile regression
  on the log error (Romano et al., 2019), pooled per event into one
  correction; the bound at a new row is ``exp(q + correction) - epsilon``.
* ``locally_weighted`` - the secondary score (Lei et al., 2018): each
  absolute residual over a spread the caller supplies, pooled per event
  or config into one calibrated multiplier; the radius at a new row is
  the multiplier times its spread.
* ``hierarchical`` - family-level calibration of either score by
  hierarchical conformal prediction (Lee et al., 2026), every family
  weighted equally; ``K`` families certify at most ``K / (K + 1)``, so a
  90% statement needs nine.
* ``risk_control`` - conformal risk control (Angelopoulos et al., 2024) on
  a margin applied to the training-fitted upper quantile, with the loss
  "executed automatically and broke a tolerance" made monotone per event,
  one margin per tolerance level.
* ``compare`` - the command that compares CQR, the locally weighted score
  and the September constant radius on hashed halves of the validation
  families, and the rule that picks one.

* ``tolerance_levels`` - the command that computes the MRMS and IMERG ``rmse``
  tolerance levels (the 50th, 75th and 90th percentiles of always-bilinear's
  per-config ``rmse`` on an estate's train rows, to two significant figures)
  and writes them with the hashes of its inputs.

The rank rule for conformal scores is the September
``conformal.finite_sample_quantile``, fixed in place for defect 7, which
``cqr`` and ``locally_weighted`` import through ``grouped_max_radius``. It
returns the k-th order statistic, or an infinite bound (validate first) when
too few scores remain. ``hierarchical`` takes its rank from the same product.

``run`` makes the one calibration run from the frozen preregistration. It is
the only module that asks the loader for calibration rows, and it does so
after the models are fitted and fixed by the hashes of their predictions.

Nothing that enters a calibration score or loss is fitted on the
calibration events: the applicability envelope and any isotonic map are
fitted on validation data.
"""
