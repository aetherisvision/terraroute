"""Item 5: select the H4 automatic-coverage probability threshold on validation.

Threshold-freeze decision item 5 (``business/capstone/notes/threshold-
freeze-decisions-2026-09-02.md``): "the probability threshold is the value
that gives at least 80 percent automatic coverage on the validation split,
read from the existing threshold-sensitivity table and frozen before the
test open." This module regenerates that table against a real held-out
Tier A validation partition (``terraroute/split.py::subdivide_train_events``)
instead of calibration or test, and reports -- but never writes -- the
chosen value: ``terraroute/frozen.py``'s own docstring is explicit that
``FROZEN.h4_probability_threshold`` is recorded by Marston's hand after he
reviews this table, not by any script.

Rubric element: Model Optimization.
"""

from __future__ import annotations

from pathlib import Path

from terraroute.benchmark_store import (
    load_manufactured_benchmark,
    save_manufactured_benchmark,
)
from terraroute.evaluation import evaluate_routing
from terraroute.frozen import FROZEN
from terraroute.manufactured import make_manufactured_plan_outcomes
from terraroute.model import TerraRouteConfig, TerraRouteModel
from terraroute.opportunity import DecisionValueConfig, assess_decision_value
from terraroute.split import split_by_event, subdivide_train_events

_CANDIDATE_THRESHOLDS: tuple[float, ...] = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))


def select_h4_threshold(
    *,
    n_events: int = 2500,
    seed: int = 0,
    validation_fraction: float = 0.25,
    benchmark_path: str | Path | None = None,
    save_benchmark_path: str | Path | None = None,
) -> dict:
    """Fit on reduced-train+calibration, score every candidate threshold on validation.

    ``benchmark_path``, when given, loads the manufactured benchmark from
    there (:func:`benchmark_store.load_manufactured_benchmark`) instead of
    regenerating it -- reproducing exactly the same run
    (:mod:`benchmark_store`'s own module docstring: ``cold_latency_s`` is
    measured wall-clock, not otherwise reproducible across two separate
    generations) rather than a fresh one with the same ``seed`` but
    different measured latencies. Omitted (the default), a fresh benchmark
    is generated as before; passing ``save_benchmark_path`` in that case
    additionally persists it there (Fable review item 5, 2026-09-03) so a
    later stage (e.g. ``terraroute-test-open``) can load the exact same
    frame this sensitivity table was computed against.

    Returns a plain-data report: the full sensitivity table (one row per
    candidate threshold with its automatic coverage and violation rate,
    exactly ``evaluate_routing``'s own ``coverage``/``automatic_violation_rate``
    fields -- "automatic coverage" *is* "fraction of validation events whose
    ``select_plan`` action is execute", nothing needs to be recomputed), the
    chosen threshold (the largest candidate meeting
    ``FROZEN.h4_min_common_coverage``, or -- flagged -- the smallest
    candidate if none reaches it, see ``_choose_threshold``), and the
    decision-value gate result on the same validation split, for the record,
    and ``applicability_fit_split``, the split the envelope and the
    pass-probability map were fit on.

    The envelope and the pass-probability map are fit on the split the
    frozen record names, so the chosen threshold applies to the map the
    test-open model uses. The validation partition is the frame the
    threshold is scored on, so a frozen record of ``"validation"`` has no
    held-out frame here and the fit refuses it.
    """
    if benchmark_path is not None:
        outcomes = load_manufactured_benchmark(benchmark_path)
    else:
        outcomes = make_manufactured_plan_outcomes(
            n_events=n_events, seed=seed, budgets=FROZEN.tier_a_budgets
        )
        if save_benchmark_path is not None:
            save_manufactured_benchmark(outcomes, save_benchmark_path, n_events=n_events, seed=seed)
    training, calibration, _test = split_by_event(outcomes, seed=seed)
    reduced_train, validation = subdivide_train_events(
        training, seed=seed, validation_fraction=validation_fraction
    )

    model = TerraRouteModel.fit(
        reduced_train,
        calibration,
        TerraRouteConfig(random_state=seed),
        applicability_fit_split=FROZEN.tier_a_applicability_fit_split,
    )
    predictions = model.predict(validation)

    table: list[dict] = []
    for threshold in _CANDIDATE_THRESHOLDS:
        summary, _decisions = evaluate_routing(predictions, validation, threshold)
        table.append(
            {
                "probability_threshold": threshold,
                "coverage": summary["coverage"],
                "automatic_violation_rate": summary["automatic_violation_rate"],
                "n_events": summary["n_events"],
            }
        )

    chosen, below_minimum_coverage = _choose_threshold(table, FROZEN.h4_min_common_coverage)

    decision_value_validation = assess_decision_value(
        reduced_train, validation, DecisionValueConfig(seed=seed)
    )

    return {
        "n_events": n_events,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "n_train_events": int(reduced_train["event_id"].nunique()),
        "n_validation_events": int(validation["event_id"].nunique()),
        "n_calibration_events": int(calibration["event_id"].nunique()),
        "min_common_coverage": FROZEN.h4_min_common_coverage,
        "applicability_fit_split": model.applicability_fit_split,
        "table": table,
        "chosen_probability_threshold": chosen["probability_threshold"],
        "chosen_coverage": chosen["coverage"],
        "chosen_below_min_coverage": below_minimum_coverage,
        "decision_value_validation": {
            key: value for key, value in decision_value_validation.items() if key != "event_records"
        },
    }


def _choose_threshold(table: list[dict], min_common_coverage: float) -> tuple[dict, bool]:
    """Pick the frozen selection rule's winning row, and whether it fell
    back below the coverage floor.

    Factored out (Fable review item 10, 2026-09-03) so the monotonicity
    assumption and the fallback rule are independently testable without
    fitting a real model. Raises if ``table``'s coverage column is not
    monotone non-increasing in ``probability_threshold`` (``table`` must
    already be ordered by ascending threshold, as :func:`select_h4_threshold`
    builds it) -- coverage is the fraction of events whose calibrated
    joint-pass probability clears the threshold, and raising the bar can
    only shrink, never grow, that fraction; a violation means something is
    wrong upstream (e.g. a non-deterministic model), not a property of real
    data that should ever actually happen.
    """
    coverages = [row["coverage"] for row in table]
    non_increasing = all(coverages[i] >= coverages[i + 1] - 1e-9 for i in range(len(coverages) - 1))
    if not non_increasing:
        raise ValueError(
            "automatic coverage must be monotone non-increasing in the "
            "probability threshold, got: "
            f"{[(row['probability_threshold'], row['coverage']) for row in table]}"
        )

    eligible = [row for row in table if row["coverage"] >= min_common_coverage]
    if eligible:
        return max(eligible, key=lambda row: row["probability_threshold"]), False

    # No candidate reaches the floor. Coverage is monotone non-increasing in
    # the threshold (asserted above), so the smallest candidate threshold is
    # the one with the largest -- not necessarily unique -- coverage in the
    # table; select it directly by threshold rather than via
    # max(..., key=coverage) ("maximum coverage" fallback, corrected
    # 2026-09-03: that phrasing described an incidental effect of
    # monotonicity, not the actual selection rule).
    return min(table, key=lambda row: row["probability_threshold"]), True


__all__ = ["select_h4_threshold"]
