"""Tests of conformal risk control on the margin, its loss, its corrected risk and its refusals.

A plan row carries a headroom, the largest margin short of which it is
supported, a cost, and whether running it breaks a tolerance. The planted
draws have one plan per event with a headroom uniform on 0 to 10 that breaks
when its headroom is under 4. At margin ``m`` a plan runs when its headroom
is above ``m``, so the rate of events that run and break is ``(4 - m) / 10``
below 4 and zero from there on. At alpha 0.1 the margin is 3.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from terraroute.study.calibration import risk_control

ALPHA = 0.1
BREAKS_BELOW = 4.0
PLANTED_MARGIN = BREAKS_BELOW - 10.0 * ALPHA
GRID = np.round(np.arange(0.0, 6.0001, 0.05), 2)
EVENTS = 4000
FRESH_EVENTS = 4000
SEEDS = 100
SIGMAS = 4

# One event. The cheap plan is safe and loses its support first. The dear plan breaks.
HEADROOM = np.array([1.0, 3.0])
BREAKS = np.array([False, True])
COST = np.array([0.0, 1.0])
EVENT_IDS = np.array(["e", "e"])
MARGINS = np.array([0.0, 2.0, 4.0])
ROWS = {"headroom": HEADROOM, "breaks": BREAKS, "cost": COST, "event_ids": EVENT_IDS}


def _losses(monotone: bool = True, **replacements) -> np.ndarray:
    losses = risk_control.event_losses if monotone else risk_control.raw_event_losses
    return losses(**{**ROWS, "margins": MARGINS, **replacements})


def _planted(rng: np.random.Generator, events: int) -> dict[str, np.ndarray]:
    headroom = rng.uniform(0.0, 10.0, events)
    return {
        "headroom": headroom,
        "breaks": headroom < BREAKS_BELOW,
        "cost": np.zeros(events),
        "event_ids": np.arange(events),
    }


def test_the_raw_loss_rises_when_a_more_cautious_margin_changes_the_cheapest_plan():
    assert _losses(monotone=False).tolist() == [[0.0, 1.0, 0.0]]


def test_the_monotone_loss_is_the_running_maximum_from_the_cautious_side():
    assert _losses().tolist() == [[1.0, 1.0, 0.0]]


def test_a_plan_is_supported_only_strictly_below_its_headroom():
    assert _losses(monotone=False, margins=np.array([0.99, 1.0, 2.99, 3.0])).tolist() == [
        [0.0, 1.0, 1.0, 0.0]
    ]


def test_the_cheapest_supported_plan_runs_whatever_the_row_order():
    reverse = {name: values[::-1] for name, values in ROWS.items()}

    assert _losses(monotone=False, **reverse).tolist() == [[0.0, 1.0, 0.0]]


def test_plans_of_equal_cost_run_the_first_row():
    tied = np.zeros(2)

    assert _losses(monotone=False, cost=tied, margins=np.array([0.0])).tolist() == [[0.0]]
    first_breaks = _losses(
        monotone=False, cost=tied, breaks=np.array([True, False]), margins=np.array([0.0])
    )
    assert first_breaks.tolist() == [[1.0]]


def test_losses_have_one_row_per_event_in_order_of_first_appearance():
    losses = risk_control.event_losses(
        headroom=np.array([5.0, 5.0, 5.0]),
        breaks=np.array([True, False, True]),
        cost=np.zeros(3),
        event_ids=np.array(["b", "a", "c"]),
        margins=np.array([0.0, 6.0]),
    )

    assert losses.tolist() == [[1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]


def test_the_corrected_risk_adds_one_loss_of_one_to_the_sum():
    losses = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])

    assert risk_control.corrected_risk(losses) == pytest.approx([3 / 4, 1 / 4])


def test_the_margin_is_the_least_cautious_one_whose_corrected_risk_is_at_most_alpha():
    # Nine events with headroom 5. Three break. The corrected risk is 4/10 below 5 and 1/10 at 5.
    rows = {
        "headroom": np.full(9, 5.0),
        "breaks": np.arange(9) < 3,
        "cost": np.zeros(9),
        "event_ids": np.arange(9),
    }
    grid = np.array([4.0, 5.0, 6.0])

    at_a_tenth = risk_control.select_margin(**rows, margins=grid, alpha=0.1)
    at_four_tenths = risk_control.select_margin(**rows, margins=grid, alpha=0.4)

    assert (at_a_tenth.value, at_a_tenth.corrected_risk) == (5.0, pytest.approx(0.1))
    assert (at_four_tenths.value, at_four_tenths.corrected_risk) == (4.0, pytest.approx(0.4))
    assert at_a_tenth.events == 9


def test_the_margin_is_set_on_the_monotone_loss_where_the_raw_loss_would_allow_less():
    # Nine copies of the event whose raw loss is 0, 1, 0 over the grid. The raw corrected
    # risk is 1/10 at the least cautious margin. The monotone one is 1 there and at the next.
    rows = {name: np.tile(values, 9) for name, values in ROWS.items()}
    rows["event_ids"] = np.repeat(np.arange(9), 2)

    fitted = risk_control.select_margin(**rows, margins=MARGINS, alpha=ALPHA)

    assert risk_control.corrected_risk(
        risk_control.raw_event_losses(**rows, margins=MARGINS)
    ) == pytest.approx([0.1, 1.0, 0.1])
    assert fitted.value == 4.0


def test_losses_refuse_series_whose_indexes_differ():
    with pytest.raises(ValueError, match="index"):
        _losses(headroom=pd.Series(HEADROOM), breaks=pd.Series(BREAKS, index=[1, 0]))


def test_no_margin_on_the_grid_gives_plus_infinity_and_the_risk_of_running_nothing():
    rows = _planted(np.random.default_rng(0), 50)

    fitted = risk_control.select_margin(**rows, margins=np.array([0.0, 1.0]), alpha=ALPHA)

    assert fitted.value == math.inf
    assert fitted.corrected_risk == pytest.approx(1 / 51)


def test_too_few_events_give_plus_infinity_even_when_nothing_breaks():
    rows = {
        "headroom": np.full(8, 5.0),
        "breaks": np.zeros(8, dtype=bool),
        "cost": np.zeros(8),
        "event_ids": np.arange(8),
    }

    assert risk_control.select_margin(**rows, margins=GRID, alpha=ALPHA).value == math.inf
    nine = {name: np.append(values, values[0]) for name, values in rows.items()}
    nine["event_ids"] = np.arange(9)
    assert risk_control.select_margin(**nine, margins=GRID, alpha=ALPHA).value == 0.0


def test_the_margin_recovers_the_planted_threshold():
    rows = _planted(np.random.default_rng(0), 200_000)

    fitted = risk_control.select_margin(**rows, margins=GRID, alpha=ALPHA)

    assert fitted.value == pytest.approx(PLANTED_MARGIN, abs=0.051)


def test_new_events_run_and_break_at_a_rate_of_at_most_alpha_over_many_seeds():
    rates = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        fitted = risk_control.select_margin(**_planted(rng, EVENTS), margins=GRID, alpha=ALPHA)
        fresh = _planted(rng, FRESH_EVENTS)
        rates.append(np.mean((fresh["headroom"] > fitted.value) & fresh["breaks"]))

    seed_sd = math.sqrt(ALPHA * (1 - ALPHA) * (1 / EVENTS + 1 / FRESH_EVENTS))
    band = SIGMAS * seed_sd / math.sqrt(SEEDS)
    assert np.mean(rates) <= ALPHA + band
    # The grid step of 0.05 costs at most 0.005 of rate, so the margin is not far too cautious.
    assert np.mean(rates) >= ALPHA - 0.005 - band


def test_headroom_is_the_smallest_gap_to_an_applicable_log_tolerance():
    quantiles = pd.DataFrame({"rmse": np.log([0.01, 0.01]), "defect": np.log([0.001, 0.001])})
    applicable = pd.DataFrame({"rmse": [True, True], "defect": [True, False]})

    headroom = risk_control.headroom(
        quantiles=quantiles,
        tolerances={"rmse": 0.1, "defect": 0.002},
        epsilons={"rmse": 1e-8, "defect": 1e-12},
        applicable=applicable,
    )

    assert headroom == pytest.approx(
        [math.log(0.002 + 1e-12) - math.log(0.001), math.log(0.1 + 1e-8) - math.log(0.01)]
    )


def test_a_plan_breaks_when_any_applicable_error_is_above_its_tolerance():
    errors = pd.DataFrame({"rmse": [0.05, 0.2, 0.05, 0.1], "defect": [0.0, 0.0, 0.5, 0.5]})
    applicable = pd.DataFrame({"rmse": [True] * 4, "defect": [True, True, True, False]})

    breaks = risk_control.breaks_tolerance(
        errors=errors, tolerances={"rmse": 0.1, "defect": 0.01}, applicable=applicable
    )

    assert breaks.tolist() == [False, True, True, False]


def test_headroom_and_breaks_refuse_a_row_with_no_applicable_tolerance():
    table = pd.DataFrame({"rmse": [0.0, 0.0]})
    none = pd.DataFrame({"rmse": [True, False]})

    with pytest.raises(ValueError, match="no applicable tolerance"):
        risk_control.headroom(
            quantiles=table, tolerances={"rmse": 0.1}, epsilons={"rmse": 1e-8}, applicable=none
        )
    with pytest.raises(ValueError, match="no applicable tolerance"):
        risk_control.breaks_tolerance(errors=table, tolerances={"rmse": 0.1}, applicable=none)


@pytest.mark.parametrize(
    "applicable",
    [
        pytest.param(pd.DataFrame({"rmse": [True, True]}, index=[1, 0]), id="other-index"),
        pytest.param(pd.DataFrame({"mae": [True, True]}), id="no-column"),
        pytest.param(pd.DataFrame({"rmse": [1.0, 0.0]}), id="not-boolean"),
    ],
)
def test_headroom_and_breaks_refuse_an_applicability_table_that_does_not_fit(applicable):
    table = pd.DataFrame({"rmse": [0.0, 0.0]})

    with pytest.raises(ValueError, match="applicable"):
        risk_control.breaks_tolerance(errors=table, tolerances={"rmse": 0.1}, applicable=applicable)


@pytest.mark.parametrize("epsilons", [{}, {"rmse": 0.0}, {"rmse": -1e-8}, {"rmse": np.nan}])
def test_headroom_refuses_an_epsilon_that_is_absent_or_not_positive(epsilons):
    with pytest.raises(ValueError, match="epsilon"):
        risk_control.headroom(
            quantiles=pd.DataFrame({"rmse": [0.0]}), tolerances={"rmse": 0.1}, epsilons=epsilons
        )


def test_headroom_grows_with_epsilon():
    arguments = {"quantiles": pd.DataFrame({"rmse": [0.0]}), "tolerances": {"rmse": 0.1}}

    small = risk_control.headroom(**arguments, epsilons={"rmse": 1e-8})
    large = risk_control.headroom(**arguments, epsilons={"rmse": 0.1})

    assert large - small == pytest.approx(math.log(0.2) - math.log(0.1 + 1e-8))


@pytest.mark.parametrize("value", [-0.1, np.inf])
def test_breaks_refuse_an_error_that_is_negative_or_not_finite(value):
    with pytest.raises(ValueError, match="negative|finite"):
        risk_control.breaks_tolerance(
            errors=pd.DataFrame({"rmse": [value]}), tolerances={"rmse": 0.1}
        )


def test_headroom_refuses_a_quantile_that_is_not_finite():
    with pytest.raises(ValueError, match="finite"):
        risk_control.headroom(
            quantiles=pd.DataFrame({"rmse": [np.inf]}),
            tolerances={"rmse": 0.1},
            epsilons={"rmse": 1e-8},
        )


def test_headroom_and_breaks_refuse_an_outcome_without_a_tolerance_or_a_value():
    table = pd.DataFrame({"rmse": [0.0], "mae": [0.0]})

    with pytest.raises(ValueError, match="mae"):
        risk_control.breaks_tolerance(errors=table, tolerances={"rmse": 0.1})
    with pytest.raises(ValueError, match="missing"):
        risk_control.breaks_tolerance(
            errors=pd.DataFrame({"rmse": [np.nan]}), tolerances={"rmse": 0.1}
        )
    with pytest.raises(ValueError, match="positive"):
        risk_control.headroom(
            quantiles=table[["rmse"]], tolerances={"rmse": 0.0}, epsilons={"rmse": 1e-8}
        )


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("headroom", np.array([1.0, np.nan])),
        ("cost", np.array([0.0, np.nan])),
        ("breaks", np.array([0.0, 1.0])),
        ("event_ids", np.array(["e", None], dtype=object)),
        ("headroom", np.array([1.0, 2.0, 3.0])),
        ("cost", np.zeros((2, 1))),
    ],
)
def test_losses_refuse_rows_that_are_missing_mistyped_or_misshapen(name, values):
    with pytest.raises(ValueError, match=name):
        _losses(**{name: values})


@pytest.mark.parametrize(
    "margins",
    [np.array([]), np.array([1.0, 1.0]), np.array([2.0, 1.0]), np.array([0.0, np.inf])],
)
def test_losses_refuse_a_grid_that_is_empty_unsorted_or_not_finite(margins):
    with pytest.raises(ValueError, match="margins"):
        _losses(margins=margins)


def test_losses_refuse_no_rows():
    empty = {name: values[:0] for name, values in ROWS.items()}
    with pytest.raises(ValueError, match="at least one row"):
        _losses(**empty)


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_the_margin_refuses_an_alpha_outside_zero_to_one(alpha):
    with pytest.raises(ValueError, match="alpha"):
        risk_control.select_margin(**ROWS, margins=MARGINS, alpha=alpha)


def test_clopper_pearson_upper_matches_exact_binomial_tails():
    from scipy.stats import binom

    assert risk_control.clopper_pearson_upper(0, 0, 0.05) == 1.0
    assert risk_control.clopper_pearson_upper(10, 10, 0.05) == 1.0
    # Zero violations at K=30 certifies alpha=0.10 at 95% confidence; K=28 does not.
    u30 = risk_control.clopper_pearson_upper(0, 30, 0.05)
    u28 = risk_control.clopper_pearson_upper(0, 28, 0.05)
    assert u30 == pytest.approx(1.0 - 0.05 ** (1.0 / 30.0))
    assert u30 < 0.10 < u28

    for v, n, delta in [(1, 50, 0.05), (3, 120, 0.01), (7, 80, 0.10)]:
        ucb = risk_control.clopper_pearson_upper(v, n, delta)
        assert binom.cdf(v, n, ucb) == pytest.approx(delta, abs=1e-10)


@pytest.mark.parametrize(
    ("v", "n", "delta"),
    [(-1, 10, 0.05), (11, 10, 0.05), (0, -1, 0.05), (0, 10, 0.0), (0, 10, 1.0), (True, 10, 0.05)],
)
def test_clopper_pearson_upper_refuses_invalid_inputs(v, n, delta):
    with pytest.raises(ValueError):
        risk_control.clopper_pearson_upper(v, n, delta)


def test_select_selective_margin_enforces_non_negative_margins_and_min_executed_families():
    n_fams = 40
    rows = {
        "headroom": np.full(n_fams, 2.0),
        "breaks": np.zeros(n_fams, dtype=bool),
        "cost": np.zeros(n_fams),
        "event_ids": np.arange(n_fams),
        "family_ids": np.arange(n_fams),
    }

    with pytest.raises(ValueError, match="non-negative"):
        risk_control.select_selective_margin(
            **rows, margins=np.array([-0.1, 0.0, 0.5]), alpha=0.1, delta=0.05
        )

    # Only 25 executing families (< K_min=30) must fail closed to +inf even with 0 violations.
    small = {name: val[:25] for name, val in rows.items()}
    too_few = risk_control.select_selective_margin(
        **small,
        margins=np.array([0.0, 0.5]),
        alpha=0.1,
        delta=0.05,
        min_executed_families=30,
    )
    assert too_few.value == math.inf
    assert too_few.executed_families == 0

    enough = risk_control.select_selective_margin(
        **rows,
        margins=np.array([0.0, 0.5]),
        alpha=0.1,
        delta=0.05,
        min_executed_families=30,
    )
    assert enough.value == 0.0
    assert enough.executed_families == n_fams
    assert enough.violated_families == 0
    assert enough.clopper_pearson_upper <= 0.1


def test_select_selective_margin_uses_family_clusters_not_inflated_event_counts():
    # 10 families x 10 events each = 100 events, but only 10 exchangeable families (< K_min=30).
    family_ids = np.repeat(np.arange(10), 10)
    event_ids = np.arange(100)
    res = risk_control.select_selective_margin(
        headroom=np.full(100, 1.0),
        breaks=np.zeros(100, dtype=bool),
        cost=np.zeros(100),
        event_ids=event_ids,
        family_ids=family_ids,
        margins=np.array([0.0]),
        alpha=0.1,
        delta=0.05,
        min_executed_families=30,
    )
    assert res.value == math.inf
    assert res.total_families == 10


def test_marginal_crc_does_not_bound_selective_risk_whereas_ltt_rcps_and_audit_expose_it():
    # 200 families, 1 event each:
    # - 160 families have headroom = -1.0 (never execute at lambda >= 0)
    # - 40 families have headroom = 0.5 (execute at lambda = 0.0) and 16 of them break!
    # Marginal joint risk at lambda=0: 16/200 = 0.08 (corrected (16+1)/201 = 0.0846 <= 0.10!)
    # Conditional selective risk at lambda=0: 16/40 = 0.40 >> 0.10!
    n_fams = 200
    hr = np.concatenate([np.full(160, -1.0), np.full(40, 0.5)])
    brk = np.zeros(n_fams, dtype=bool)
    brk[160:176] = True
    ids = np.arange(n_fams)
    grid = np.array([0.0, 1.0])

    marginal = risk_control.select_margin(
        headroom=hr, breaks=brk, cost=np.zeros(n_fams), event_ids=ids, margins=grid, alpha=0.1
    )
    selective = risk_control.select_selective_margin(
        headroom=hr,
        breaks=brk,
        cost=np.zeros(n_fams),
        event_ids=ids,
        family_ids=ids,
        margins=grid,
        alpha=0.1,
        delta=0.05,
        min_executed_families=30,
    )
    audit = risk_control.audit_selective_risk(
        headroom=hr,
        breaks=brk,
        cost=np.zeros(n_fams),
        event_ids=ids,
        family_ids=ids,
        margin=marginal.value,
        delta=0.05,
        n_resamples=500,
        bootstrap_seed=0,
    )

    assert marginal.value == 0.0
    assert selective.value == math.inf  # refuses unsafe 40% selective risk!
    assert audit.marginal_risk == pytest.approx(16 / 200)
    assert audit.selective_risk == pytest.approx(16 / 40)
    assert audit.clopper_pearson_upper > 0.50
    assert audit.bootstrap_upper > 0.45


def test_select_selective_margin_controls_selective_risk_at_confidence_1_minus_delta():
    alpha = 0.10
    delta = 0.05
    grid = np.array([0.0, 0.5, 1.0, 1.5])
    # True family selective violation rates across the grid (non-monotone at 0.5!):
    true_rates = {0.0: 0.25, 0.5: 0.18, 1.0: 0.02, 1.5: 0.01}
    n_families = 180
    trials = 250
    false_certifications = 0
    finite_selections = 0

    for seed in range(trials):
        rng = np.random.default_rng(5000 + seed)
        # Each family has 1 event whose cheapest supported plan changes along the grid.
        hr_rows, brk_rows, cost_rows, ev_rows, fam_rows = [], [], [], [], []
        for f in range(n_families):
            # 4 candidate plans with increasing headroom and cost, matching grid steps.
            for idx, m in enumerate(grid):
                hr_rows.append(m + 0.25)
                brk_rows.append(bool(rng.random() < true_rates[float(m)]))
                cost_rows.append(float(idx))
                ev_rows.append(f)
                fam_rows.append(f)

        selected = risk_control.select_selective_margin(
            headroom=np.array(hr_rows),
            breaks=np.array(brk_rows, dtype=bool),
            cost=np.array(cost_rows),
            event_ids=np.array(ev_rows),
            family_ids=np.array(fam_rows),
            margins=grid,
            alpha=alpha,
            delta=delta,
            min_executed_families=30,
            multiple_testing="bonferroni",
        )
        if math.isfinite(selected.value):
            finite_selections += 1
            if true_rates[selected.value] > alpha:
                false_certifications += 1

    assert finite_selections > 200
    assert false_certifications / trials <= delta


def test_select_selective_margin_fixed_sequence_and_refusals():
    n_fams = 50
    rows = {
        "headroom": np.full(n_fams, 2.0),
        "breaks": np.zeros(n_fams, dtype=bool),
        "cost": np.zeros(n_fams),
        "event_ids": np.arange(n_fams),
        "family_ids": np.arange(n_fams),
    }
    fst = risk_control.select_selective_margin(
        **rows,
        margins=np.array([0.0, 0.5, 1.0]),
        alpha=0.1,
        delta=0.05,
        min_executed_families=30,
        multiple_testing="fixed_sequence",
    )
    assert fst.value == 0.0
    assert fst.multiple_testing == "fixed_sequence"

    # Event spanning two families must be refused.
    with pytest.raises(ValueError, match="two families"):
        risk_control.select_selective_margin(
            headroom=np.array([1.0, 2.0]),
            breaks=np.array([False, False]),
            cost=np.array([0.0, 1.0]),
            event_ids=np.array(["e1", "e1"]),
            family_ids=np.array(["f1", "f2"]),
            margins=np.array([0.0]),
            alpha=0.1,
            delta=0.05,
        )

    # Audit at +inf executes nothing cleanly.
    inf_audit = risk_control.audit_selective_risk(
        **rows, margin=math.inf, delta=0.05, n_resamples=100, bootstrap_seed=0
    )
    assert inf_audit.executed_events == 0
    assert math.isnan(inf_audit.selective_risk)
    assert inf_audit.clopper_pearson_upper == 1.0
