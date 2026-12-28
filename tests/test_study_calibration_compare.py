"""Tests of the comparison of the three scores on validation rows and of the rule that picks one.

The hand tables hold what each score reads, so no model is fitted for them.
In the planted table the error is ``exp(centre + z)`` with a centre per
config that spans six units of log error, the fitted quantile is the centre,
and the point prediction is zero with a spread of one. CQR then scales its
bound with the config and the two residual scores cannot.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terraroute.study.baselines.gradient_boosting import BoostedModel
from terraroute.study.calibration import compare
from terraroute.study.features.frame import LadderFrame, load_ladder_frame

COURSE_MRMS = Path(__file__).resolve().parents[1] / "data" / "course_sample" / "tier_b" / "mrms"
COVERAGE = 0.9
EPSILON = 1e-8
ROWS_PER_CONFIG = 3


def _planted(configs: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centre = np.repeat(rng.uniform(-6.0, 0.0, configs), ROWS_PER_CONFIG)
    return pd.DataFrame(
        {
            "config": np.repeat(np.arange(configs), ROWS_PER_CONFIG),
            "half": np.repeat(np.arange(configs) % 2, ROWS_PER_CONFIG),
            "error": np.exp(centre + rng.normal(size=len(centre))),
            "quantile": centre,
            "prediction": 0.0,
            "spread": 1.0,
        }
    )


def _summary(coverage: list[float], median: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"coverage": coverage, "median_width": median}, index=list(compare.SCORES))


def test_every_score_covers_about_the_nominal_share_of_planted_configs():
    summary = compare.compare_scores(_planted(4000), coverage=COVERAGE, epsilon=EPSILON)

    band = 4 * math.sqrt(COVERAGE * (1 - COVERAGE) * (1 / 2000 + 1 / 4000))
    assert summary["configs"].tolist() == [4000] * 3
    assert summary["coverage"].to_numpy() == pytest.approx(COVERAGE, abs=band)


def test_cqr_is_the_narrowest_and_the_choice_where_the_error_scales_with_the_config():
    summary = compare.compare_scores(_planted(4000), coverage=COVERAGE, epsilon=EPSILON)

    assert summary["median_width"].idxmin() == "cqr"
    assert summary.loc["cqr", "median_width"] < summary.loc["constant_radius", "median_width"] / 3
    assert compare.choose(summary, coverage=summary["coverage"].min()) == "cqr"


def test_each_half_is_scored_with_bounds_calibrated_on_the_other_half():
    table = _planted(400)
    # Half 1 has errors a hundred times larger, so bounds from half 0 miss it.
    table.loc[table["half"] == 1, "error"] *= 100.0
    halves = [table[table["half"] == half] for half in (0, 1)]

    summary = compare.compare_scores(table, coverage=COVERAGE, epsilon=EPSILON)
    from_zero, _ = compare.score_fold(halves[0], halves[1], coverage=COVERAGE, epsilon=EPSILON)
    from_one, _ = compare.score_fold(halves[1], halves[0], coverage=COVERAGE, epsilon=EPSILON)
    bounds = pd.concat([from_zero, from_one]).loc[table.index]

    # Bounds from the small half miss most of the large half. Those from the large half
    # cover all of the small one. So about half of the configs are covered.
    assert (from_zero.median() < from_one.median() / 50).all()
    assert (
        summary["median_width"].to_dict() == bounds.quantile(0.5, interpolation="higher").to_dict()
    )
    assert (summary["coverage"] >= 0.5).all()
    assert (summary["coverage"] < 0.7).all()


def test_a_row_at_the_calibrated_value_is_inside_its_bound():
    table = _planted(400)
    half = table[table["half"] == 0]

    # Rank ceil(201 * 0.995) is 200 of 200 configs, so the calibrated value is the largest score.
    bounds, inside = compare.score_fold(half, half, coverage=0.995, epsilon=EPSILON)

    assert np.isfinite(bounds).all(axis=None)
    assert inside.all(axis=None)


def test_an_error_below_the_prediction_is_inside_the_upper_end():
    table = _planted(400).assign(prediction=1e6)
    halves = [table[table["half"] == half] for half in (0, 1)]
    scored = halves[1].assign(prediction=1e9)

    _, inside = compare.score_fold(halves[0], scored, coverage=COVERAGE, epsilon=EPSILON)

    # Every scored error is far below its prediction, by more than any calibrated radius.
    assert inside[["locally_weighted", "constant_radius"]].all(axis=None)


def test_a_config_is_covered_only_when_every_one_of_its_rows_is():
    table = pd.DataFrame(
        {
            "config": np.repeat(np.arange(40), 2),
            "half": np.repeat(np.arange(40) % 2, 2),
            "error": 1.0,
            "quantile": 0.0,
            "prediction": 0.0,
            "spread": 1.0,
        }
    )
    full = compare.compare_scores(table, coverage=0.5, epsilon=EPSILON)
    # One row of one config far above every bound.
    table.loc[0, "error"] = 1e6
    one_out = compare.compare_scores(table, coverage=0.5, epsilon=EPSILON)

    assert full["coverage"].tolist() == [1.0] * 3
    assert one_out["coverage"].tolist() == pytest.approx([39 / 40] * 3)


def test_too_few_configs_in_a_half_give_infinite_widths_that_are_kept():
    summary = compare.compare_scores(_planted(16), coverage=COVERAGE, epsilon=EPSILON)

    assert (summary[["median_width", "p90_width"]] == math.inf).all(axis=None)
    assert summary["coverage"].tolist() == [1.0] * 3


def test_an_empty_half_is_refused():
    table = _planted(40).assign(half=0)
    with pytest.raises(ValueError, match="half"):
        compare.compare_scores(table, coverage=COVERAGE, epsilon=EPSILON)


@pytest.mark.parametrize(
    ("coverage", "median", "chosen"),
    [
        pytest.param([0.95, 0.92, 0.91], [3.0, 2.0, 1.0], "constant_radius", id="narrowest"),
        pytest.param([0.95, 0.92, 0.89], [3.0, 2.0, 1.0], "locally_weighted", id="eligible-only"),
        pytest.param([0.90, 0.92, 0.95], [2.0, 2.0, 2.0], "cqr", id="tie-on-width"),
        pytest.param([0.80, 0.92, 0.91], [1.0, 2.0, 2.0], "locally_weighted", id="tie-in-order"),
        pytest.param([0.70, 0.85, 0.80], [1.0, 2.0, 3.0], "locally_weighted", id="none-eligible"),
        pytest.param([0.85, 0.85, 0.80], [9.0, 2.0, 3.0], "cqr", id="none-eligible-tie"),
        pytest.param([0.90, 0.95, 0.95], [math.inf, 2.0, 3.0], "locally_weighted", id="infinite"),
    ],
)
def test_the_rule_picks_the_narrowest_eligible_score_and_ties_go_in_order(coverage, median, chosen):
    assert compare.choose(_summary(coverage, median), coverage=0.9) == chosen


def test_the_half_of_a_family_is_fixed_by_its_name():
    names = [f"mrms-window-{i}-MAM-2024" for i in range(200)]
    halves = [compare.family_half(name) for name in names]

    assert halves == [compare.family_half(name) for name in names]
    assert set(halves) == {0, 1}
    assert 70 < sum(halves) < 130
    assert compare.family_half("mrms-missouri-MAM-2024") == 1


def test_the_score_table_holds_validation_rows_and_fits_on_train_rows_only():
    pooled = load_ladder_frame(COURSE_MRMS, require_pairs=False)
    validation = pooled.rows("validation")

    table = compare.score_table(pooled, alpha=0.1)

    assert len(table) == len(validation.keys)
    assert table["config"].tolist() == validation.keys["config_id"].tolist()
    assert table["error"].tolist() == validation.outcomes["rmse"].tolist()
    assert table["half"].tolist() == validation.keys["family"].map(compare.family_half).tolist()

    train = pooled.rows("train")
    point = BoostedModel.fit(train)
    residual = (train.outcomes["rmse"] - point.predict(train)).abs()
    with_residual = LadderFrame(
        train.keys, train.inputs, train.outcomes.assign(abs_residual=residual), train.splits
    )
    spread = BoostedModel.fit(with_residual, outcome="abs_residual").predict(validation)
    assert table["prediction"].tolist() == point.predict(validation).tolist()
    assert table["spread"].tolist() == np.maximum(spread, 1e-8).tolist()
    assert (spread < 1e-8).any()
    assert np.isfinite(table[["quantile", "prediction", "spread"]]).all(axis=None)
    assert table.groupby("config")["half"].nunique().eq(1).all()


def test_the_entry_point_prints_the_three_scores_and_one_choice_on_the_course_sample(capsys):
    assert compare.main([str(COURSE_MRMS), "--labels-only", "--alpha", "0.5"]) == 0
    lines = capsys.readouterr().out.splitlines()

    scored = {
        line.split()[0]: line.split()[1:] for line in lines if line.split()[0] in compare.SCORES
    }
    validation = load_ladder_frame(COURSE_MRMS, require_pairs=False).rows("validation")
    assert list(scored) == list(compare.SCORES)
    assert {int(values[0]) for values in scored.values()} == {
        validation.keys["config_id"].nunique()
    }
    chosen = [line for line in lines if line.startswith("score chosen at coverage 0.50: ")]
    assert len(chosen) == 1
    assert chosen[0].rsplit(" ", 1)[1] in compare.SCORES


def test_the_entry_point_requires_alpha():
    with pytest.raises(SystemExit):
        compare.main([str(COURSE_MRMS), "--labels-only"])


def test_pinball_loss_and_winkler_score_are_affine_equivalent_and_handle_infinity():
    errors = np.array([0.5, 2.0, 1.0])
    bounds = np.array([1.0, 1.0, math.inf])
    alpha = 0.1

    pinball = compare.pinball_loss(errors, bounds, alpha)
    winkler = compare.winkler_score(errors, bounds, alpha)

    assert pinball[:2] == pytest.approx([0.1 * 0.5, 0.9 * 1.0])
    assert winkler[:2] == pytest.approx([1.0, 1.0 + 1.0 / 0.1])
    assert winkler[:2] == pytest.approx(pinball[:2] / alpha + errors[:2])
    assert math.isinf(pinball[2]) and pinball[2] > 0
    assert math.isinf(winkler[2]) and winkler[2] > 0


def test_proper_score_selection_replaces_brittle_ninety_percent_validation_cliff():
    # CQR has 0.896 validation coverage (0.4% shy of 0.90) with tight bounds and best Winkler;
    # locally_weighted has 0.901 coverage with 3x worse width and much worse Winkler score.
    summary = pd.DataFrame(
        {
            "coverage": [0.896, 0.901, 0.905],
            "median_width": [0.12, 0.36, 0.50],
            "pinball_loss": [0.015, 0.042, 0.060],
            "winkler_score": [0.18, 0.45, 0.63],
        },
        index=list(compare.SCORES),
    )

    assert compare.choose(summary, coverage=0.90) == "cqr"
    assert compare.choose(summary, method="pinball") == "cqr"
    assert compare.choose(summary, method="winkler") == "cqr"
    # Legacy cliff would have rejected CQR over 0.4% sampling noise.
    assert compare.choose(summary, coverage=0.90, method="cliff") == "locally_weighted"


def test_score_fold_uses_strictly_one_sided_signed_residuals_not_unsigned_abs():
    rng = np.random.default_rng(13)
    n_cfg = 60
    errors = rng.uniform(0.1, 1.0, size=n_cfg)
    # Half of calibration rows wildly over-predicted; signed excess stays small.
    predictions = np.where(np.arange(n_cfg) % 2 == 0, errors + 100.0, errors - 0.1)
    cal = pd.DataFrame(
        {
            "config": np.arange(n_cfg),
            "half": 0,
            "error": errors,
            "quantile": np.log(errors + EPSILON),
            "prediction": predictions,
            "spread": 1.0,
        }
    )
    scored = cal.assign(config=np.arange(n_cfg, 2 * n_cfg), half=1, prediction=0.5)

    bounds, _ = compare.score_fold(cal, scored, coverage=0.9, epsilon=EPSILON)

    # Under unsigned abs, constant_radius / locally_weighted bounds would exceed 100.0!
    assert bounds["constant_radius"].median() < 2.0
    assert bounds["locally_weighted"].median() < 2.0


def test_compare_scores_reports_both_marginal_and_selective_risk_with_tolerance():
    table = _planted(400, seed=5)
    table["family"] = table["config"]
    summary = compare.compare_scores(table, coverage=COVERAGE, epsilon=EPSILON, tolerance=0.5)

    for col in (
        "pinball_loss",
        "winkler_score",
        "execution_rate",
        "marginal_risk",
        "selective_risk",
        "family_selective_risk",
        "clopper_pearson_upper",
    ):
        assert col in summary.columns
    assert (summary["marginal_risk"] <= summary["selective_risk"].fillna(1.0) + 1e-12).all()
    assert (summary["execution_rate"] >= 0.0).all() and (summary["execution_rate"] <= 1.0).all()


def test_score_table_supports_wave1_nrmse_outcome():
    pooled = load_ladder_frame(COURSE_MRMS, require_pairs=False)
    nrmse_pooled = LadderFrame(
        pooled.keys,
        pooled.inputs,
        pooled.outcomes.assign(nrmse=pooled.outcomes["rmse"] / 2.0),
        pooled.splits,
    )
    table = compare.score_table(nrmse_pooled, alpha=0.1, outcome="nrmse")
    summary = compare.compare_scores(table, coverage=0.9, epsilon=1e-8)

    assert len(table) == len(pooled.rows("validation").keys)
    assert np.isfinite(summary["winkler_score"]).any()
    assert compare.choose(summary, coverage=0.9) in compare.SCORES
