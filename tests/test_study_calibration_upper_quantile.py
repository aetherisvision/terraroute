"""Tests of the upper quantile of the log error, its level, its settings and its refusals.

The planted frames have two cells, set by ``gradient_p50``, and every other
input constant. In cell ``c`` the rmse is ``exp(CENTRE[c] + SCALE[c] * z)``
with ``z`` standard normal, so the true ``1 - alpha`` quantile of the log
error is ``CENTRE[c] + SCALE[c] * z_alpha`` up to epsilon, and a fresh row
falls at or below it with probability ``1 - alpha``.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from terraroute.compute_threads import current_openmp_threads, fit_thread_count
from terraroute.study.baselines.gradient_boosting import BoostedModel
from terraroute.study.calibration import upper_quantile
from terraroute.study.features.frame import (
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)

UpperQuantile = upper_quantile.UpperQuantile

COURSE_MRMS = Path(__file__).resolve().parents[1] / "data" / "course_sample" / "tier_b" / "mrms"
ALPHA = 0.1
CENTRE = {0.25: -3.0, 0.75: 0.0}
SCALE = {0.25: 0.5, 0.75: 1.5}
METHODS = ("nearest", "bilinear", "conservative")
CATEGORIES = {
    "variable": "rain",
    "semantics": "extensive",
    "src_grid_kind": "native",
    "dst_grid_kind": "native",
}
TRAIN_CONFIGS = 2000
FRESH_CONFIGS = 4000
FRESH_ROWS_PER_CELL = FRESH_CONFIGS * len(METHODS) // len(CENTRE)
SIGMAS = 4
# An outer OpenMP limit above any count the cap gives these fits.
WIDE = 8
# The fit's own error on 6,000 train rows per cell is allowed as much as the fresh sample's.
LEVEL_BAND = 2 * SIGMAS * math.sqrt(ALPHA * (1 - ALPHA) / FRESH_ROWS_PER_CELL)


def _planted(configs: int, seed: int, split: str = "train") -> LadderFrame:
    rng = np.random.default_rng(seed)
    cell = np.repeat(np.tile(list(CENTRE), configs // 2), len(METHODS))
    config = np.repeat([f"{split}-{seed}-{i:05d}" for i in range(configs)], len(METHODS))
    keys = pd.DataFrame({"config_id": config, "family": config, "split": split})
    inputs = pd.DataFrame({column: 1.0 for column in LADDER_NUMERIC_INPUTS}, index=keys.index)
    inputs["gradient_p50"] = cell
    inputs = inputs.assign(**CATEGORIES, method=np.tile(METHODS, configs))
    centre = pd.Series(cell).map(CENTRE).to_numpy()
    scale = pd.Series(cell).map(SCALE).to_numpy()
    rmse = np.exp(centre + scale * rng.normal(size=len(keys)))
    outcomes = pd.DataFrame({"rmse": rmse, "conservation_defect_rel": rmse / 10.0})
    return LadderFrame(keys, inputs, outcomes, (split,))


def _with(frame: LadderFrame, table: str, **columns) -> LadderFrame:
    tables = {name: getattr(frame, name) for name in ("keys", "inputs", "outcomes")}
    tables[table] = tables[table].assign(**columns)
    return LadderFrame(**tables, splits=frame.splits)


@pytest.fixture(scope="module")
def train() -> LadderFrame:
    return _planted(TRAIN_CONFIGS, seed=0)


@pytest.fixture(scope="module")
def model(train) -> UpperQuantile:
    return UpperQuantile.fit(train, outcome="rmse", alpha=ALPHA)


def test_fresh_rows_fall_at_or_below_the_fitted_quantile_at_its_level_in_each_cell(model):
    fresh = _planted(FRESH_CONFIGS, seed=1)
    log_rmse = upper_quantile.log_error(fresh.outcomes["rmse"], model.epsilon)
    below = pd.Series(log_rmse <= model.predict(fresh).to_numpy())

    level = below.groupby(fresh.inputs["gradient_p50"].to_numpy()).mean()

    assert level.to_numpy() == pytest.approx(1 - ALPHA, abs=LEVEL_BAND)


def test_the_fitted_quantile_is_near_the_planted_one_in_each_cell(model):
    fresh = _planted(2, seed=2)
    z_alpha = NormalDist().inv_cdf(1 - ALPHA)
    planted = [CENTRE[g] + SCALE[g] * z_alpha for g in fresh.inputs["gradient_p50"]]

    assert model.predict(fresh).to_numpy() == pytest.approx(planted, abs=0.15)


def test_a_smaller_alpha_gives_a_higher_quantile_at_every_row(train, model):
    stricter = UpperQuantile.fit(train, outcome="rmse", alpha=0.02)
    fresh = _planted(2, seed=2)

    assert (stricter.predict(fresh) > model.predict(fresh)).all()


def test_the_settings_are_those_of_rung_3_apart_from_the_loss(train, model):
    rung_3 = BoostedModel.fit(train)
    ours, theirs = model.model.get_params(), rung_3.model.get_params()

    differing = {name for name in ours if ours[name] != theirs[name]}

    assert differing == {"loss", "quantile"}
    assert ours["loss"] == "quantile"
    assert ours["quantile"] == pytest.approx(1 - ALPHA)
    assert (model.numeric, model.categories) == (rung_3.numeric, rung_3.categories)


def test_predictions_read_the_inputs_table_and_nothing_else(model):
    fresh = _planted(20, seed=3)
    other = _with(_with(fresh, "outcomes", rmse=0.0), "keys", config_id="x", family="y")

    pd.testing.assert_series_equal(model.predict(other), model.predict(fresh))


def test_the_fit_follows_the_outcome_named(train, model):
    defect = UpperQuantile.fit(train, outcome="conservation_defect_rel", alpha=ALPHA)
    fresh = _planted(2, seed=2)

    shift = model.predict(fresh) - defect.predict(fresh)

    assert defect.epsilon == upper_quantile.EPSILON["conservation_defect_rel"]
    assert shift.to_numpy() == pytest.approx(math.log(10.0), abs=0.05)


def test_the_fit_and_the_prediction_run_under_the_thread_cap(train, monkeypatch):
    seen = []

    def recording(real):
        def spy(self, *args, **kwargs):
            seen.append(current_openmp_threads())
            return real(self, *args, **kwargs)

        return spy

    estimator = HistGradientBoostingRegressor
    monkeypatch.setattr(estimator, "fit", recording(estimator.fit))
    monkeypatch.setattr(estimator, "predict", recording(estimator.predict))

    with threadpool_limits(limits=WIDE, user_api="openmp"):
        capped = fit_thread_count(len(train.keys))
        fitted = UpperQuantile.fit(train, outcome="rmse", alpha=ALPHA)
        fitted.predict(train)

    assert capped < WIDE
    assert seen == [capped, capped]
    assert fitted.threads == capped


def test_epsilon_is_the_measured_floor_of_each_outcome():
    assert dict(upper_quantile.EPSILON) == {"rmse": 1e-8, "conservation_defect_rel": 1e-12}


def test_alpha_and_the_outcome_have_no_default():
    parameters = inspect.signature(UpperQuantile.fit).parameters

    assert parameters["alpha"].default is inspect.Parameter.empty
    assert parameters["outcome"].default is inspect.Parameter.empty


def test_the_log_error_adds_epsilon_before_the_logarithm():
    assert upper_quantile.log_error(np.array([0.0, 1.0]), 1e-8) == pytest.approx(
        [math.log(1e-8), math.log(1.0 + 1e-8)]
    )


@pytest.mark.parametrize("value", [-1e-12, np.nan, np.inf])
def test_the_log_error_refuses_a_negative_or_non_finite_error(value):
    with pytest.raises(ValueError, match="errors"):
        upper_quantile.log_error(np.array([1.0, value]), 1e-8)


@pytest.mark.parametrize("epsilon", [0.0, -1e-8, np.nan, np.inf])
def test_the_log_error_refuses_an_epsilon_that_is_not_positive_and_finite(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        upper_quantile.log_error(np.array([1.0]), epsilon)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_fit_refuses_an_alpha_outside_zero_to_one(train, alpha):
    with pytest.raises(ValueError, match="alpha"):
        UpperQuantile.fit(train, outcome="rmse", alpha=alpha)


def test_fit_refuses_an_outcome_without_an_epsilon(train):
    with pytest.raises(ValueError, match="epsilon"):
        UpperQuantile.fit(train, outcome="mae", alpha=ALPHA)


def test_fit_refuses_a_negative_error(train):
    rmse = train.outcomes["rmse"].copy()
    rmse.iloc[7] = -0.5
    with pytest.raises(ValueError, match="errors"):
        UpperQuantile.fit(_with(train, "outcomes", rmse=rmse), outcome="rmse", alpha=ALPHA)


@pytest.mark.parametrize("split", ["validation", "calibration", "test"])
def test_fit_refuses_a_row_outside_train(split):
    with pytest.raises(ValueError, match="train rows only"):
        UpperQuantile.fit(_planted(20, seed=4, split=split), outcome="rmse", alpha=ALPHA)


def test_fit_refuses_an_empty_frame(train):
    none = train.keys["split"] == "none"
    empty = LadderFrame(train.keys[none], train.inputs[none], train.outcomes[none], ("train",))
    with pytest.raises(ValueError, match="empty"):
        UpperQuantile.fit(empty, outcome="rmse", alpha=ALPHA)


def test_fit_and_predict_refuse_a_missing_input(train, model):
    values = train.inputs["gradient_p50"].copy()
    values.iloc[5] = None
    holed = _with(train, "inputs", gradient_p50=values)

    with pytest.raises(ValueError, match="missing"):
        UpperQuantile.fit(holed, outcome="rmse", alpha=ALPHA)
    with pytest.raises(ValueError, match="missing"):
        model.predict(holed)


def test_predict_refuses_a_method_absent_from_the_fit(model):
    fresh = _planted(2, seed=2)
    with pytest.raises(ValueError, match="patch"):
        model.predict(_with(fresh, "inputs", method="patch"))


def test_the_course_sample_gives_a_finite_quantile_on_every_validation_row():
    frame = load_ladder_frame(COURSE_MRMS, require_pairs=False)
    fitted = UpperQuantile.fit(frame.rows("train"), outcome="rmse", alpha=ALPHA)

    quantiles = fitted.predict(frame.rows("validation"))

    assert len(quantiles) == len(frame.rows("validation").keys) > 0
    assert np.isfinite(quantiles).all()


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        ("rmse", 1e-8),
        ("nrmse", 1e-8),
        ("conservation_defect_rel", 1e-12),
        ("vector_rmse", 1e-8),
        ("vector_nrmse", 1e-8),
        ("speed_bias", 1e-8),
        ("vorticity_rmse", 1e-12),
        ("vector_curl_rmse", 1e-12),
        ("divergence_rmse", 1e-12),
        ("vector_divergence_rmse", 1e-12),
        ("bound_violation", 1e-12),
    ],
)
def test_wave1_outcome_epsilons_resolve_per_outcome_floors(outcome, expected):
    assert upper_quantile.resolve_epsilon(outcome) == expected
    assert upper_quantile.OUTCOME_EPSILON[outcome] == expected


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("mm/h", 1e-8),
        ("m/s", 1e-8),
        ("W/m^2", 1e-6),
        ("K", 1e-6),
        ("s^-1", 1e-12),
        ("dimensionless", 1e-8),
    ],
)
def test_resolve_epsilon_supports_physical_unit_floors_and_precedence(unit, expected):
    assert upper_quantile.resolve_epsilon("rmse", unit=unit) == expected
    assert upper_quantile.resolve_epsilon("rmse", epsilons={"rmse": 5e-7}, unit=unit) == 5e-7
    assert (
        upper_quantile.resolve_epsilon("rmse", epsilon=2e-9, epsilons={"rmse": 5e-7}, unit=unit)
        == 2e-9
    )


def test_resolve_epsilon_refuses_unknown_unit_or_invalid_override():
    with pytest.raises(ValueError, match="unit"):
        upper_quantile.resolve_epsilon("rmse", unit="furlongs/fortnight")
    with pytest.raises(ValueError, match="epsilon"):
        upper_quantile.resolve_epsilon("nrmse", epsilon=0.0)
    with pytest.raises(ValueError, match="epsilon"):
        upper_quantile.resolve_epsilon("nrmse", epsilon=True)


def test_fit_supports_wave1_nrmse_vector_and_multi_unit_scales(train):
    multi = _with(
        train,
        "outcomes",
        nrmse=train.outcomes["rmse"] / 2.0,
        vector_rmse=train.outcomes["rmse"] * 3.0,
        speed_bias=train.outcomes["rmse"] * 0.5,
        vorticity_rmse=train.outcomes["rmse"] * 1e-5,
        divergence_rmse=train.outcomes["rmse"] * 1e-5,
    )
    fresh = _planted(4, seed=9)
    nrmse_fit = UpperQuantile.fit(multi, outcome="nrmse", alpha=ALPHA)
    vort_fit = UpperQuantile.fit(multi, outcome="vorticity_rmse", alpha=ALPHA)
    radiance_fit = UpperQuantile.fit(multi, outcome="rmse", alpha=ALPHA, unit="W/m^2")
    sst_fit = UpperQuantile.fit(multi, outcome="rmse", alpha=ALPHA, unit="K")

    assert nrmse_fit.epsilon == 1e-8
    assert vort_fit.epsilon == 1e-12
    assert radiance_fit.epsilon == 1e-6
    assert sst_fit.epsilon == 1e-6
    assert np.isfinite(nrmse_fit.predict(fresh)).all()
    assert np.isfinite(vort_fit.predict(fresh)).all()
    assert (nrmse_fit.predict(fresh) - vort_fit.predict(fresh)).to_numpy() == pytest.approx(
        math.log(0.5 / 1e-5), abs=0.15
    )


def test_fit_refuses_missing_outcome_column_even_when_epsilon_is_known(train):
    with pytest.raises(ValueError, match="nrmse"):
        UpperQuantile.fit(train, outcome="nrmse", alpha=ALPHA)
