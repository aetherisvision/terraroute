"""Tests of rung 3, the boosted model, its routing, its thread cap and its gate comparison.

The frames are built in memory. Each method's rmse is piecewise constant in
two inputs, ``gradient_p50`` and ``dst_grid_kind``, and every other input is
constant. Nearest is 3 and conservative is 1.75 everywhere. Bilinear has a
step at ``g = 0.5`` whose side flips with the grid kind. On a native grid it
is 1 below the step and 2 above it, and on a conformal grid it is 2.5 below
and 1.5 above. So bilinear wins below the step on a native grid and above it
on a conformal grid, and conservative wins in the other two cells. No rule on
one input alone names the winner.

Training configs sit on odd multiples of 1/64, four configs per value, and
every config predicted in a test sits on an even one, so no predicted config
was seen in the fit. The training mean is ``(3 + 1.75 + 1.75) / 3 = 13/6``,
because the four bilinear cells hold the same number of rows and average
1.75. The farthest value from the mean is 1, at a distance of 7/6. Every tree
can give each of the six values its own leaf, so each of the 60 iterations
at learning rate 0.1 removes a tenth of what is left, and a prediction is
within ``7/6 * 0.9**60 < 0.0021`` of the truth. The tests allow 0.0021.

Every expected regret is a binary fraction worked out by hand from these
values.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from terraroute.compute_threads import (
    MAX_FIT_THREADS_ENV,
    current_openmp_threads,
    fit_thread_count,
)
from terraroute.study.baselines import additive, gradient_boosting
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.features.frame import (
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)

COURSE_MRMS = Path(__file__).resolve().parents[1] / "data" / "course_sample" / "tier_b" / "mrms"
BILINEAR = {
    ("native", False): 1.0,
    ("native", True): 2.0,
    ("conformal", False): 2.5,
    ("conformal", True): 1.5,
}
TRUTH = {
    "nearest": lambda g, kind: 3.0,
    "bilinear": lambda g, kind: BILINEAR[kind, g > 0.5],
    "conservative": lambda g, kind: 1.75,
}
METHODS = tuple(TRUTH)
KINDS = ("native", "conformal")
CONSTANT_CATEGORIES = {"variable": "rain", "semantics": "extensive", "src_grid_kind": "native"}
COPIES = 4
TRAIN_CONFIGS = [
    (f"train-{kind}-{i:02d}-{copy}", (2 * i + 1) / 64, kind)
    for kind in KINDS
    for i in range(32)
    for copy in range(COPIES)
]
BOTH_SIDES = [("low", 0.125), ("near-low", 0.4375), ("near-high", 0.5625), ("high", 0.875)]
UNSEEN = [(f"{kind}-{name}", g, kind) for kind in KINDS for name, g in BOTH_SIDES]
# Bilinear wins a, b and c, the last of them on a conformal grid, and conservative wins d.
MOSTLY_BILINEAR = [
    ("a", 0.125, "native"),
    ("b", 0.25, "native"),
    ("c", 0.875, "conformal"),
    ("d", 0.5625, "native"),
]
BILINEAR_ONLY = MOSTLY_BILINEAR[:3]
# 3,334 configs of three rows each, so the frame is past the 10,000 rows at which the
# estimator's default would switch early stopping on.
MANY_CONFIGS = [(f"many-{i:04d}", (2 * (i % 512) + 1) / 1024, KINDS[i % 2]) for i in range(3334)]
MEAN = 13.0 / 6.0
TOLERANCE = 0.0021
EXTENT = 111.195
# A limit no fit in this file asks for, so a fit that leaves the outer limit alone shows.
WIDE = 8


def _frame(configs, split="train", *, splits=None, methods=METHODS, start=0) -> LadderFrame:
    rows = [(config, g, kind, method) for config, g, kind in configs for method in methods]
    table = pd.DataFrame(rows, columns=["config_id", "gradient_p50", "dst_grid_kind", "method"])
    table.index = pd.RangeIndex(start, start + len(table))
    keys = pd.DataFrame(
        {"config_id": table["config_id"], "family": "family-" + table["config_id"], "split": split}
    )
    inputs = pd.DataFrame({column: 1.0 for column in LADDER_NUMERIC_INPUTS}, index=table.index)
    inputs["gradient_p50"] = table["gradient_p50"].astype(float)
    inputs["mask_fraction"] = 0.0
    inputs = inputs.assign(
        **CONSTANT_CATEGORIES, dst_grid_kind=table["dst_grid_kind"], method=table["method"]
    )
    rmse = pd.Series(
        [TRUTH[method](g, kind) for _, g, kind, method in rows],
        index=table.index,
        dtype=float,
        name="rmse",
    )
    outcomes = pd.DataFrame({"rmse": rmse, "mae": rmse / 2.0, "conservation_defect_rel": 0.0})
    return LadderFrame(keys, inputs, outcomes, splits or (split,))


def _with_inputs(frame: LadderFrame, **columns) -> LadderFrame:
    return LadderFrame(frame.keys, frame.inputs.assign(**columns), frame.outcomes, frame.splits)


def _with_outcomes(frame: LadderFrame, **columns) -> LadderFrame:
    return LadderFrame(frame.keys, frame.inputs, frame.outcomes.assign(**columns), frame.splits)


def _with_a_missing_value(frame: LadderFrame, column: str) -> LadderFrame:
    values = frame.inputs[column].copy()
    values.iloc[5] = None
    return _with_inputs(frame, **{column: values})


def _train_with_rmse_following_extent(step_size: float) -> LadderFrame:
    """Train rows whose extent takes four values and whose rmse rises by 0.5 per step of it.

    The four configs of one gradient value take the four steps, so the step is independent
    of every other input.
    """
    train = _frame(TRAIN_CONFIGS)
    step = pd.Series(np.arange(len(train.keys)) // len(METHODS) % COPIES, index=train.keys.index)
    return _with_outcomes(
        _with_inputs(train, extent_ns_km=EXTENT + step * step_size),
        rmse=train.outcomes["rmse"] + 0.5 * step,
    )


def _many_rows_of_noise() -> LadderFrame:
    """More than 10,000 train rows whose rmse no input explains."""
    frame = _frame(MANY_CONFIGS)
    noise = np.random.default_rng(0).normal(size=len(frame.keys))
    return _with_outcomes(frame, rmse=noise)


@pytest.fixture(scope="module")
def model() -> gradient_boosting.BoostedModel:
    return gradient_boosting.BoostedModel.fit(_frame(TRAIN_CONFIGS))


@pytest.fixture
def openmp_limits(monkeypatch):
    """The OpenMP limit in force at each fit and each predict of the estimator, in order."""
    seen = {"fit": [], "predict": []}
    estimator = gradient_boosting.HistGradientBoostingRegressor

    def recording(real, limits):
        def spy(self, *args, **kwargs):
            limits.append(current_openmp_threads())
            return real(self, *args, **kwargs)

        return spy

    for name, limits in seen.items():
        monkeypatch.setattr(estimator, name, recording(getattr(estimator, name), limits))
    monkeypatch.delenv(MAX_FIT_THREADS_ENV, raising=False)
    with threadpool_limits(limits=WIDE, user_api="openmp"):
        yield seen


def test_routing_names_the_true_best_method_on_unseen_configs_in_every_cell(model):
    unseen = _frame(UNSEEN, "validation", start=100)

    assert model.route(unseen).to_dict() == {
        "native-low": "bilinear",
        "native-near-low": "bilinear",
        "native-near-high": "conservative",
        "native-high": "conservative",
        "conformal-low": "conservative",
        "conformal-near-low": "conservative",
        "conformal-near-high": "bilinear",
        "conformal-high": "bilinear",
    }

    predicted = model.predict(unseen)
    assert predicted.name == "predicted_rmse"
    assert predicted.index.equals(unseen.inputs.index)
    assert predicted.to_numpy() == pytest.approx(unseen.outcomes["rmse"].to_numpy(), abs=TOLERANCE)


def test_routing_takes_the_lowest_prediction_among_the_rows_a_config_has(model):
    without_bilinear = _frame(UNSEEN, "validation", methods=("nearest", "conservative"))

    assert set(model.route(without_bilinear)) == {"conservative"}


@pytest.mark.parametrize("methods", [METHODS, METHODS[::-1]])
def test_tied_predictions_route_to_the_first_row_of_the_config(methods):
    train = _frame(TRAIN_CONFIGS)
    # Every leaf must hold all the rows, so no tree splits and every prediction is the mean.
    flat = gradient_boosting.BoostedModel.fit(train, min_samples_leaf=len(train.keys))
    unseen = _frame(UNSEEN, "validation", methods=methods)

    assert flat.predict(unseen).to_numpy() == pytest.approx(MEAN, abs=1e-12)
    assert set(flat.route(unseen)) == {methods[0]}


def test_the_settings_named_reach_the_fit():
    # One tree at learning rate 0.5 moves each prediction half the way from the mean to the
    # truth. The estimator holds its gradients in single precision, so the allowance is 1e-6.
    fitted = gradient_boosting.BoostedModel.fit(
        _frame(TRAIN_CONFIGS), max_iter=1, learning_rate=0.5
    )
    unseen = _frame(UNSEEN, "validation")

    halfway = (MEAN + unseen.outcomes["rmse"].to_numpy()) / 2.0
    assert fitted.predict(unseen).to_numpy() == pytest.approx(halfway, abs=1e-6)


def test_predictions_read_the_inputs_table_and_nothing_else(model):
    frame = _frame(UNSEEN, "validation")
    expected = model.predict(frame)

    moved = (-7.0 * frame.outcomes.iloc[::-1]).set_axis(frame.outcomes.index)
    no_outcomes = pd.DataFrame(index=frame.outcomes.index)
    for outcomes in (moved, no_outcomes):
        changed = LadderFrame(frame.keys, frame.inputs, outcomes, frame.splits)
        pd.testing.assert_series_equal(model.predict(changed), expected)

    leaking = _with_inputs(frame, lat_min=frame.outcomes["rmse"], rmse=frame.outcomes["rmse"])
    pd.testing.assert_series_equal(model.predict(leaking), expected)

    elsewhere = _with_inputs(frame, gradient_p50=1.0 - frame.inputs["gradient_p50"])
    assert not np.allclose(model.predict(elsewhere), expected)


def test_fit_and_comparison_follow_the_outcome_named():
    # With mae as 4 - rmse the order of the methods is reversed, so the mean is 4 - 13/6 and
    # the farthest value is still 7/6 from it.
    def reversed_mae(frame):
        return _with_outcomes(frame, mae=4.0 - frame.outcomes["rmse"])

    fitted = gradient_boosting.BoostedModel.fit(reversed_mae(_frame(TRAIN_CONFIGS)), outcome="mae")
    validation = reversed_mae(
        _frame(MOSTLY_BILINEAR, "validation", methods=("bilinear", "conservative"))
    )

    assert fitted.outcome == "mae"
    predicted = fitted.predict(validation)
    assert predicted.name == "predicted_mae"
    assert predicted.to_numpy() == pytest.approx(
        validation.outcomes["mae"].to_numpy(), abs=TOLERANCE
    )
    assert fitted.route(validation).to_dict() == {
        "a": "conservative",
        "b": "conservative",
        "c": "conservative",
        "d": "bilinear",
    }

    comparison = additive.compare_with_baseline(fitted, validation)

    # The rule names conservative for an extensive quantity and ties with always conservative.
    assert comparison.baseline == "physics_rule"
    # Conservative loses only config d, by 2.25 - 2, and 0.25 / 4 is the mean.
    assert comparison.baseline_score["mean_regret"] == 0.0625
    assert comparison.model_score["mean_regret"] == 0.0
    assert comparison.clears_gate


@pytest.mark.parametrize("split", ["validation", "calibration", "test"])
def test_fit_refuses_a_row_outside_train(split):
    loaded = ("train", split)
    frame = pool_frames(
        [_frame(TRAIN_CONFIGS, splits=loaded), _frame(UNSEEN, split, splits=loaded)]
    )

    with pytest.raises(ValueError, match=split):
        gradient_boosting.BoostedModel.fit(frame)


def test_fit_refuses_an_empty_frame():
    with pytest.raises(ValueError, match="empty"):
        gradient_boosting.BoostedModel.fit(_frame([]))


# gradient_p95 is constant on the training rows, so no tree would read it.
@pytest.mark.parametrize("column", ["gradient_p95", "dst_grid_kind", "method"])
def test_fit_refuses_a_missing_input(column):
    with pytest.raises(ValueError, match=column):
        gradient_boosting.BoostedModel.fit(_with_a_missing_value(_frame(TRAIN_CONFIGS), column))


@pytest.mark.parametrize("column", ["gradient_p50", "gradient_p95", "dst_grid_kind", "method"])
def test_predict_refuses_a_missing_input(model, column):
    with pytest.raises(ValueError, match=column):
        model.predict(_with_a_missing_value(_frame(UNSEEN, "validation"), column))


def test_predict_refuses_a_method_absent_from_the_fit():
    fitted = gradient_boosting.BoostedModel.fit(
        _frame(TRAIN_CONFIGS, methods=("bilinear", "conservative"))
    )

    with pytest.raises(ValueError, match="nearest"):
        fitted.predict(_frame(UNSEEN, "validation"))


@pytest.mark.parametrize("column", ["dst_grid_kind", "src_grid_kind", "variable"])
def test_an_unseen_level_of_another_categorical_input_gives_a_finite_prediction(model, column):
    unseen_level = _with_inputs(_frame(UNSEEN, "validation"), **{column: "elsewhere"})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predicted = model.predict(unseen_level)

    assert np.isfinite(predicted.to_numpy()).all()
    # Every method has a value between 1 and 3 in every cell.
    assert predicted.between(1.0 - TOLERANCE, 3.0 + TOLERANCE).all()


# Four float neighbours, then a relative spread just under the 1e-9 rule.
@pytest.mark.parametrize("step_size", [np.spacing(EXTENT), EXTENT * 0.9e-9 / 3])
def test_an_input_that_differs_only_in_its_last_bits_is_not_read(step_size):
    # The outcome follows the float noise, so the trees would split on it if they were given it.
    noisy = _train_with_rmse_following_extent(step_size)
    assert noisy.inputs["extent_ns_km"].nunique() == 4
    fitted = gradient_boosting.BoostedModel.fit(noisy)

    frame = _frame(UNSEEN, "validation")
    at_lowest = fitted.predict(_with_inputs(frame, extent_ns_km=EXTENT))
    for value in (EXTENT + 3 * step_size, 500.0):
        moved = fitted.predict(_with_inputs(frame, extent_ns_km=value))
        pd.testing.assert_series_equal(moved, at_lowest)

    elsewhere = _with_inputs(frame, gradient_p50=1.0 - frame.inputs["gradient_p50"])
    assert not np.allclose(fitted.predict(elsewhere), at_lowest)


def test_an_input_with_a_relative_spread_just_over_the_rule_is_read():
    step_size = EXTENT * 1.1e-9 / 3
    fitted = gradient_boosting.BoostedModel.fit(_train_with_rmse_following_extent(step_size))

    frame = _frame(UNSEEN, "validation")
    at_lowest = fitted.predict(_with_inputs(frame, extent_ns_km=EXTENT))
    at_highest = fitted.predict(_with_inputs(frame, extent_ns_km=EXTENT + 3 * step_size))

    # Three steps of 0.5 each. The 24 values fill the trees' 31 leaves, so the allowance is
    # measured (largest error 0.0071) and only has to tell 1.5 from 0.
    assert (at_highest - at_lowest).to_numpy() == pytest.approx(1.5, abs=0.02)


def test_a_fit_with_no_setting_named_uses_the_settings_of_the_gate(model):
    settings = model.model.get_params()

    assert {
        name: settings[name]
        for name in ("max_iter", "learning_rate", "min_samples_leaf", "random_state")
    } == {"max_iter": 60, "learning_rate": 0.1, "min_samples_leaf": 12, "random_state": 0}
    assert settings["early_stopping"] is False


def test_two_fits_of_the_same_frame_predict_the_same_values(model):
    again = gradient_boosting.BoostedModel.fit(_frame(TRAIN_CONFIGS))
    unseen = _frame(UNSEEN, "validation")

    pd.testing.assert_series_equal(again.predict(unseen), model.predict(unseen))


def test_a_fit_on_more_than_ten_thousand_rows_runs_every_iteration():
    noise = _many_rows_of_noise()
    assert len(noise.keys) > 10_000

    # No input explains the outcome, so early stopping would end the fit after a few trees.
    assert gradient_boosting.BoostedModel.fit(noise).model.n_iter_ == 60


def test_a_small_fit_and_predict_run_on_one_openmp_thread(openmp_limits):
    train = _frame(TRAIN_CONFIGS)
    # 768 rows are under the 2,000 a second thread asks for.
    assert len(train.keys) == 768

    fitted = gradient_boosting.BoostedModel.fit(train)
    fitted.predict(_frame(UNSEEN, "validation"))

    assert openmp_limits == {"fit": [1], "predict": [1]}
    assert fitted.threads == 1
    assert current_openmp_threads() == WIDE


def test_a_large_fit_and_predict_run_on_the_thread_count_of_their_rows(openmp_limits):
    many = _many_rows_of_noise()
    expected = fit_thread_count(len(many.keys))
    if expected < 2:
        pytest.skip("this process may run on one CPU, so no fit can ask for a second thread")
    # 10,002 rows ask for 5 threads, under the limit of 8 in force around the test.
    assert expected <= 5 < WIDE

    fitted = gradient_boosting.BoostedModel.fit(many, max_iter=5)
    fitted.predict(many)
    fitted.predict(_frame(UNSEEN, "validation"))

    assert openmp_limits == {"fit": [expected], "predict": [expected, 1]}
    assert fitted.threads == expected


def test_the_environment_cap_brings_a_large_fit_and_predict_to_one_thread(
    monkeypatch, openmp_limits
):
    monkeypatch.setenv(MAX_FIT_THREADS_ENV, "1")
    many = _many_rows_of_noise()

    fitted = gradient_boosting.BoostedModel.fit(many, max_iter=5)
    fitted.predict(many)

    assert openmp_limits == {"fit": [1], "predict": [1]}
    assert fitted.threads == 1


def test_comparison_refuses_a_train_row(model):
    loaded = ("train", "validation")
    frame = pool_frames(
        [
            _frame(MOSTLY_BILINEAR, "validation", splits=loaded),
            _frame([("stray", 0.75, "native")], "train", splits=loaded),
        ]
    )

    with pytest.raises(ValueError, match="train"):
        additive.compare_with_baseline(model, frame)


def test_comparison_reports_a_lower_mean_regret_than_always_bilinear(model):
    comparison = additive.compare_with_baseline(model, _frame(MOSTLY_BILINEAR, "validation"))

    assert comparison.baseline == "fixed_bilinear"
    # Bilinear loses only config d, by 2 - 1.75, and 0.25 / 4 is the mean.
    assert comparison.baseline_score["mean_regret"] == 0.0625
    assert comparison.model_score["mean_regret"] == 0.0
    assert comparison.model_score["zero_regret_rate"] == 1.0
    # The winners are 1, 1, 1.5 and 1.75.
    assert comparison.model_score["mean_rmse"] == 1.3125
    assert comparison.model_score["n_configs"] == 4
    assert comparison.clears_gate


def test_a_tie_with_the_baseline_does_not_clear_the_gate(model):
    comparison = additive.compare_with_baseline(model, _frame(BILINEAR_ONLY, "validation"))

    assert comparison.baseline == "fixed_bilinear"
    assert comparison.baseline_score["mean_regret"] == 0.0
    assert comparison.model_score["mean_regret"] == 0.0
    assert not comparison.clears_gate


@pytest.mark.parametrize(
    ("validation_configs", "verdict"), [(MOSTLY_BILINEAR, "yes"), (BILINEAR_ONLY, "no")]
)
def test_entry_point_states_the_gate_on_hand_frames(
    monkeypatch, capsys, validation_configs, verdict
):
    loaded = ("train", "validation")
    pooled = pool_frames(
        [
            _frame(TRAIN_CONFIGS, splits=loaded),
            _frame(validation_configs, "validation", splits=loaded),
        ]
    )
    monkeypatch.setattr(gradient_boosting, "load_ladder_frame", lambda export, **kwargs: pooled)

    assert gradient_boosting.main(["one-export"]) == 0
    lines = capsys.readouterr().out.splitlines()

    assert "baseline chosen on validation: fixed_bilinear" in lines
    assert lines[-1].startswith("rung 3 clears the gate")
    assert lines[-1].endswith(f": {verdict}")
    assert sum("gate" in line for line in lines) == 1


def test_entry_point_scores_both_splits_and_states_the_gate_on_the_course_sample(capsys):
    keys = load_ladder_frame(COURSE_MRMS, require_pairs=False).keys
    rows_per_config = keys.groupby(["split", "config_id"]).size()
    complete = (rows_per_config == 3).groupby("split").sum()
    validation_configs = keys.loc[keys["split"] == "validation", "config_id"].nunique()
    n_train = int((keys["split"] == "train").sum())
    assert 0 < complete["validation"] < validation_configs
    # Under the 2,000 rows a second thread asks for.
    assert n_train == 280

    assert gradient_boosting.main([str(COURSE_MRMS), "--labels-only"]) == 0
    lines = capsys.readouterr().out.splitlines()

    assert "baseline chosen on validation: fixed_bilinear" in lines
    scored = {tuple(tokens[:2]): tokens[2:] for tokens in map(str.split, lines) if len(tokens) > 3}
    assert int(scored["train", "gradient_boosting"][0]) == complete["train"]
    assert int(scored["validation", "gradient_boosting"][0]) == complete["validation"]
    assert int(scored["validation", "fixed_bilinear"][0]) == complete["validation"]
    fit_time = r"fit time on 280 train rows: \d+\.\d{3} s on 1 OpenMP thread\(s\)"
    assert sum(bool(re.fullmatch(fit_time, line)) for line in lines) == 1

    # The columns after the candidate are n_configs and mean_regret, as in the rung 1 table.
    model_regret = float(scored["validation", "gradient_boosting"][1])
    baseline_regret = float(scored["validation", "fixed_bilinear"][1])
    verdict = "yes" if model_regret < baseline_regret else "no"
    assert lines[-1].startswith("rung 3 clears the gate")
    assert lines[-1].endswith(f": {verdict}")


def test_enforce_monotonic_quantiles_eliminates_crossings_and_clips_negative():
    raw = np.array([[2.0, 1.0, 1.5], [-0.4, 0.2, 0.1]])

    fixed = gradient_boosting.enforce_monotonic_quantiles(raw, non_negative=True)

    np.testing.assert_allclose(fixed, [[1.0, 1.5, 2.0], [0.0, 0.1, 0.2]])


def test_quantile_boosted_model_predicts_monotonic_q10_q50_q90_on_noisy_data():
    train = _frame(TRAIN_CONFIGS)
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.35 * (0.5 + train.inputs["gradient_p50"].to_numpy()))
    noisy_train = _with_outcomes(
        train, rmse=np.clip(train.outcomes["rmse"].to_numpy() + noise, 0.05, None)
    )

    qmodel = gradient_boosting.QuantileBoostedModel.fit(noisy_train, max_iter=40)
    unseen = _frame(UNSEEN, "validation")
    qpred = qmodel.predict_quantiles(unseen)

    assert list(qpred.columns) == ["q10", "q50", "q90"]
    assert qpred.index.equals(unseen.inputs.index)
    assert (qpred["q10"] >= 0.0).all()
    assert (qpred["q10"] <= qpred["q50"]).all()
    assert (qpred["q50"] <= qpred["q90"]).all()
    assert (qpred["q90"] - qpred["q10"] > 0.1).all()
    pd.testing.assert_series_equal(
        qmodel.predict(unseen), qpred["q50"].rename("predicted_rmse")
    )


def test_quantile_boosted_model_respects_conservation_and_vector_rotation_priors():
    # On flux_extensive rows, bilinear has lower raw RMSE (1.0 vs 1.75) on native-low,
    # but conservation priors restrict routing to conservative.
    qmodel = gradient_boosting.QuantileBoostedModel.fit(_frame(TRAIN_CONFIGS), max_iter=40)
    unseen = _frame(UNSEEN, "validation")

    with_priors = qmodel.route(unseen, use_physics_priors=True)
    without_priors = qmodel.route(unseen, use_physics_priors=False)

    assert set(with_priors) == {"conservative"}
    assert "bilinear" in set(without_priors)

    # Vector configs with grid_relative winds must select rotated_bilinear over unrotated bilinear.
    vec_train = _frame(TRAIN_CONFIGS[:64], methods=("bilinear", "conservative"))
    vec_train = _with_inputs(
        vec_train,
        semantics="vector",
        vector_frame="grid_relative",
        method=vec_train.inputs["method"].replace({"conservative": "rotated_bilinear"}),
    )
    vec_train = _with_outcomes(
        vec_train,
        rmse=np.where(vec_train.inputs["method"] == "bilinear", 0.5, 1.25),
    )
    vec_val = _frame(UNSEEN[:4], "validation", methods=("bilinear", "conservative"))
    vec_val = _with_inputs(
        vec_val,
        semantics="vector",
        vector_frame="grid_relative",
        method=vec_val.inputs["method"].replace({"conservative": "rotated_bilinear"}),
    )
    vec_val = _with_outcomes(
        vec_val,
        rmse=np.where(vec_val.inputs["method"] == "bilinear", 0.5, 1.25),
    )

    vec_model = gradient_boosting.QuantileBoostedModel.fit(vec_train, max_iter=30)
    assert set(vec_model.route(vec_val, use_physics_priors=True)) == {"rotated_bilinear"}
    assert set(vec_model.route(vec_val, use_physics_priors=False)) == {"bilinear"}


def test_quantile_boosted_model_supports_schema_08_inputs_and_constrained_gate():
    train = _frame(TRAIN_CONFIGS)
    train_08 = _with_inputs(
        train,
        semantics="flux_extensive",
        scale_src=2.0 + train.inputs["gradient_p50"],
        operation_direction="coarsening",
        src_crs="EPSG:4326",
        dst_crs="EPSG:5070",
        src_datum="WGS84",
        dst_datum="WGS84",
    )
    val = _frame(MOSTLY_BILINEAR, "validation")
    val_08 = _with_inputs(
        val,
        semantics="flux_extensive",
        scale_src=2.0 + val.inputs["gradient_p50"],
        operation_direction="coarsening",
        src_crs="EPSG:4326",
        dst_crs="EPSG:5070",
        src_datum="WGS84",
        dst_datum="WGS84",
    )

    qmodel = gradient_boosting.QuantileBoostedModel.fit(train_08, max_iter=30)
    assert "scale_src" in qmodel.numeric
    assert "src_crs" in qmodel.categories

    comparison = additive.compare_with_constrained_baseline(qmodel, val_08)
    assert comparison.baseline == "physics_rule"
    assert comparison.model_score["infeasible_choice_rate"] == 0.0
    assert comparison.model_score["mean_regret"] == 0.0
