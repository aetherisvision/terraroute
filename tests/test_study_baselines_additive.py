"""Tests of rung 2, the additive model, its routing and its gate comparison.

The frames are built in memory. Each method's rmse is an exact function of
one input, ``gradient_p50``, and every other input is constant. Nearest is
3 everywhere, bilinear is ``1 + 2 g**2`` and conservative is ``2 - 2 g**2``,
so bilinear wins below ``g = 0.5`` and conservative wins above it. A straight
line fitted to each curve would cross near 0.42, so the configs at 0.4375
are routed correctly only by a model that bends. Training configs sit on odd
multiples of 1/64 and every config predicted in a test sits on an even one,
so no predicted config was seen in the fit. Every expected regret is a binary
fraction worked out by hand from the two curves.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terraroute.study.baselines import additive
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.features.frame import (
    LADDER_NUMERIC_INPUTS,
    LadderFrame,
    load_ladder_frame,
)

COURSE_MRMS = Path(__file__).resolve().parents[1] / "data" / "course_sample" / "tier_b" / "mrms"
TRUTH = {
    "nearest": lambda g: 3.0,
    "bilinear": lambda g: 1.0 + 2.0 * g * g,
    "conservative": lambda g: 2.0 - 2.0 * g * g,
}
METHODS = tuple(TRUTH)
CONSTANT_CATEGORIES = {
    "variable": "rain",
    "semantics": "extensive",
    "src_grid_kind": "native",
    "dst_grid_kind": "native",
}
TRAIN_CONFIGS = [(f"train-{i:02d}", (2 * i + 1) / 64) for i in range(32)]
# Bilinear wins the first two and conservative wins the last two.
BOTH_SIDES = [("low", 0.125), ("near-low", 0.4375), ("near-high", 0.5625), ("high", 0.875)]
# Bilinear wins three of four, so always bilinear is the best fixed method.
MOSTLY_BILINEAR = [("a", 0.125), ("b", 0.25), ("c", 0.4375), ("d", 0.5625)]
BILINEAR_ONLY = [("a", 0.125), ("b", 0.25), ("c", 0.4375)]
EXTENT = 111.195


def _frame(configs, split="train", *, splits=None, methods=METHODS, start=0) -> LadderFrame:
    rows = [(config, g, method) for config, g in configs for method in methods]
    table = pd.DataFrame(rows, columns=["config_id", "gradient_p50", "method"])
    table.index = pd.RangeIndex(start, start + len(table))
    keys = pd.DataFrame(
        {"config_id": table["config_id"], "family": "family-" + table["config_id"], "split": split}
    )
    inputs = pd.DataFrame({column: 1.0 for column in LADDER_NUMERIC_INPUTS}, index=table.index)
    inputs["gradient_p50"] = table["gradient_p50"].astype(float)
    inputs["mask_fraction"] = 0.0
    inputs = inputs.assign(**CONSTANT_CATEGORIES, method=table["method"])
    rmse = pd.Series(
        [TRUTH[method](g) for _, g, method in rows], index=table.index, dtype=float, name="rmse"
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
    """Train rows whose extent takes four values and whose rmse rises by 0.5 per step of it."""
    train = _frame(TRAIN_CONFIGS)
    step = pd.Series(np.arange(len(train.keys)) // len(METHODS) % 4, index=train.keys.index)
    return _with_outcomes(
        _with_inputs(train, extent_ns_km=EXTENT + step * step_size),
        rmse=train.outcomes["rmse"] + 0.5 * step,
    )


@pytest.fixture(scope="module")
def model() -> additive.AdditiveModel:
    return additive.AdditiveModel.fit(_frame(TRAIN_CONFIGS))


def test_routing_names_the_true_best_method_on_unseen_configs_on_both_sides(model):
    unseen = _frame(BOTH_SIDES, "validation", start=100)

    assert model.route(unseen).to_dict() == {
        "low": "bilinear",
        "near-low": "bilinear",
        "near-high": "conservative",
        "high": "conservative",
    }

    predicted = model.predict(unseen)
    assert predicted.index.equals(unseen.inputs.index)
    assert predicted.to_numpy() == pytest.approx(unseen.outcomes["rmse"].to_numpy(), abs=0.02)


def test_routing_takes_the_lowest_prediction_among_the_rows_a_config_has(model):
    without_conservative = _frame(BOTH_SIDES, "validation", methods=("nearest", "bilinear"))

    assert set(model.route(without_conservative)) == {"bilinear"}


def test_predictions_read_the_inputs_table_and_nothing_else(model):
    frame = _frame(BOTH_SIDES, "validation")
    expected = model.predict(frame)

    moved = (-7.0 * frame.outcomes.iloc[::-1]).set_axis(frame.outcomes.index)
    no_outcomes = pd.DataFrame(index=frame.outcomes.index)
    for outcomes in (moved, no_outcomes):
        changed = LadderFrame(frame.keys, frame.inputs, outcomes, frame.splits)
        pd.testing.assert_series_equal(model.predict(changed), expected)

    leaking = _with_inputs(frame, lat_min=frame.outcomes["rmse"], rmse=frame.outcomes["rmse"])
    pd.testing.assert_series_equal(model.predict(leaking), expected)

    elsewhere = _with_inputs(frame, gradient_p50=frame.inputs["gradient_p50"] / 2.0)
    assert not np.allclose(model.predict(elsewhere), expected)


def test_a_categorical_input_other_than_method_moves_the_prediction():
    conformal = _frame([(f"{config}-conformal", g) for config, g in TRAIN_CONFIGS])
    conformal = _with_outcomes(
        _with_inputs(conformal, dst_grid_kind="conformal"), rmse=conformal.outcomes["rmse"] + 0.5
    )
    fitted = additive.AdditiveModel.fit(pool_frames([_frame(TRAIN_CONFIGS), conformal]))

    frame = _frame(BOTH_SIDES, "validation")
    on_native = fitted.predict(frame)
    on_conformal = fitted.predict(_with_inputs(frame, dst_grid_kind="conformal"))

    assert on_native.to_numpy() == pytest.approx(frame.outcomes["rmse"].to_numpy(), abs=0.02)
    assert (on_conformal - on_native).to_numpy() == pytest.approx(0.5, abs=0.02)


def test_fit_uses_the_rows_of_configs_that_lack_a_method():
    # Only the configs without a conservative row reach above g = 0.5.
    train = pool_frames(
        [
            _frame(TRAIN_CONFIGS[:16]),
            _frame(TRAIN_CONFIGS[16:], methods=("nearest", "bilinear")),
        ]
    )
    fitted = additive.AdditiveModel.fit(train)

    above = _frame(BOTH_SIDES[2:], "validation", methods=("bilinear",))
    # Bilinear is 1 + 2 g**2, so 1.6328125 at 0.5625 and 2.53125 at 0.875.
    assert fitted.predict(above).to_numpy() == pytest.approx([1.6328125, 2.53125], abs=0.02)


def test_fit_and_comparison_follow_the_outcome_named():
    # With mae as 4 - rmse the order of the methods is reversed, so conservative wins below 0.5.
    def reversed_mae(frame):
        return _with_outcomes(frame, mae=4.0 - frame.outcomes["rmse"])

    fitted = additive.AdditiveModel.fit(reversed_mae(_frame(TRAIN_CONFIGS)), outcome="mae")
    validation = reversed_mae(
        _frame(MOSTLY_BILINEAR, "validation", methods=("bilinear", "conservative"))
    )

    assert fitted.outcome == "mae"
    predicted = fitted.predict(validation)
    assert predicted.to_numpy() == pytest.approx(validation.outcomes["mae"].to_numpy(), abs=0.02)
    assert fitted.route(validation).to_dict() == {
        "a": "conservative",
        "b": "conservative",
        "c": "conservative",
        "d": "bilinear",
    }

    comparison = additive.compare_with_baseline(fitted, validation)

    # The rule names conservative for an extensive quantity and ties with always conservative.
    assert comparison.baseline == "physics_rule"
    # Conservative loses only config d, by 2.6328125 - 2.3671875, and 0.265625 / 4 is the mean.
    assert comparison.baseline_score["mean_regret"] == 0.06640625
    assert comparison.model_score["mean_regret"] == 0.0
    # The winners are 2.03125, 2.125, 2.3828125 and 2.3671875.
    assert comparison.model_score["mean_mae"] == 2.2265625
    assert comparison.clears_gate


@pytest.mark.parametrize("split", ["validation", "calibration", "test"])
def test_fit_refuses_a_row_outside_train(split):
    loaded = ("train", split)
    frame = pool_frames(
        [_frame(TRAIN_CONFIGS, splits=loaded), _frame(BOTH_SIDES, split, splits=loaded)]
    )

    with pytest.raises(ValueError, match=split):
        additive.AdditiveModel.fit(frame)


def test_fit_refuses_an_empty_frame():
    with pytest.raises(ValueError, match="empty"):
        additive.AdditiveModel.fit(_frame([]))


@pytest.mark.parametrize("column", ["gradient_p95", "dst_grid_kind"])
def test_fit_refuses_a_missing_input(column):
    with pytest.raises(ValueError, match=column):
        additive.AdditiveModel.fit(_with_a_missing_value(_frame(TRAIN_CONFIGS), column))


@pytest.mark.parametrize("column", ["gradient_p50", "dst_grid_kind"])
def test_predict_refuses_a_missing_input(model, column):
    with pytest.raises(ValueError, match=column):
        model.predict(_with_a_missing_value(_frame(BOTH_SIDES, "validation"), column))


def test_predict_refuses_a_method_with_no_curve():
    fitted = additive.AdditiveModel.fit(_frame(TRAIN_CONFIGS, methods=("bilinear", "conservative")))

    with pytest.raises(ValueError, match="nearest"):
        fitted.predict(_frame(BOTH_SIDES, "validation"))


# Four float neighbours, then a relative spread of 1e-12, both under the 1e-9 rule.
@pytest.mark.parametrize("step_size", [np.spacing(EXTENT), EXTENT * 1e-12 / 3])
def test_an_input_that_differs_only_in_its_last_bits_gets_no_curve(step_size):
    # The outcome follows the float noise, so a curve over it would be used if it were fitted.
    noisy = _train_with_rmse_following_extent(step_size)
    assert noisy.inputs["extent_ns_km"].nunique() == 4
    fitted = additive.AdditiveModel.fit(noisy)

    frame = _frame(BOTH_SIDES, "validation")
    at_lowest = fitted.predict(_with_inputs(frame, extent_ns_km=EXTENT))
    for value in (EXTENT + 3 * step_size, 500.0):
        moved = fitted.predict(_with_inputs(frame, extent_ns_km=value))
        pd.testing.assert_series_equal(moved, at_lowest)

    elsewhere = _with_inputs(frame, gradient_p50=frame.inputs["gradient_p50"] / 2.0)
    assert not np.allclose(fitted.predict(elsewhere), at_lowest)


def test_an_input_with_a_relative_spread_of_one_in_a_million_gets_a_curve():
    step_size = EXTENT * 1e-6 / 3
    fitted = additive.AdditiveModel.fit(_train_with_rmse_following_extent(step_size))

    frame = _frame(BOTH_SIDES, "validation")
    at_lowest = fitted.predict(_with_inputs(frame, extent_ns_km=EXTENT))
    at_highest = fitted.predict(_with_inputs(frame, extent_ns_km=EXTENT + 3 * step_size))

    # Three steps of 0.5 each.
    assert (at_highest - at_lowest).to_numpy() == pytest.approx(1.5, abs=0.02)


def test_comparison_refuses_a_train_row(model):
    loaded = ("train", "validation")
    frame = pool_frames(
        [
            _frame(MOSTLY_BILINEAR, "validation", splits=loaded),
            _frame([("stray", 0.75)], "train", splits=loaded),
        ]
    )

    with pytest.raises(ValueError, match="train"):
        additive.compare_with_baseline(model, frame)


def test_comparison_scores_model_and_baseline_on_the_same_complete_configs(model):
    incomplete = _frame([("shifted", 0.875)], "validation", methods=("nearest", "bilinear"))
    validation = pool_frames([_frame(MOSTLY_BILINEAR, "validation"), incomplete])

    comparison = additive.compare_with_baseline(model, validation)

    assert comparison.baseline == "fixed_bilinear"
    # Bilinear loses only config d, by 1.6328125 - 1.3671875, and 0.265625 / 4 is the mean.
    assert comparison.baseline_score["mean_regret"] == 0.06640625
    assert comparison.model_score["mean_regret"] == 0.0
    assert comparison.model_score["zero_regret_rate"] == 1.0
    # The winners are 1.03125, 1.125, 1.3828125 and 1.3671875.
    assert comparison.model_score["mean_rmse"] == 1.2265625
    assert comparison.baseline_score["n_configs"] == 4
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
    monkeypatch.setattr(additive, "load_ladder_frame", lambda export, **kwargs: pooled)

    assert additive.main(["one-export"]) == 0
    lines = capsys.readouterr().out.splitlines()

    assert "baseline chosen on validation: fixed_bilinear" in lines
    assert lines[-1].startswith("rung 2 clears the gate")
    assert lines[-1].endswith(f": {verdict}")
    assert sum("gate" in line for line in lines) == 1


def test_entry_point_scores_both_splits_and_states_the_gate_on_the_course_sample(capsys):
    keys = load_ladder_frame(COURSE_MRMS, require_pairs=False).keys
    rows_per_config = keys.groupby(["split", "config_id"]).size()
    complete = (rows_per_config == 3).groupby("split").sum()
    validation_configs = keys.loc[keys["split"] == "validation", "config_id"].nunique()
    n_train = int((keys["split"] == "train").sum())
    assert 0 < complete["validation"] < validation_configs

    assert additive.main([str(COURSE_MRMS), "--labels-only"]) == 0
    lines = capsys.readouterr().out.splitlines()

    assert "baseline chosen on validation: fixed_bilinear" in lines
    scored = {tuple(tokens[:2]): tokens[2:] for tokens in map(str.split, lines) if len(tokens) > 3}
    assert int(scored["train", "additive"][0]) == complete["train"]
    assert int(scored["validation", "additive"][0]) == complete["validation"]
    assert int(scored["validation", "fixed_bilinear"][0]) == complete["validation"]
    fit_time = rf"fit time on {n_train} train rows: \d+\.\d+ s"
    assert any(re.fullmatch(fit_time, line) for line in lines)

    # The columns after the candidate are n_configs and mean_regret, as in the rung 1 table.
    model_regret = float(scored["validation", "additive"][1])
    baseline_regret = float(scored["validation", "fixed_bilinear"][1])
    verdict = "yes" if model_regret < baseline_regret else "no"
    assert lines[-1].startswith("rung 2 clears the gate")
    assert lines[-1].endswith(f": {verdict}")


def test_additive_model_supports_schema_08_inputs_and_constrained_routing():
    from terraroute.study.baselines.physics_rule import PhysicalConstraints

    def enrich_08(frame: LadderFrame) -> LadderFrame:
        return _with_inputs(
            frame,
            semantics="flux_extensive",
            scale_src=1.0 + frame.inputs["gradient_p50"],
            operation_direction="coarsening",
            src_crs="EPSG:4326",
            dst_crs="EPSG:5070",
            src_datum="WGS84",
            dst_datum="WGS84",
        )

    train_08 = enrich_08(_frame(TRAIN_CONFIGS))
    val_08 = enrich_08(_frame(MOSTLY_BILINEAR, "validation"))

    fitted = additive.AdditiveModel.fit(train_08)
    assert "scale_src" in fitted.numeric_inputs
    assert "src_crs" in fitted.categorical_inputs
    assert np.isfinite(fitted.predict(val_08).to_numpy()).all()

    # Unconstrained routing picks bilinear on low-gradient configs; constrained routing enforces
    # conservation on flux_extensive fields.
    assert "bilinear" in set(fitted.route(val_08))
    constrained = fitted.route(val_08, constraints=PhysicalConstraints())
    assert set(constrained) == {"conservative"}

    comparison = additive.compare_with_constrained_baseline(fitted, val_08)
    assert comparison.baseline == "physics_rule"
    assert comparison.model_score["infeasible_choice_rate"] == 0.0
    assert comparison.model_score["mean_regret"] == 0.0
