"""Tests of rung 4, the small CNN, its routing, its stopping rule and its gate comparison.

The frames are built in memory and the pair files are written under a
temporary directory. Every numeric input is constant unless a test says
otherwise, so the only thing that tells two configs apart is the coarse field
in the config's pair file.

A coarse field is an 8 by 8 ramp, ``cos(a) * x + sin(a) * y`` for an angle
``a``. A rough field adds a checkerboard of amplitude 4 to the ramp and a
smooth field adds nothing. Nearest is 3 and conservative is 1.5 on every
field. Bilinear is 1 on a smooth field and 2 on a rough one. So bilinear wins
on a smooth field, conservative wins on a rough one, and no input of the
frame says which kind a config is.

Training angles are the 32 multiples of pi/16, and a family holds the smooth
and the rough config of one angle. Every config predicted in a test sits
halfway between two training angles, so no predicted field was seen in the
fit.

The network has no closed form, so the tolerance on a prediction is not
derived from the optimiser. It is 0.25, half the gap of 0.5 between the
winner and the runner-up of every config, which is the largest error at which
the routing is still certain. Every expected regret is a binary fraction
worked out by hand from the values above.
"""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import xarray as xr
from threadpoolctl import threadpool_limits

from terraroute.compute_threads import (
    MAX_FIT_THREADS_ENV,
    current_openmp_threads,
    fit_thread_count,
)
from terraroute.study.baselines import additive, cnn
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.features.frame import LADDER_NUMERIC_INPUTS, LadderFrame

TRUTH = {
    "nearest": lambda rough: 3.0,
    "bilinear": lambda rough: 2.0 if rough else 1.0,
    "conservative": lambda rough: 1.5,
}
METHODS = tuple(TRUTH)
KINDS = {"smooth": False, "rough": True}
SIZE = 8
ROUGHNESS = 4.0
STEP = np.pi / 16
TOLERANCE = 0.25
EXTENT = 111.195
# A limit no fit in this file asks for, so a fit that leaves the outer limit alone shows.
WIDE = 8


def _configs(prefix: str, positions) -> list[tuple[str, str, float, bool]]:
    """One smooth and one rough config per angle, both in the family of the angle."""
    return [
        (f"{prefix}-{position:04.1f}-{kind}", f"{prefix}-{position:04.1f}", position * STEP, rough)
        for position in positions
        for kind, rough in KINDS.items()
    ]


TRAIN_CONFIGS = _configs("train", range(32))
UNSEEN = _configs("unseen", [0.5, 7.5, 13.5, 26.5])
# Bilinear wins a, b and c, which are smooth, and conservative wins d, which is rough.
MOSTLY_SMOOTH = [
    ("a", "family-a", 2.5 * STEP, False),
    ("b", "family-b", 9.5 * STEP, False),
    ("c", "family-c", 20.5 * STEP, False),
    ("d", "family-d", 29.5 * STEP, True),
]
SMOOTH_ONLY = MOSTLY_SMOOTH[:3]
# 1,334 configs of three rows each, so the frame is past the 4,000 rows at which the
# thread rule asks for a second thread. They reuse the pair files of the training configs.
MANY_CONFIGS = [
    (f"many-{i:04d}", f"many-family-{i // 2:04d}", (i // 2 % 32) * STEP, bool(i % 2))
    for i in range(1334)
]
FEW_EPOCHS = {"max_epochs": 3}
# The 192 toy rows give six steps an epoch, and the routing is learned well past the
# default budget, which is sized for the estates.
TOY_EPOCHS = 200


def _field(angle: float, rough: bool, size: int = SIZE) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(float)
    ramp = np.cos(angle) * x + np.sin(angle) * y
    return ramp + ROUGHNESS * (-1.0) ** (x + y) if rough else ramp


def _write_pair(path: Path, coarse: np.ndarray, **others: np.ndarray) -> Path:
    variables = {"coarse": (("y_src", "x_src"), coarse)}
    variables.update({name: (("y", "x"), values) for name, values in others.items()})
    xr.Dataset(variables).to_netcdf(path, engine="h5netcdf")
    return path


def _frame(configs, split="train", *, splits=None, methods=METHODS, start=0) -> LadderFrame:
    rows = [
        (config, family, rough, method)
        for config, family, _, rough in configs
        for method in methods
    ]
    table = pd.DataFrame(rows, columns=["config_id", "family", "rough", "method"])
    table.index = pd.RangeIndex(start, start + len(table))
    keys = table[["config_id", "family"]].assign(split=split)
    inputs = pd.DataFrame({column: 1.0 for column in LADDER_NUMERIC_INPUTS}, index=table.index)
    inputs["mask_fraction"] = 0.0
    inputs = inputs.assign(
        variable="rain",
        semantics="extensive",
        src_grid_kind="native",
        dst_grid_kind="native",
        method=table["method"],
    )
    rmse = pd.Series(
        [TRUTH[method](rough) for _, _, rough, method in rows],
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


def _cycle(frame: LadderFrame, values) -> pd.Series:
    """One of ``values`` per config in turn, the same on every row of a config."""
    position = np.arange(len(frame.keys)) // len(METHODS) % len(values)
    return pd.Series(np.asarray(values, dtype=float)[position], index=frame.keys.index)


@pytest.fixture(scope="module")
def pairs(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("export") / "pairs"


@pytest.fixture(scope="module")
def fields(pairs) -> dict[str, Path]:
    """The pair file of every config a test fits or predicts, each holding ``coarse`` alone."""
    pairs.mkdir()
    named = {
        config: _write_pair(pairs / f"{config}.nc", _field(angle, rough))
        for config, _, angle, rough in [*TRAIN_CONFIGS, *UNSEEN, *MOSTLY_SMOOTH]
    }
    by_field = {(angle, rough): named[config] for config, _, angle, rough in TRAIN_CONFIGS}
    named.update({config: by_field[angle, rough] for config, _, angle, rough in MANY_CONFIGS})
    return named


@pytest.fixture(scope="module")
def model(fields) -> cnn.CnnModel:
    return cnn.CnnModel.fit(_frame(TRAIN_CONFIGS), fields, max_epochs=TOY_EPOCHS)


@pytest.fixture
def torch_threads(monkeypatch):
    """The thread count torch runs on at every convolution, in order."""
    seen: list[int] = []
    real = torch.nn.Conv2d.forward

    def spy(self, *args, **kwargs):
        seen.append(torch.get_num_threads())
        return real(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Conv2d, "forward", spy)
    monkeypatch.delenv(MAX_FIT_THREADS_ENV, raising=False)
    with threadpool_limits(limits=WIDE, user_api="openmp"):
        yield seen


def test_routing_names_the_true_best_method_on_unseen_fields_of_both_kinds(model):
    unseen = _frame(UNSEEN, "validation", start=100)

    routed = model.route(unseen)
    assert routed.to_dict() == {
        config: "conservative" if rough else "bilinear" for config, _, _, rough in UNSEEN
    }
    assert set(routed) == {"bilinear", "conservative"}

    predicted = model.predict(unseen)
    assert predicted.name == "predicted_rmse"
    assert predicted.index.equals(unseen.inputs.index)
    assert predicted.to_numpy() == pytest.approx(unseen.outcomes["rmse"].to_numpy(), abs=TOLERANCE)


def test_routing_takes_the_lowest_prediction_among_the_rows_a_config_has(model):
    without_bilinear = _frame(UNSEEN, "validation", methods=("nearest", "conservative"))

    assert set(model.route(without_bilinear)) == {"conservative"}


def test_predictions_read_the_field_the_numeric_inputs_and_the_method_and_nothing_else(model):
    unseen = _frame(UNSEEN, "validation")
    expected = model.predict(unseen)

    changed = _with_outcomes(unseen, rmse=unseen.outcomes["rmse"][::-1].to_numpy() + 7.0, mae=0.0)
    read_only = unseen.inputs[[*LADDER_NUMERIC_INPUTS, "method"]]
    bare = LadderFrame(unseen.keys, read_only, unseen.outcomes.iloc[:, :0], unseen.splits)

    pd.testing.assert_series_equal(model.predict(changed), expected)
    pd.testing.assert_series_equal(model.predict(bare), expected)


def test_predictions_do_not_change_with_the_reference_side_of_a_pair_file(model, fields, tmp_path):
    config, family, angle, rough = UNSEEN[1]
    unseen = _frame([UNSEEN[1]], "validation")
    garbage = np.full((16, 16), 1e6)
    other = _write_pair(
        tmp_path / f"{config}.nc",
        _field(angle, rough),
        baseline=garbage,
        fine_truth=-garbage,
        mask=np.zeros((16, 16), dtype=bool),
    )
    moved = dataclasses.replace(model, fields={**fields, config: other})

    pd.testing.assert_series_equal(moved.predict(unseen), model.predict(unseen))


def test_fields_of_two_sizes_are_predicted_in_one_frame_in_row_order(fields, tmp_path):
    small = ("small", "family-small", 0.3, True)
    missing_cell = _field(0.3, True, size=5)
    missing_cell[2, 3] = np.nan
    named = {**fields, "small": _write_pair(tmp_path / "small.nc", missing_cell)}
    fitted = cnn.CnnModel.fit(_frame(TRAIN_CONFIGS), named, **FEW_EPOCHS)
    mixed = _frame([UNSEEN[0], small, UNSEEN[3]], "validation")

    together = fitted.predict(mixed)
    alone = pd.concat(
        fitted.predict(_frame([config], "validation", start=3 * position))
        for position, config in enumerate([UNSEEN[0], small, UNSEEN[3]])
    )

    assert np.isfinite(together.to_numpy()).all()
    np.testing.assert_allclose(together.to_numpy(), alone.to_numpy(), rtol=0, atol=1e-6)
    assert together.index.equals(alone.index)


@pytest.mark.parametrize("split", ["validation", "calibration", "test"])
def test_fit_refuses_a_row_outside_train(fields, split):
    loaded = ("train", split)
    frame = pool_frames(
        [_frame(TRAIN_CONFIGS, splits=loaded), _frame(UNSEEN[:2], split, splits=loaded)]
    )

    with pytest.raises(ValueError, match=split):
        cnn.CnnModel.fit(frame, fields)


def test_fit_refuses_an_empty_frame(fields):
    with pytest.raises(ValueError, match="empty"):
        cnn.CnnModel.fit(_frame([]), fields)


@pytest.mark.parametrize("column", ["gradient_p95", "method"])
def test_fit_refuses_a_missing_input(fields, column):
    with pytest.raises(ValueError, match=column):
        cnn.CnnModel.fit(_with_a_missing_value(_frame(TRAIN_CONFIGS), column), fields)


@pytest.mark.parametrize("column", ["gradient_p95", "method"])
def test_predict_refuses_a_missing_input(model, column):
    with pytest.raises(ValueError, match=column):
        model.predict(_with_a_missing_value(_frame(UNSEEN, "validation"), column))


def test_predict_refuses_a_method_absent_from_the_fit(fields):
    two_methods = _frame(TRAIN_CONFIGS, methods=("nearest", "bilinear"))
    fitted = cnn.CnnModel.fit(two_methods, fields, **FEW_EPOCHS)

    with pytest.raises(ValueError, match="conservative"):
        fitted.predict(_frame(UNSEEN, "validation"))


def test_fit_refuses_a_config_no_pair_file_is_named_for(fields):
    without_one = {config: path for config, path in fields.items() if config != "train-03.0-rough"}

    with pytest.raises(ValueError, match="train-03.0-rough"):
        cnn.CnnModel.fit(_frame(TRAIN_CONFIGS), without_one)


def test_predict_refuses_a_config_no_pair_file_is_named_for(model):
    stray = _frame([("stray", "family-stray", 0.1, False)], "validation")

    with pytest.raises(ValueError, match="stray"):
        model.predict(stray)


def test_predict_refuses_a_pair_file_that_does_not_exist(fields, tmp_path):
    named = {**fields, "gone": tmp_path / "gone.nc"}
    fitted = cnn.CnnModel.fit(_frame(TRAIN_CONFIGS), named, **FEW_EPOCHS)

    with pytest.raises(FileNotFoundError):
        fitted.predict(_frame([("gone", "family-gone", 0.1, False)], "validation"))


def test_an_input_that_varies_on_the_training_rows_is_read(fields):
    train = _frame(TRAIN_CONFIGS)
    varying = _with_inputs(train, gradient_p50=_cycle(train, [0.1, 0.2, 0.3, 0.4]))
    fitted = cnn.CnnModel.fit(varying, fields, **FEW_EPOCHS)
    unseen = _frame(UNSEEN, "validation")

    low = fitted.predict(_with_inputs(unseen, gradient_p50=0.1))
    high = fitted.predict(_with_inputs(unseen, gradient_p50=0.4))

    assert fitted.numeric == ("gradient_p50",)
    assert (low != high).all()


@pytest.mark.parametrize("step_size", [np.spacing(EXTENT), EXTENT * 0.9e-9 / 3])
def test_an_input_that_differs_only_in_its_last_bits_is_not_read(fields, step_size):
    train = _frame(TRAIN_CONFIGS)
    steps = _cycle(train, [0.0, 1.0, 2.0, 3.0])
    fitted = cnn.CnnModel.fit(
        _with_inputs(train, extent_ns_km=EXTENT + steps * step_size), fields, **FEW_EPOCHS
    )
    unseen = _frame(UNSEEN, "validation")

    here = fitted.predict(_with_inputs(unseen, extent_ns_km=EXTENT))
    elsewhere = fitted.predict(_with_inputs(unseen, extent_ns_km=2.0 * EXTENT))

    assert fitted.numeric == ()
    pd.testing.assert_series_equal(here, elsewhere)


def test_the_network_with_every_numeric_input_has_the_parameter_count_of_september(fields):
    train = _frame(TRAIN_CONFIGS)
    spread = {
        column: _cycle(train, [1.0, 2.0, 3.0, 4.0 + position])
        for position, column in enumerate(LADDER_NUMERIC_INPUTS)
    }
    fitted = cnn.CnnModel.fit(_with_inputs(train, **spread), fields, **FEW_EPOCHS)

    # 304 and 4,640 in the two convolutions, (32 + 13 + 3) * 64 + 64 and 65 in the head.
    assert fitted.numeric == LADDER_NUMERIC_INPUTS
    assert fitted.n_parameters == 8145


def test_two_fits_with_the_same_seed_predict_the_same_values(fields):
    train = _frame(TRAIN_CONFIGS)
    unseen = _frame(UNSEEN, "validation")
    first = cnn.CnnModel.fit(train, fields, seed=3, **FEW_EPOCHS)
    second = cnn.CnnModel.fit(train, fields, seed=3, **FEW_EPOCHS)
    other_seed = cnn.CnnModel.fit(train, fields, seed=4, **FEW_EPOCHS)

    pd.testing.assert_series_equal(first.predict(unseen), second.predict(unseen))
    assert (first.predict(unseen) != other_seed.predict(unseen)).any()


def test_the_stopping_rule_holds_out_whole_families_of_the_training_rows(model):
    families = {family for _, family, _, _ in TRAIN_CONFIGS}
    held_out = set(model.stopping_families)

    assert held_out == {family for family in families if cnn.held_out_for_stopping(family)}
    assert 0 < len(held_out) < len(families)
    # One loss per epoch run, and the weights kept are those of an epoch that ran.
    assert 0 <= model.best_epoch < len(model.history) <= 200


def test_the_stopping_rule_holds_out_a_fifth_of_the_families_by_name():
    names = [f"family-{i:05d}" for i in range(10_000)]
    share = sum(map(cnn.held_out_for_stopping, names)) / len(names)

    # Three standard deviations of a share of 0.2 over 10,000 draws are 0.012.
    assert share == pytest.approx(cnn.STOPPING_SHARE, abs=0.012)
    assert cnn.STOPPING_SHARE == 0.20
    assert cnn.STOPPING_SALT == "terraroute-cnn-stopping-v1"


def test_a_validation_family_is_never_held_out_for_stopping(fields):
    held_out_by_name = [
        (f"validation-{i}", f"validation-family-{i}", UNSEEN[0][2], False) for i in range(40)
    ]
    held_out_by_name = [row for row in held_out_by_name if cnn.held_out_for_stopping(row[1])][:2]
    assert len(held_out_by_name) == 2
    loaded = ("train", "validation")
    pooled = pool_frames(
        [
            _frame(TRAIN_CONFIGS, splits=loaded),
            _frame(held_out_by_name, "validation", splits=loaded),
        ]
    )

    fitted = cnn.CnnModel.fit(pooled.rows("train"), fields, **FEW_EPOCHS)

    assert set(fitted.stopping_families) <= set(pooled.rows("train").keys["family"])
    assert not set(fitted.stopping_families) & {family for _, family, _, _ in held_out_by_name}


def _with_held_out_rmse(frame: LadderFrame, value: float) -> LadderFrame:
    """The frame with the rmse of every row of a held-out family set to ``value``."""
    held_out = frame.keys["family"].map(cnn.held_out_for_stopping)
    return _with_outcomes(frame, rmse=frame.outcomes["rmse"].mask(held_out, value))


def test_a_held_out_family_takes_no_part_in_the_weights(fields):
    train = _frame(TRAIN_CONFIGS)
    unseen = _frame(UNSEEN, "validation")
    # After one epoch there is one set of weights, so the stopping rule has nothing to choose.
    one_epoch = {"max_epochs": 1}
    expected = cnn.CnnModel.fit(train, fields, **one_epoch).predict(unseen)

    other_held_out = cnn.CnnModel.fit(_with_held_out_rmse(train, 9.0), fields, **one_epoch)
    fitted_rows = ~train.keys["family"].map(cnn.held_out_for_stopping)
    other_fitted = cnn.CnnModel.fit(
        _with_outcomes(train, rmse=train.outcomes["rmse"].mask(fitted_rows, 9.0)),
        fields,
        **one_epoch,
    )

    pd.testing.assert_series_equal(other_held_out.predict(unseen), expected)
    assert (other_fitted.predict(unseen) != expected).all()


def test_the_weights_kept_are_those_of_the_epoch_with_the_lowest_stopping_loss(fields):
    # The fitted rows average 2 and the output starts there. Held-out rows that are 2 for
    # every method are matched best before the network learns to tell the methods apart.
    train = _with_held_out_rmse(_frame(TRAIN_CONFIGS), 2.0)
    held_out = train.keys["family"].map(cnn.held_out_for_stopping)
    stopping_rows = LadderFrame(
        train.keys[held_out], train.inputs[held_out], train.outcomes[held_out], train.splits
    )

    fitted = cnn.CnnModel.fit(train, fields, max_epochs=8)
    loss = float((fitted.predict(stopping_rows) - 2.0).abs().mean())

    assert fitted.history[fitted.best_epoch] == min(fitted.history)
    assert fitted.best_epoch < len(fitted.history) - 1 == 7
    assert loss == pytest.approx(min(fitted.history), abs=1e-6)
    assert loss < fitted.history[-1] - 0.01


@pytest.mark.parametrize("held_out", [True, False])
def test_fit_refuses_a_frame_whose_families_fall_on_one_side_of_the_stopping_rule(fields, held_out):
    one_side = [
        config for config in TRAIN_CONFIGS if cnn.held_out_for_stopping(config[1]) == held_out
    ]

    with pytest.raises(ValueError, match="stopping"):
        cnn.CnnModel.fit(_frame(one_side), fields)


def test_a_small_fit_and_predict_run_on_one_thread(fields, torch_threads):
    train = _frame(TRAIN_CONFIGS)
    # 192 rows are under the 2,000 a second thread asks for.
    assert len(train.keys) == 192

    fitted = cnn.CnnModel.fit(train, fields, **FEW_EPOCHS)
    during_fit = len(torch_threads)
    fitted.predict(_frame(UNSEEN, "validation"))

    assert 0 < during_fit < len(torch_threads)
    assert set(torch_threads) == {1}
    assert fitted.threads == 1
    assert current_openmp_threads() == WIDE


def test_a_large_fit_and_predict_run_on_the_thread_count_of_their_rows(fields, torch_threads):
    many = _frame(MANY_CONFIGS)
    expected = fit_thread_count(len(many.keys))
    if expected < 2:
        pytest.skip("this process may run on one CPU, so no fit can ask for a second thread")
    # 4,002 rows ask for 2 threads, under the limit of 8 in force around the test.
    assert expected == 2 < WIDE

    fitted = cnn.CnnModel.fit(many, fields, max_epochs=1)
    during_fit = len(torch_threads)
    fitted.predict(many)

    assert 0 < during_fit < len(torch_threads)
    assert set(torch_threads) == {2}
    assert fitted.threads == 2


def test_the_environment_cap_brings_a_large_fit_and_predict_to_one_thread(
    monkeypatch, fields, torch_threads
):
    monkeypatch.setenv(MAX_FIT_THREADS_ENV, "1")
    many = _frame(MANY_CONFIGS)

    fitted = cnn.CnnModel.fit(many, fields, max_epochs=1)
    fitted.predict(many)

    assert set(torch_threads) == {1}
    assert fitted.threads == 1


def test_the_fit_time_is_recorded_on_the_model(model):
    assert 0.0 < model.fit_seconds < 60.0


def test_comparison_refuses_a_train_row(model):
    loaded = ("train", "validation")
    frame = pool_frames(
        [
            _frame(MOSTLY_SMOOTH, "validation", splits=loaded),
            _frame(UNSEEN[:1], "train", splits=loaded),
        ]
    )

    with pytest.raises(ValueError, match="train"):
        additive.compare_with_baseline(model, frame)


def test_comparison_reports_a_lower_mean_regret_than_always_bilinear(model):
    comparison = additive.compare_with_baseline(model, _frame(MOSTLY_SMOOTH, "validation"))

    assert comparison.baseline == "fixed_bilinear"
    # Bilinear loses only config d, by 2 - 1.5, and 0.5 / 4 is the mean.
    assert comparison.baseline_score["mean_regret"] == 0.125
    assert comparison.model_score["mean_regret"] == 0.0
    assert comparison.model_score["zero_regret_rate"] == 1.0
    # The winners are 1, 1, 1 and 1.5.
    assert comparison.model_score["mean_rmse"] == 1.125
    assert comparison.model_score["n_configs"] == 4
    assert comparison.clears_gate


def test_a_tie_with_the_baseline_does_not_clear_the_gate(model):
    comparison = additive.compare_with_baseline(model, _frame(SMOOTH_ONLY, "validation"))

    assert comparison.baseline == "fixed_bilinear"
    assert comparison.baseline_score["mean_regret"] == 0.0
    assert comparison.model_score["mean_regret"] == 0.0
    assert not comparison.clears_gate


def test_the_default_budget_is_sixty_epochs():
    assert cnn.MAX_EPOCHS == 60
    assert inspect.signature(cnn.CnnModel.fit).parameters["max_epochs"].default == 60


def test_fit_refuses_by_name_a_method_that_only_stopping_families_have(fields):
    train = _frame(TRAIN_CONFIGS)
    held_out = train.keys["family"].map(cnn.held_out_for_stopping)
    keep = held_out | (train.inputs["method"] != "conservative")
    partial = LadderFrame(train.keys[keep], train.inputs[keep], train.outcomes[keep], train.splits)

    with pytest.raises(ValueError, match=r"\['conservative'\] occur only in families held out"):
        cnn.CnnModel.fit(partial, fields, **FEW_EPOCHS)


def test_the_centre_and_scale_of_an_input_come_from_the_fit_rows_only(fields):
    train = _frame(TRAIN_CONFIGS)
    held_out = train.keys["family"].map(cnn.held_out_for_stopping)
    # The held-out rows carry a value far from every fit row, so it shows in a median.
    values = _cycle(train, [1.0, 2.0, 3.0, 4.0]).where(~held_out, 1000.0)
    quartiles = values[~held_out].quantile([0.25, 0.75])

    fitted = cnn.CnnModel.fit(_with_inputs(train, gradient_p95=values), fields, **FEW_EPOCHS)

    assert fitted.numeric == ("gradient_p95",)
    assert fitted.center["gradient_p95"] == values[~held_out].median()
    assert fitted.scale["gradient_p95"] == quartiles[0.75] - quartiles[0.25]


def test_a_saved_model_loaded_with_other_pair_files_predicts_the_same_values(fields, tmp_path):
    train = _frame(TRAIN_CONFIGS)
    train = _with_inputs(train, gradient_p95=_cycle(train, [1.0, 2.0, 3.0, 4.0]))
    fitted = cnn.CnnModel.fit(train, fields, **FEW_EPOCHS)
    unseen = _frame(UNSEEN, "validation")
    unseen = _with_inputs(unseen, gradient_p95=_cycle(unseen, [1.5, 3.5]))
    # The loaded model is given the pair files of the unseen configs and of no other.
    only_unseen = {config: fields[config] for config, _, _, _ in UNSEEN}

    fitted.save(tmp_path / "model.pt")
    loaded = cnn.CnnModel.load(tmp_path / "model.pt", only_unseen)

    pd.testing.assert_series_equal(loaded.predict(unseen), fitted.predict(unseen))
    assert loaded.numeric == fitted.numeric == ("gradient_p95",)
    assert loaded.methods == fitted.methods
    assert loaded.stopping_families == fitted.stopping_families
    assert (loaded.threads, loaded.best_epoch) == (fitted.threads, fitted.best_epoch)
    assert loaded.history == fitted.history
    with pytest.raises(ValueError, match="no pair file"):
        loaded.predict(_frame(TRAIN_CONFIGS[:1], "validation"))


def test_load_refuses_a_file_that_reads_an_input_the_ladder_does_not_have(model, fields, tmp_path):
    path = tmp_path / "model.pt"
    model.save(path)
    saved = torch.load(path, weights_only=True)
    torch.save({**saved, "numeric": ["not_an_input"]}, path)

    with pytest.raises(ValueError, match="not_an_input"):
        cnn.CnnModel.load(path, fields)


def test_load_refuses_a_file_of_another_format(model, fields, tmp_path):
    path = tmp_path / "model.pt"
    model.save(path)
    saved = torch.load(path, weights_only=True)
    torch.save({**saved, "format": 0}, path)

    with pytest.raises(ValueError, match="format"):
        cnn.CnnModel.load(path, fields)


@pytest.mark.parametrize(
    ("validation_configs", "cleared"), [(MOSTLY_SMOOTH, "2 of 2"), (SMOOTH_ONLY, "0 of 2")]
)
def test_entry_point_states_the_gate_per_seed_and_saves_each_model(
    monkeypatch, capsys, pairs, fields, tmp_path, validation_configs, cleared
):
    loaded = ("train", "validation")
    pooled = pool_frames(
        [
            _frame(TRAIN_CONFIGS, splits=loaded),
            _frame(validation_configs, "validation", splits=loaded),
        ]
    )
    monkeypatch.setattr(cnn, "load_ladder_frame", lambda export, **kwargs: pooled)

    saved = tmp_path / "models"
    arguments = ["--seeds", "0", "1", "--max-epochs", str(TOY_EPOCHS), "--save", str(saved)]
    assert cnn.main([str(pairs.parent), *arguments]) == 0
    lines = capsys.readouterr().out.splitlines()

    assert "baseline chosen on validation: fixed_bilinear" in lines
    assert lines[-1].startswith("rung 4 clears the gate")
    assert lines[-1].endswith(f": {cleared} seed(s)")
    assert sum("gate" in line for line in lines) == 1
    for seed in (0, 1):
        assert any(
            line.startswith(f"seed {seed}: ")
            and f"of {TOY_EPOCHS} epochs run" in line
            and "thread" in line
            for line in lines
        )
        again = cnn.CnnModel.load(saved / f"cnn-seed-{seed}.pt", fields)
        assert again.route(_frame(validation_configs, "validation")).notna().all()


@pytest.mark.parametrize(
    "fill", [None, np.nan, -9999.0], ids=["no-fill", "nan-fill", "finite-fill"]
)
def test_the_coarse_field_is_read_as_xarray_decodes_it(tmp_path, fill):
    coarse = np.arange(12.0).reshape(3, 4)
    coarse[1, 2] = np.nan
    path = tmp_path / "pair.nc"
    encoding = {} if fill is None else {"coarse": {"_FillValue": fill}}
    xr.Dataset({"coarse": (("y", "x"), coarse)}).to_netcdf(
        path, engine="h5netcdf", encoding=encoding
    )
    with xr.open_dataset(path, engine="h5netcdf") as pair:
        decoded = pair["coarse"].to_numpy()

    read = cnn.read_coarse(path)

    assert read.dtype == decoded.dtype
    np.testing.assert_array_equal(read, decoded)
    assert np.isnan(read[1, 2])


def test_a_packed_coarse_field_is_refused(tmp_path):
    path = tmp_path / "pair.nc"
    packed = {"coarse": {"dtype": "int16", "scale_factor": 0.1, "_FillValue": -1}}
    xr.Dataset({"coarse": (("y", "x"), np.ones((2, 2)))}).to_netcdf(
        path, engine="h5netcdf", encoding=packed
    )

    with pytest.raises(ValueError, match="packed"):
        cnn.read_coarse(path)


def test_resolve_device_selects_cuda_when_available_and_falls_back_to_cpu_in_ci(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert cnn.resolve_device(None) == torch.device("cpu")
    assert cnn.resolve_device("auto") == torch.device("cpu")
    assert cnn.resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(RuntimeError, match="CUDA"):
        cnn.resolve_device("cuda")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert cnn.resolve_device(None) == torch.device("cuda")
    assert cnn.resolve_device("auto") == torch.device("cuda")
    assert cnn.resolve_device("cuda") == torch.device("cuda")
    assert cnn.resolve_device("cpu") == torch.device("cpu")


def test_wave1_cosine_lr_schedule_and_default_epoch_budget(fields):
    assert cnn.WAVE1_EPOCH_RANGE == (120, 150)
    assert cnn.WAVE1_MAX_EPOCHS == 150
    assert inspect.signature(cnn.CnnModel.fit_wave1).parameters["max_epochs"].default == 150

    train = _frame(TRAIN_CONFIGS)
    fitted = cnn.CnnModel.fit_wave1(
        train,
        fields,
        max_epochs=6,
        patience=10,
        device="cpu",
        input_mode="scalar_mask",
    )

    assert fitted.lr_schedule == "cosine"
    assert fitted.device == "cpu"
    assert len(fitted.lr_history) == 6
    assert fitted.lr_history[0] > fitted.lr_history[-1] > 0.0
    assert all(a >= b for a, b in zip(fitted.lr_history, fitted.lr_history[1:], strict=False))


def test_multichannel_scalar_metric_inputs_fit_predict_and_roundtrip(fields, tmp_path):
    # Provide explicit 2-D dx_km/dy_km on one unseen pair file and fallback src_dx_km/src_dy_km
    # on the remaining pair files.
    train = _frame(TRAIN_CONFIGS)
    unseen = _frame(UNSEEN, "validation")
    dx_grid = np.full((SIZE, SIZE), 3.0)
    dy_grid = np.full((SIZE, SIZE), 4.0)
    img = cnn.build_scalar_metric_image(_field(0.5, False), dx_km=dx_grid, dy_km=dy_grid)
    assert img.shape == (4, SIZE, SIZE)
    assert img[2, 0, 0] == pytest.approx(np.log1p(3.0))
    assert img[3, 0, 0] == pytest.approx(np.log1p(4.0))

    special_cfg, _, angle, rough = UNSEEN[0]
    special_path = tmp_path / f"{special_cfg}.nc"
    xr.Dataset(
        {
            "coarse": (("y_src", "x_src"), _field(angle, rough)),
            "dx_km": (("y_src", "x_src"), dx_grid),
            "dy_km": (("y_src", "x_src"), dy_grid),
        }
    ).to_netcdf(special_path, engine="h5netcdf")
    enriched_fields = {**fields, special_cfg: special_path}

    fitted = cnn.CnnModel.fit_wave1(
        train,
        enriched_fields,
        max_epochs=4,
        patience=10,
        device="cpu",
        input_mode="scalar_metric",
    )
    assert fitted.input_mode == "scalar_metric"
    assert fitted.in_channels == 4

    preds = fitted.predict(unseen)
    assert np.isfinite(preds.to_numpy()).all()

    ckpt = tmp_path / "wave1_metric_cnn.pt"
    fitted.save(ckpt)
    loaded = cnn.CnnModel.load(ckpt, enriched_fields, device="cpu")
    assert loaded.input_mode == "scalar_metric"
    assert loaded.in_channels == 4
    assert loaded.lr_schedule == "cosine"
    pd.testing.assert_series_equal(loaded.predict(unseen), preds)


def test_multichannel_vector_mask_inputs_fit_predict_and_roundtrip(tmp_path):
    vec_pairs = tmp_path / "vec_pairs"
    vec_pairs.mkdir()
    vec_fields: dict[str, Path] = {}
    for config, _, angle, rough in [*TRAIN_CONFIGS, *UNSEEN]:
        u = _field(angle, rough)
        v = _field(angle + 0.5 * np.pi, rough)
        if config == UNSEEN[0][0]:
            u[1, 1] = np.nan
        path = vec_pairs / f"{config}.nc"
        xr.Dataset(
            {
                "u_coarse": (("y_src", "x_src"), u),
                "v_coarse": (("y_src", "x_src"), v),
            }
        ).to_netcdf(path, engine="h5netcdf")
        vec_fields[config] = path

    u_sample, v_sample = cnn.read_vector_coarse(vec_fields[UNSEEN[0][0]])
    vec_img = cnn.build_vector_mask_image(u_sample, v_sample)
    assert vec_img.shape == (3, SIZE, SIZE)
    assert vec_img[2, 1, 1] == 0.0
    assert vec_img[0, 1, 1] == 0.0 and vec_img[1, 1, 1] == 0.0

    train = _frame(TRAIN_CONFIGS)
    unseen = _frame(UNSEEN, "validation")
    fitted = cnn.CnnModel.fit_wave1(
        train,
        vec_fields,
        max_epochs=4,
        patience=10,
        device="cpu",
        input_mode="vector_mask",
    )
    assert fitted.input_mode == "vector_mask"
    assert fitted.in_channels == 3

    preds = fitted.predict(unseen)
    assert np.isfinite(preds.to_numpy()).all()

    ckpt = tmp_path / "wave1_vector_cnn.pt"
    fitted.save(ckpt)
    loaded = cnn.CnnModel.load(ckpt, vec_fields, device="cpu")
    assert loaded.input_mode == "vector_mask"
    assert loaded.in_channels == 3
    pd.testing.assert_series_equal(loaded.predict(unseen), preds)


def test_family_cluster_bootstrap_ci_computes_deterministic_whole_family_bounds(model):
    validation = _frame(MOSTLY_SMOOTH, "validation")
    chosen = model.route(validation)
    baseline = pd.Series(
        "bilinear", index=pd.Index(validation.keys["config_id"].unique(), name="config_id")
    )

    ci_regret = cnn.family_cluster_bootstrap_ci(
        validation, chosen, n_resamples=200, alpha=0.05, seed=11
    )
    ci_gain_a = cnn.family_cluster_bootstrap_ci(
        validation, chosen, comparator=baseline, n_resamples=200, alpha=0.05, seed=11
    )
    ci_gain_b = cnn.family_cluster_bootstrap_ci(
        validation, chosen, comparator=baseline, n_resamples=200, alpha=0.05, seed=11
    )

    assert ci_regret.unit == "family"
    assert ci_regret.n_families == 4
    assert ci_regret.estimate == 0.0
    assert ci_regret.ci_lower == 0.0 and ci_regret.ci_upper == 0.0

    assert ci_gain_a == ci_gain_b
    assert ci_gain_a.estimate == pytest.approx(0.125)
    assert ci_gain_a.ci_lower <= ci_gain_a.estimate <= ci_gain_a.ci_upper
    assert ci_gain_a.ci_upper > 0.0
