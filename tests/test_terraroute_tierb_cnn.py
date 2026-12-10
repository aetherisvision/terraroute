"""Tests for M3 rung 4: the Tier B CNN-plus-metadata outcome predictor.

All tests build real, small Tier B exports via ``TierBSweepWriter`` (the
same pattern ``test_terraroute_tierb_budgets.py``/``test_terraroute_tierb_data.py``
use) so the CNN's ``coarse``-field loading path is exercised against a real
``pairs/<config_id>.nc`` file, not a hand-built DataFrame standing in for
one -- the tabular-only rungs (GAM/GB) can get away with synthetic frames;
this rung's whole point is the raw image, which only a real pair store
carries.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from terraroute.data.contract import SweepExportReader
from terraroute.data.grid_ops import block_upsample
from terraroute.data.products.common import TierBEvent, TierBSweepWriter
from terraroute.manufactured import make_manufactured_plan_outcomes
from terraroute.tierb_cnn import TierBCNNModel
from terraroute.tierb_policy import evaluate_tierb_routing


def _field(values: np.ndarray, *, lat0: float, lon0: float) -> xr.DataArray:
    values = np.asarray(values, dtype=np.float64)
    ny, nx = values.shape
    return xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={
            "lat": lat0 + 0.05 * (np.arange(ny) + 0.5),
            "lon": lon0 + 0.05 * (np.arange(nx) + 0.5),
        },
        name="precipitation",
    )


def _write_export(
    tmp_path,
    n_configs: int,
    *,
    tag: str,
    seed: int = 0,
    ny: int = 8,
    nx: int = 8,
    factor: int = 2,
    field_fn=None,
) -> tuple[str, pd.DataFrame]:
    """Write ``n_configs`` real reconstruction-geometry Tier B configs.

    Each event gets its own timestamp (offset by whole hours), which alone
    makes every config_id unique and sidesteps ``TierBSweepWriter``'s
    same-instant spatial-overlap check (``data/products/common.py``'s
    ``_validate_collection`` only compares windows sharing a timestamp) --
    events can safely reuse the same region/lat0/lon0.
    """

    rng = np.random.default_rng(seed)
    events = []
    for i in range(n_configs):
        if field_fn is not None:
            values = field_fn(i, rng)
        else:
            values = 5.0 + rng.uniform(0.0, 2.0, size=(ny, nx))
        events.append(
            TierBEvent(
                product="mrms",
                region=f"{tag}-window",
                timestamp=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(hours=i),
                geometry="reconstruction",
                field=_field(values, lat0=30.0, lon0=-100.0),
                units="mm/hr",
                variable="precipitation",
                fetch_identity=f"https://example.invalid/mrms/{tag}/{i}",
                factor=factor,
            )
        )
    export = TierBSweepWriter(
        tmp_path / f"{tag}-export",
        sweep_id=f"tierb-cnn-{tag}",
        timing_repeats=1,
    ).write(events)
    labels = SweepExportReader(export).labels
    return str(export), labels


def _split(estate: pd.DataFrame, *, train_frac: float = 0.7):
    config_ids = sorted(estate["config_id"].unique())
    cut = max(1, int(len(config_ids) * train_frac))
    train_ids, cal_ids = set(config_ids[:cut]), set(config_ids[cut:])
    return (
        estate.loc[estate["config_id"].isin(train_ids)].reset_index(drop=True),
        estate.loc[estate["config_id"].isin(cal_ids)].reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Basic fit/predict/route contract.
# ---------------------------------------------------------------------------


def test_fit_predict_route_shapes_and_index(tmp_path):
    export, labels = _write_export(tmp_path, 12, tag="basic")
    train, cal = _split(labels)
    model = TierBCNNModel.fit(train, cal, export_dir=export, max_epochs=3, patience=3)

    predicted = model.predict(cal, export)
    assert set(predicted.columns) >= {
        "config_id",
        "method",
        f"predicted_{model.outcome}",
        "interval_lower",
        "interval_upper",
    }
    assert len(predicted) == len(cal)
    np.testing.assert_allclose(
        predicted["interval_upper"] - predicted["interval_lower"],
        2 * model.conformal_radius,
        rtol=1e-5,
        atol=1e-6,
    )

    chosen = model.route(cal, export)
    assert isinstance(chosen, pd.Series)
    assert set(chosen.index) == set(cal["config_id"].unique())
    assert chosen.index.name == "config_id"

    result = evaluate_tierb_routing(cal, chosen, reconstruction_only=False)
    assert result["n_configs"] == cal["config_id"].nunique()
    assert result["mean_regret"] >= 0.0


def test_fit_rejects_overlapping_configs(tmp_path):
    export, labels = _write_export(tmp_path, 8, tag="overlap")
    with pytest.raises(ValueError, match="overlap"):
        TierBCNNModel.fit(labels, labels, export_dir=export, max_epochs=2)


def test_fit_rejects_empty_training_or_calibration(tmp_path):
    export, labels = _write_export(tmp_path, 8, tag="empty")
    train, cal = _split(labels)
    with pytest.raises(ValueError, match="non-empty"):
        TierBCNNModel.fit(train.iloc[0:0], cal, export_dir=export, max_epochs=2)
    with pytest.raises(ValueError, match="non-empty"):
        TierBCNNModel.fit(train, cal.iloc[0:0], export_dir=export, max_epochs=2)


def test_predict_requires_every_model_feature(tmp_path):
    export, labels = _write_export(tmp_path, 10, tag="missingfeat")
    train, cal = _split(labels)
    model = TierBCNNModel.fit(train, cal, export_dir=export, max_epochs=2)
    with pytest.raises(ValueError, match="missing model features"):
        model.predict(cal.drop(columns=["gradient_p50"]), export)


def test_predict_rejects_an_untrained_method_instead_of_silently_routing_to_it(tmp_path):
    export, labels = _write_export(tmp_path, 10, tag="unseenmethod")
    train, cal = _split(labels)
    model = TierBCNNModel.fit(train, cal, export_dir=export, max_epochs=2)

    unseen = cal.copy()
    unseen["method"] = "a-method-never-trained"
    with pytest.raises(ValueError, match="no fitted embedding"):
        model.predict(unseen, export)
    with pytest.raises(ValueError, match="no fitted embedding"):
        model.route(unseen, export)


def test_predictions_are_non_negative(tmp_path):
    export, labels = _write_export(tmp_path, 14, tag="nonneg", seed=7)
    train, cal = _split(labels)
    model = TierBCNNModel.fit(train, cal, export_dir=export, max_epochs=5, patience=5)
    predicted = model.predict(cal, export)
    assert (predicted[f"predicted_{model.outcome}"] >= 0.0).all()


def test_conformal_radius_covers_at_least_the_target_fraction_of_calibration_residuals(tmp_path):
    export, labels = _write_export(tmp_path, 32, tag="coverage", seed=3)
    train, cal = _split(labels)
    coverage = 0.90
    model = TierBCNNModel.fit(
        train, cal, export_dir=export, coverage=coverage, max_epochs=8, patience=8
    )

    predicted = model.predict(cal, export)
    actual = cal.set_index(["config_id", "method"])[model.outcome]
    predicted_indexed = predicted.set_index(["config_id", "method"])[f"predicted_{model.outcome}"]
    residual = (actual - predicted_indexed).abs()
    grouped = residual.groupby(level="config_id").max()

    assert np.isfinite(model.conformal_radius)
    assert model.conformal_radius >= 0.0
    covered = (grouped <= model.conformal_radius + 1e-9).mean()
    assert covered >= coverage - 1e-9


def test_fit_is_deterministic_across_two_fits_with_the_same_seed(tmp_path):
    export, labels = _write_export(tmp_path, 12, tag="determinism", seed=5)
    train, cal = _split(labels)

    model_a = TierBCNNModel.fit(train, cal, export_dir=export, seed=1, max_epochs=6, patience=6)
    model_b = TierBCNNModel.fit(train, cal, export_dir=export, seed=1, max_epochs=6, patience=6)

    pred_a = model_a.predict(cal, export)[f"predicted_{model_a.outcome}"].to_numpy()
    pred_b = model_b.predict(cal, export)[f"predicted_{model_b.outcome}"].to_numpy()
    np.testing.assert_allclose(pred_a, pred_b, rtol=0.0, atol=1e-6)
    assert model_a.conformal_radius == pytest.approx(model_b.conformal_radius)
    assert model_a.best_epoch == model_b.best_epoch
    assert model_a.n_parameters == model_b.n_parameters


def test_pair_files_are_opened_at_most_once_per_config(tmp_path, monkeypatch):
    export, labels = _write_export(tmp_path, 6, tag="opencount")
    train, cal = _split(labels)
    # A single config_id has 3 method rows (n_methods == 3): the coarse
    # array cache must collapse those into one file open per config.
    assert (labels.groupby("config_id").size() == 3).all()

    calls: list[str] = []
    real_open_dataset = xr.open_dataset

    def counting_open_dataset(path, *args, **kwargs):
        calls.append(str(path))
        return real_open_dataset(path, *args, **kwargs)

    monkeypatch.setattr(
        "terraroute.tierb_cnn.xr.open_dataset", counting_open_dataset
    )
    TierBCNNModel.fit(train, cal, export_dir=export, max_epochs=2)

    assert len(calls) == len(set(labels["config_id"]))


# ---------------------------------------------------------------------------
# Planted-signal case: the coarse field's texture (not just its scalar
# summary features) determines the outcome, and the CNN should beat a
# per-method-mean baseline on held-out configs.
# ---------------------------------------------------------------------------


def _checkerboard(n: int, *, amplitude: float, base: float = 5.0) -> np.ndarray:
    idx = np.arange(n)
    board = (idx[:, None] + idx[None, :]) % 2
    return base + amplitude * board.astype(np.float64)


def test_cnn_beats_per_method_mean_on_a_planted_texture_signal(tmp_path):
    """A coarse-resolution checkerboard whose amplitude varies by config.

    Construction: the *native* field is the checkerboard pattern exactly
    block-upsampled by the reconstruction factor, so ``block_average``
    (what ``TierBSweepWriter`` actually applies to build ``coarse``) round-trips
    it back to the exact same pattern -- the coarse image the CNN sees *is*
    the checkerboard, undistorted. Piecewise-constant candidates
    (nearest/conservative) then reconstruct the native field close to
    exactly regardless of amplitude, while bilinear interpolates across the
    checkerboard's coarse-cell boundaries and its rmse grows with amplitude
    -- a real, method-conditioned, texture-dependent signal visible in the
    coarse pixels themselves, not manufactured by hand-editing the outcome
    column.
    """

    n_configs = 40
    coarse_n = 4
    factor = 2
    amplitudes = np.linspace(0.2, 6.0, n_configs)

    def field_fn(i: int, rng: np.random.Generator) -> np.ndarray:
        pattern = _checkerboard(coarse_n, amplitude=float(amplitudes[i]))
        return block_upsample(pattern, factor)

    export, labels = _write_export(
        tmp_path,
        n_configs,
        tag="planted",
        ny=coarse_n * factor,
        nx=coarse_n * factor,
        factor=factor,
        field_fn=field_fn,
    )
    train, cal = _split(labels, train_frac=0.7)

    model = TierBCNNModel.fit(train, cal, export_dir=export, seed=0, max_epochs=60, patience=15)

    predicted = model.predict(cal, export)
    predicted_by_row = predicted.set_index(["config_id", "method"])[f"predicted_{model.outcome}"]
    actual_by_row = cal.set_index(["config_id", "method"])[model.outcome]

    cnn_mae = float((predicted_by_row - actual_by_row).abs().mean())

    training_method_mean = train.groupby("method")[model.outcome].mean()
    baseline_by_row = cal["method"].map(training_method_mean).to_numpy()
    baseline_mae = float(np.mean(np.abs(cal[model.outcome].to_numpy() - baseline_by_row)))

    assert cnn_mae < baseline_mae, (
        f"CNN calibration MAE ({cnn_mae:.5f}) did not beat the per-method-mean "
        f"baseline ({baseline_mae:.5f}) on the planted texture signal"
    )


# ---------------------------------------------------------------------------
# manufactured.py's return_fields identity test (the only change made to
# that module for this rung -- a Tier A CNN follow-on is not built here).
# ---------------------------------------------------------------------------


def test_make_manufactured_plan_outcomes_return_fields_identity():
    without_flag = make_manufactured_plan_outcomes(n_events=12, seed=2, timing_repeats=1)
    with_flag, fields = make_manufactured_plan_outcomes(
        n_events=12, seed=2, timing_repeats=1, return_fields=True
    )

    # cold_latency_s is a real wall-clock measurement (perf_counter), so it
    # legitimately differs between any two separate calls regardless of the
    # flag -- excluded from the identity check; every other column,
    # including every other measured/derived outcome, must match exactly.
    pd.testing.assert_frame_equal(
        without_flag.drop(columns=["cold_latency_s"]),
        with_flag.drop(columns=["cold_latency_s"]),
    )
    assert "cold_latency_s" in with_flag.columns
    assert (with_flag["cold_latency_s"] > 0).all()
    assert set(fields.keys()) == set(with_flag["event_id"].unique())
    for _event_id, source_means in fields.items():
        assert isinstance(source_means, np.ndarray)
        assert source_means.ndim == 2
        assert np.isfinite(source_means).all()
