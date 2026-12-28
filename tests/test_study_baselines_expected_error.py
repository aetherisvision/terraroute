"""Tests of the routing by geostatistical expected error, the second comparison of H1.

The frames are built in memory and the pair files are written under a
temporary directory. The routing logic is tested on planted expected errors,
so its rules are checked without a covariance fit. One test runs the real fit
and the real operators on a smooth field.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from terraroute.study.baselines import expected_error
from terraroute.study.features.frame import LADDER_NUMERIC_INPUTS, LadderFrame

METHODS = ("nearest", "bilinear", "conservative")
SIZE = 12
FACTOR = 2


def _edges(start: float, cells: int, step: float) -> np.ndarray:
    return start + step * np.arange(cells + 1)


def _bounds(edges: np.ndarray) -> np.ndarray:
    return np.stack([edges[:-1], edges[1:]], axis=1)


def _smooth(size: int = SIZE) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(float)
    return np.sin(x / 3.0) + np.cos(y / 4.0) + 0.1 * x


def _write_pair(path: Path, coarse: np.ndarray, *, fine_step: float = 0.05) -> Path:
    cells = coarse.shape[0]
    source = _edges(30.0, cells, fine_step * FACTOR)
    target = _edges(30.0, cells * FACTOR, fine_step)
    xr.Dataset(
        {
            "coarse": (("y_src", "x_src"), coarse),
            "lat_src_bounds": (("y_src", "bounds"), _bounds(source)),
            "lon_src_bounds": (("x_src", "bounds"), _bounds(source - 130.0)),
            "lat_bounds": (("y", "bounds"), _bounds(target)),
            "lon_bounds": (("x", "bounds"), _bounds(target - 130.0)),
        }
    ).to_netcdf(path, engine="h5netcdf")
    return path


def _frame(configs: dict[str, tuple[str, ...]], rmse: float = 1.0) -> LadderFrame:
    rows = [(config, method) for config, methods in configs.items() for method in methods]
    keys = pd.DataFrame(
        {"config_id": [c for c, _ in rows], "family": [c for c, _ in rows], "split": "validation"}
    )
    inputs = pd.DataFrame({column: 1.0 for column in LADDER_NUMERIC_INPUTS}, index=keys.index)
    inputs["method"] = [m for _, m in rows]
    outcomes = pd.DataFrame({"rmse": rmse, "conservation_defect_rel": 0.0}, index=keys.index)
    return LadderFrame(keys, inputs, outcomes, ("validation",))


@pytest.fixture
def fields(tmp_path) -> dict[str, Path]:
    return {name: _write_pair(tmp_path / f"{name}.nc", _smooth()) for name in "abc"}


def _plant(monkeypatch, errors: dict[str, dict[str, float] | None]) -> None:
    """Replace the fit and the operators by planted expected errors per pair file."""

    def planted(path: Path, methods):
        found = errors[Path(path).stem]
        return None if found is None else {m: found[m] for m in methods}

    monkeypatch.setattr(expected_error, "expected_errors", planted)


def test_the_pair_file_gives_the_coarse_field_and_both_grids(fields):
    coarse, source, target = expected_error.read_pair(fields["a"])

    assert coarse == pytest.approx(_smooth())
    assert source.shape == (SIZE, SIZE)
    assert target.shape == (SIZE * FACTOR, SIZE * FACTOR)
    assert source.lat_edges == pytest.approx(_edges(30.0, SIZE, 0.1))
    assert target.lon_edges == pytest.approx(_edges(-100.0, SIZE * FACTOR, 0.05))


def test_the_routing_names_the_method_with_the_lowest_expected_error(fields, monkeypatch):
    _plant(
        monkeypatch,
        {
            "a": {"nearest": 3.0, "bilinear": 1.0, "conservative": 2.0},
            "b": {"nearest": 3.0, "bilinear": 2.0, "conservative": 1.0},
            "c": {"nearest": 0.5, "bilinear": 2.0, "conservative": 1.0},
        },
    )

    chosen = expected_error.route(_frame({name: METHODS for name in "abc"}), fields)

    assert chosen.to_dict() == {"a": "bilinear", "b": "conservative", "c": "nearest"}


def test_a_tie_goes_to_the_cheaper_method_of_the_cost_order(fields, monkeypatch):
    _plant(
        monkeypatch,
        {
            "a": {"nearest": 1.0, "bilinear": 1.0, "conservative": 1.0},
            "b": {"nearest": 2.0, "bilinear": 1.0, "conservative": 1.0},
            "c": {"nearest": 1.0, "bilinear": 2.0, "conservative": 1.0},
        },
    )

    chosen = expected_error.route(_frame({name: METHODS for name in "abc"}), fields)

    assert expected_error.COST_ORDER == ("nearest", "bilinear", "conservative")
    assert chosen.to_dict() == {"a": "nearest", "b": "bilinear", "c": "nearest"}


def test_a_failed_fit_routes_to_bilinear(fields, monkeypatch):
    _plant(monkeypatch, {"a": None, "b": {"nearest": 1.0, "bilinear": 2.0}, "c": None})

    chosen = expected_error.route(_frame({name: METHODS[:2] for name in "abc"}), fields)

    assert chosen.to_dict() == {"a": "bilinear", "b": "nearest", "c": "bilinear"}


def test_only_the_methods_a_config_has_a_row_for_are_routed_to(fields, monkeypatch):
    asked = {}

    def planted(path, methods):
        asked[Path(path).stem] = tuple(methods)
        return {m: {"nearest": 3.0, "bilinear": 2.0, "conservative": 1.0}[m] for m in methods}

    monkeypatch.setattr(expected_error, "expected_errors", planted)

    chosen = expected_error.route(_frame({"a": METHODS, "b": METHODS[:2]}), fields)

    assert chosen.to_dict() == {"a": "conservative", "b": "bilinear"}
    assert asked == {"a": METHODS, "b": METHODS[:2]}


def test_the_routing_reads_no_outcome(fields, monkeypatch):
    planted = {"nearest": 3.0, "bilinear": 1.0, "conservative": 2.0}
    _plant(monkeypatch, {name: planted for name in "abc"})
    configs = {name: METHODS for name in "abc"}

    first = expected_error.route(_frame(configs, rmse=1.0), fields)
    second = expected_error.route(_frame(configs, rmse=np.nan), fields)

    pd.testing.assert_series_equal(first, second)


def test_a_config_no_pair_file_is_named_for_is_refused(fields):
    with pytest.raises(ValueError, match="no pair file"):
        expected_error.route(_frame({"a": METHODS, "z": METHODS}), fields)


def test_a_failed_fit_on_a_config_without_a_bilinear_row_is_refused(fields, monkeypatch):
    _plant(monkeypatch, {"a": None})

    with pytest.raises(ValueError, match="bilinear"):
        expected_error.route(_frame({"a": ("nearest", "conservative")}), fields)


def test_a_constant_field_has_no_expected_error(tmp_path):
    path = _write_pair(tmp_path / "flat.nc", np.full((SIZE, SIZE), 2.0))

    assert expected_error.expected_errors(path, METHODS) is None


def test_a_smooth_field_expects_less_error_from_bilinear_than_from_nearest(fields):
    errors = expected_error.expected_errors(fields["a"], METHODS)

    assert set(errors) == set(METHODS)
    assert all(np.isfinite(value) and value >= 0.0 for value in errors.values())
    assert errors["bilinear"] < errors["nearest"]
    assert expected_error.route(_frame({"a": METHODS}), fields).to_dict() == {"a": "bilinear"}


def test_the_fit_has_no_nugget(fields, monkeypatch):
    natives = []
    real = expected_error.fit_covariance

    def spy(field, source, native=None):
        natives.append(native)
        return real(field, source, native)

    monkeypatch.setattr(expected_error, "fit_covariance", spy)
    expected_error.expected_errors(fields["a"], METHODS)

    assert natives == [None]


def test_route_with_telemetry_logs_and_counts_covariance_fit_failures(tmp_path, caplog):
    pair_files = {
        "smooth": _write_pair(tmp_path / "smooth.nc", _smooth()),
        "flat-1": _write_pair(tmp_path / "flat-1.nc", np.full((SIZE, SIZE), 2.0)),
        "flat-2": _write_pair(tmp_path / "flat-2.nc", np.full((SIZE, SIZE), 5.0)),
    }
    frame = _frame({name: METHODS for name in pair_files})

    with caplog.at_level("INFO", logger=expected_error.__name__):
        chosen, telemetry = expected_error.route_with_telemetry(frame, pair_files)

    assert chosen["flat-1"] == expected_error.FALLBACK
    assert chosen["flat-2"] == expected_error.FALLBACK
    assert telemetry.n_configs == 3
    assert telemetry.n_succeeded == 1
    assert telemetry.n_failed == 2
    assert telemetry.fit_failure_rate == pytest.approx(2.0 / 3.0)
    assert dict(telemetry.failure_reasons) == {"covariance_fit_failed": 2}
    assert set(telemetry.failed_configs) == {"flat-1", "flat-2"}
    assert expected_error.last_route_telemetry() == telemetry
    assert "fit_failure_rate=0.6667" in caplog.text


def test_expected_error_cleanly_refuses_vector_fields_in_frame_and_pair_files(fields, tmp_path):
    frame = _frame({"a": METHODS})
    vec_frame = LadderFrame(
        frame.keys,
        frame.inputs.assign(semantics="vector"),
        frame.outcomes,
        frame.splits,
    )
    with pytest.raises(expected_error.UnsupportedVectorFieldError, match="vector"):
        expected_error.route(vec_frame, fields)

    # Pair file carrying semantics="vector" root attribute.
    source = _edges(30.0, SIZE, 0.1)
    target = _edges(30.0, SIZE * FACTOR, 0.05)
    vec_attr_path = tmp_path / "vec_attr.nc"
    xr.Dataset(
        {
            "coarse": (("y_src", "x_src"), _smooth()),
            "lat_src_bounds": (("y_src", "bounds"), _bounds(source)),
            "lon_src_bounds": (("x_src", "bounds"), _bounds(source - 130.0)),
            "lat_bounds": (("y", "bounds"), _bounds(target)),
            "lon_bounds": (("x", "bounds"), _bounds(target - 130.0)),
        },
        attrs={"semantics": "vector"},
    ).to_netcdf(vec_attr_path, engine="h5netcdf")
    with pytest.raises(expected_error.UnsupportedVectorFieldError, match="scalar"):
        expected_error.read_pair(vec_attr_path)

    # Pair file storing u_coarse/v_coarse instead of scalar coarse.
    uv_path = tmp_path / "uv_pair.nc"
    xr.Dataset(
        {
            "u_coarse": (("y_src", "x_src"), _smooth()),
            "v_coarse": (("y_src", "x_src"), _smooth()),
            "lat_src_bounds": (("y_src", "bounds"), _bounds(source)),
            "lon_src_bounds": (("x_src", "bounds"), _bounds(source - 130.0)),
            "lat_bounds": (("y", "bounds"), _bounds(target)),
            "lon_bounds": (("x", "bounds"), _bounds(target - 130.0)),
        }
    ).to_netcdf(uv_path, engine="h5netcdf")
    with pytest.raises(expected_error.UnsupportedVectorFieldError, match="vector"):
        expected_error.expected_errors(uv_path, METHODS)
