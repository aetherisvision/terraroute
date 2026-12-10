from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow.feather as feather
import pytest
import xarray as xr
from pydantic import ValidationError

from terraroute.data.contract import SweepExportReader
from terraroute.data.grid_ops import block_upsample
from terraroute.data.products.common import (
    TierBEvent,
    TierBSweepWriter,
    _block_conservation,
    _BlockDefect,
    compute_field_features,
)
from terraroute.manufactured import (
    RectilinearGrid,
    bilinear_regrid,
    conservative_regrid,
    nearest_regrid,
)
from terraroute.tierb_budgets import TIERB_REGISTERED_BUDGETS

COURSE_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "course_sample"


def _field(values: np.ndarray) -> xr.DataArray:
    values = np.asarray(values, dtype=np.float64)
    ny, nx = values.shape
    return xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={
            "lat": 30.0 + 0.25 * (np.arange(ny) + 0.5),
            "lon": -100.0 + 0.25 * (np.arange(nx) + 0.5),
        },
        name="precipitation",
    )


def _rain(shape: tuple[int, int], seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.gamma(2.0, 3.0, size=shape)
    values[rng.random(shape) < 0.4] = 0.0
    return values


def _event(geometry: str, values: np.ndarray, **ratio: int) -> TierBEvent:
    return TierBEvent(
        product="mrms",
        region="geometry-window",
        timestamp=datetime(2026, 8, 24, 3, tzinfo=UTC),
        geometry=geometry,
        field=_field(values),
        units="mm/hr",
        variable="precipitation",
        fetch_identity="https://example.invalid/mrms/geometry-window",
        **ratio,
    )


def _grids_from_bounds(pair: xr.Dataset) -> tuple[RectilinearGrid, RectilinearGrid]:
    def edges(bounds: xr.DataArray) -> np.ndarray:
        values = bounds.values
        return np.append(values[:, 0], values[-1, 1])

    source = RectilinearGrid(edges(pair["lon_src_bounds"]), edges(pair["lat_src_bounds"]))
    target = RectilinearGrid(edges(pair["lon_bounds"]), edges(pair["lat_bounds"]))
    return source, target


def test_exact_factor_two_nesting_makes_nearest_and_conservative_one_operator(tmp_path):
    export = TierBSweepWriter(tmp_path / "nested", timing_repeats=1).write(
        [_event("reconstruction", _rain((8, 8)), factor=2)]
    )
    reader = SweepExportReader(export)
    _, pair = next(reader.iter_pairs())
    source, target = _grids_from_bounds(pair)
    coarse = pair["coarse"].values

    nearest = nearest_regrid(coarse, source, target)
    conservative = conservative_regrid(coarse, source, target)
    np.testing.assert_allclose(nearest, conservative, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(nearest, pair["baseline"].values, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(nearest, block_upsample(coarse, 2))

    rows = reader.labels.set_index("method")
    for column in ("rmse", "mae", "bias", "conservation_defect_rel"):
        assert rows.loc["nearest", column] == pytest.approx(
            rows.loc["conservative", column], rel=0.0, abs=1e-12
        )
    assert rows.loc["conservative", "conservation_defect_rel"] == pytest.approx(0.0, abs=1e-12)
    assert rows.loc["nearest", "conservation_defect_rel"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    ("geometry", "ratio", "reason"),
    [
        ("unnested", {"factor": 4, "coarse_cells": 1}, "coarse_cells>=2"),
        ("unnested", {"factor": 3, "coarse_cells": 2}, "odd"),
        ("unnested", {"factor": 6, "coarse_cells": 3}, "coprime"),
        ("unnested", {"factor": 3, "coarse_cells": 4}, "coarse_cells<factor"),
        ("shifted", {"factor": 1, "coarse_cells": 3}, "coarse_cells=1"),
        ("reconstruction", {"factor": 2, "coarse_cells": 3}, "coarse_cells=1"),
    ],
    ids=["nested", "even", "reducible", "refining", "shifted", "reconstruction"],
)
def test_event_refuses_a_nested_tied_reducible_or_refining_coarse_cell_count(
    geometry, ratio, reason
):
    with pytest.raises(ValidationError, match=reason):
        _event(geometry, _rain((8, 8)), **ratio)


@pytest.mark.parametrize(("factor", "coarse_cells"), [(4, 3), (5, 3), (7, 5)])
def test_event_accepts_a_coprime_odd_coarse_cell_count(factor, coarse_cells):
    event = _event("unnested", _rain((8, 8)), factor=factor, coarse_cells=coarse_cells)
    assert (event.factor, event.coarse_cells) == (factor, coarse_cells)


def test_unnested_geometry_refuses_a_field_its_run_does_not_divide(tmp_path):
    event = _event("unnested", _rain((6, 6)), factor=4, coarse_cells=3)
    writer = TierBSweepWriter(tmp_path / "unnested-6x6", timing_repeats=1)
    with pytest.raises(ValueError, match="divisible"):
        writer.write([event])
    assert not (tmp_path / "unnested-6x6").exists()


def test_unnested_four_to_three_geometry_breaks_the_nesting_identity(tmp_path):
    rain = _rain((8, 8), seed=1)
    export = TierBSweepWriter(tmp_path / "siblings", timing_repeats=1).write(
        [
            _event("shifted", rain),
            _event("reconstruction", rain, factor=2),
            _event("unnested", rain, factor=4, coarse_cells=3),
        ]
    )
    reader = SweepExportReader(export)
    assert reader.manifest.schema_version == "0.6"
    assert reader.manifest.n_configs == 3
    assert "Reconstruction rows combine" in reader.manifest.notes
    assert "Unnested rows combine declared overlap-aggregation" in reader.manifest.notes

    (config_id,) = [c for c in reader.config_ids() if c.endswith("-unnested-4to3")]
    pair = reader.load_pair(config_id)
    source, target = _grids_from_bounds(pair)
    assert pair["coarse"].shape == (6, 6)
    assert pair["fine_truth"].shape == (8, 8)
    assert (pair.attrs["factor"], pair.attrs["coarse_cells"]) == (4, 3)
    areas = _overlap_areas(source, target)
    expected = (areas * pair["fine_truth"].values).sum(axis=(2, 3)) / areas.sum(axis=(2, 3))
    np.testing.assert_allclose(pair["coarse"].values, expected, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(source.x_edges[::3], target.x_edges[::4])
    np.testing.assert_array_equal(source.y_edges[::3], target.y_edges[::4])
    for centres, edges in ((target.x_centers, source.x_edges), (target.y_centers, source.y_edges)):
        margin = np.abs(centres[:, None] - edges[None, :]).min()
        assert margin >= 0.25 / 6 - 1e-9

    coarse = pair["coarse"].values
    nearest = nearest_regrid(coarse, source, target)
    conservative = conservative_regrid(coarse, source, target)
    assert np.abs(nearest - conservative).max() > 1e-3
    np.testing.assert_allclose(conservative, pair["baseline"].values, rtol=0.0, atol=1e-12)

    rows = reader.labels_for_config(config_id).set_index("method")
    assert rows.loc["nearest", "rmse"] != pytest.approx(rows.loc["conservative", "rmse"])
    assert rows.loc["conservative", "conservation_defect_rel"] > 1e-3
    assert set(rows["src_grid_kind"]) == {"rectilinear-overlap-average"}
    assert set(rows["dst_grid_kind"]) == {"rectilinear-product-native"}
    np.testing.assert_allclose(rows["resolution_ratio"], 4.0 / 3.0)
    assert set(rows["accuracy_discrimination"]) == {"discriminating"}

    event_index = json.loads((export / "event_index.json").read_text())
    assert event_index[config_id]["geometry"] == "unnested"


def _overlap_areas(source: RectilinearGrid, target: RectilinearGrid) -> np.ndarray:
    def overlap(coarse: np.ndarray, fine: np.ndarray) -> np.ndarray:
        lower = np.maximum(coarse[:-1, None], fine[None, :-1])
        upper = np.minimum(coarse[1:, None], fine[None, 1:])
        return np.maximum(upper - lower, 0.0)

    wy = overlap(source.y_edges, target.y_edges)
    wx = overlap(source.x_edges, target.x_edges)
    return wy[:, None, :, None] * wx[None, :, None, :]


def _block_defect(pair: xr.Dataset, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source, target = _grids_from_bounds(pair)
    scored = pair["mask"].values & np.isfinite(prediction)
    areas = _overlap_areas(source, target) * scored[None, None, :, :]
    weight = areas.sum(axis=(2, 3))
    total = (areas * np.where(scored, prediction, 0.0)[None, None, :, :]).sum(axis=(2, 3))
    coarse = pair["coarse"].values
    valid = (weight > 0) & np.isfinite(coarse)
    defect = np.full(coarse.shape, np.nan)
    defect[valid] = total[valid] / weight[valid] - coarse[valid]
    return defect, weight


def _nearest_by_containing_cell(pair: xr.Dataset) -> np.ndarray:
    source, target = _grids_from_bounds(pair)
    rows = np.searchsorted(source.y_edges, target.y_centers, side="right") - 1
    cols = np.searchsorted(source.x_edges, target.x_centers, side="right") - 1
    return pair["coarse"].values[rows[:, None], cols[None, :]]


COARSENING = [
    ("reconstruction", {"factor": 2}, (4, 4)),
    ("unnested", {"factor": 4, "coarse_cells": 3}, (6, 6)),
]


@pytest.mark.parametrize(("geometry", "ratio", "coarse_shape"), COARSENING, ids=["f2", "4to3"])
def test_block_conservation_label_sits_beside_the_domain_total(
    tmp_path, geometry, ratio, coarse_shape
):
    export = TierBSweepWriter(tmp_path / geometry, timing_repeats=1).write(
        [_event(geometry, _rain((8, 8), seed=2), **ratio)]
    )
    reader = SweepExportReader(export)
    assert "reported separately from shifted rows" in reader.manifest.notes
    config_id, pair = next(reader.iter_pairs())
    source, _ = _grids_from_bounds(pair)
    rows = reader.labels_for_config(config_id).set_index("method")
    coarse = pair["coarse"].values
    weights = source.cell_areas

    for method in ("nearest", "bilinear", "conservative"):
        block = pair[f"conservation_defect_block_{method}"]
        assert block.dims == ("y_src", "x_src")
        assert block.shape == coarse_shape
        assert block.dtype == np.float64
        assert block.attrs["units"] == "mm/hr"
        reduction = (weights * np.abs(block.values)).sum() / (weights * np.abs(coarse)).sum()
        assert rows.loc[method, "conservation_defect_rel"] == pytest.approx(
            reduction, rel=1e-12, abs=1e-14
        )

    conservative = pair["conservation_defect_block_conservative"].values
    if geometry == "reconstruction":
        assert np.abs(pair["conservation_defect_block_nearest"].values).max() <= 1e-12
        assert np.abs(conservative).max() <= 1e-12
    else:
        assert np.abs(conservative).max() > 1e-3
        net = abs((weights * conservative).sum()) / (weights * np.abs(coarse)).sum()
        assert net < 1e-12
        assert np.abs(pair["conservation_defect_block_nearest"].values).max() > 1e-3


@pytest.mark.parametrize(("geometry", "ratio", "coarse_shape"), COARSENING, ids=["f2", "4to3"])
def test_block_conservation_label_follows_the_label_definition_under_a_gap(
    tmp_path, geometry, ratio, coarse_shape
):
    rain = _rain((8, 8), seed=3)
    rain[0, 0] = np.nan
    export = TierBSweepWriter(tmp_path / geometry, timing_repeats=1).write(
        [_event(geometry, rain, **ratio)]
    )
    reader = SweepExportReader(export)
    config_id, pair = next(reader.iter_pairs())
    rows = reader.labels_for_config(config_id).set_index("method")
    coarse = pair["coarse"].values
    assert np.isnan(coarse[0, 0])
    assert np.isfinite(coarse).sum() == np.prod(coarse_shape) - 1

    for method in ("nearest", "bilinear", "conservative"):
        block = pair[f"conservation_defect_block_{method}"].values
        np.testing.assert_array_equal(np.isnan(block), np.isnan(coarse))

    predictions = {
        "conservative": pair["baseline"].values,
        "nearest": _nearest_by_containing_cell(pair),
    }
    for method, prediction in predictions.items():
        expected, weight = _block_defect(pair, prediction)
        block = pair[f"conservation_defect_block_{method}"].values
        np.testing.assert_allclose(block, expected, rtol=0.0, atol=1e-12, equal_nan=True)
        valid = np.isfinite(expected)
        reduction = (weight[valid] * np.abs(block[valid])).sum() / (
            weight[valid] * np.abs(coarse[valid])
        ).sum()
        assert rows.loc[method, "conservation_defect_rel"] == pytest.approx(reduction, rel=1e-12)


BLOCK_PREFIXES = ("conservation_defect_block_", "conservation_block_valid_area_")


def test_shifted_pair_carries_no_block_label(tmp_path):
    export = TierBSweepWriter(tmp_path / "shifted", timing_repeats=1).write(
        [_event("shifted", _rain((8, 8), seed=4))]
    )
    _, pair = next(SweepExportReader(export).iter_pairs())
    assert not [name for name in pair.data_vars if name.startswith(BLOCK_PREFIXES)]
    assert "coarse_cells" not in pair.attrs


def test_adding_an_unnested_event_leaves_the_sibling_exports_identical(tmp_path):
    rain = _rain((8, 8), seed=5)
    rain[3, 4] = np.nan
    existing = [_event("shifted", rain), _event("reconstruction", rain, factor=2)]
    unnested = _event("unnested", rain, factor=4, coarse_cells=3)

    before = SweepExportReader(
        TierBSweepWriter(tmp_path / "before", sweep_id="siblings", timing_repeats=1).write(existing)
    )
    after = SweepExportReader(
        TierBSweepWriter(tmp_path / "after", sweep_id="siblings", timing_repeats=1).write(
            [*existing, unnested]
        )
    )
    assert before.config_ids() == [c for c in after.config_ids() if "unnested" not in c]

    timing = ["runtime_s", "peak_mem_mb"]
    for config_id in before.config_ids():
        xr.testing.assert_identical(before.load_pair(config_id), after.load_pair(config_id))
        old = before.labels_for_config(config_id).drop(columns=timing).reset_index(drop=True)
        new = after.labels_for_config(config_id).drop(columns=timing).reset_index(drop=True)
        assert old.equals(new)


@pytest.mark.parametrize(("geometry", "ratio", "coarse_shape"), COARSENING, ids=["f2", "4to3"])
def test_block_valid_area_rebuilds_the_scalar_from_the_stored_pair_under_a_gap(
    tmp_path, geometry, ratio, coarse_shape
):
    """Beside each block map the pair stores its valid area, the weight of every finite
    defect in ``conservation_defect_rel``. The rebuild uses the stored pair alone, with
    no grid rebuilt and no area formula assumed; the oracle check then rebuilds the grids
    from the CF bounds to confirm the weight itself for nearest and conservative."""
    rain = _rain((8, 8), seed=3)
    rain[0, 0] = np.nan
    export = TierBSweepWriter(tmp_path / geometry, timing_repeats=1).write(
        [_event(geometry, rain, **ratio)]
    )
    reader = SweepExportReader(export)
    config_id, pair = next(reader.iter_pairs())
    rows = reader.labels_for_config(config_id).set_index("method")
    coarse = pair["coarse"].values

    for method in ("nearest", "bilinear", "conservative"):
        area = pair[f"conservation_block_valid_area_{method}"]
        assert area.dims == ("y_src", "x_src")
        assert area.shape == coarse_shape
        assert area.dtype == np.float64
        assert area.attrs["units"] == "degree2"
        weight = area.values
        assert np.isfinite(weight).all()
        assert (weight >= 0.0).all()
        block = pair[f"conservation_defect_block_{method}"].values
        valid = np.isfinite(block)
        assert (weight[valid] > 0.0).all()
        assert np.isnan(block[0, 0])
        rebuilt = (weight[valid] * np.abs(block[valid])).sum() / (
            weight[valid] * np.abs(coarse[valid])
        ).sum()
        scalar = rows.loc[method, "conservation_defect_rel"]
        assert scalar == pytest.approx(rebuilt, rel=1e-12, abs=1e-14)
        if geometry == "unnested" and method != "nearest":
            unweighted = np.abs(block[valid]).sum() / np.abs(coarse[valid]).sum()
            assert abs(unweighted - scalar) > 1e-3

    predictions = {
        "conservative": pair["baseline"].values,
        "nearest": _nearest_by_containing_cell(pair),
    }
    for method, prediction in predictions.items():
        _, expected = _block_defect(pair, prediction)
        stored = pair[f"conservation_block_valid_area_{method}"].values
        np.testing.assert_allclose(stored, expected, rtol=0.0, atol=1e-12)
    assert pair["conservation_block_valid_area_conservative"].values[0, 0] == 0.0


def test_block_valid_area_differs_by_method_where_a_stencil_leaves_nan(tmp_path):
    """Under one gap at 4:3, nearest still scores the part of the NaN coarse cell's
    footprint whose native centres lie in a neighbour, while bilinear and conservative,
    whose support touches the NaN cell, score none of it. The weight is per method."""
    rain = _rain((8, 8), seed=3)
    rain[0, 0] = np.nan
    export = TierBSweepWriter(tmp_path / "unnested", timing_repeats=1).write(
        [_event("unnested", rain, factor=4, coarse_cells=3)]
    )
    _, pair = next(SweepExportReader(export).iter_pairs())
    areas = {
        method: pair[f"conservation_block_valid_area_{method}"].values
        for method in ("nearest", "bilinear", "conservative")
    }
    assert areas["nearest"][0, 0] > 0.0
    assert areas["bilinear"][0, 0] == 0.0
    assert areas["conservative"][0, 0] == 0.0
    assert not np.allclose(areas["nearest"], areas["bilinear"])
    assert not np.allclose(areas["nearest"], areas["conservative"])


def _domain_total_defect(pair: xr.Dataset, prediction: np.ndarray) -> float:
    _, target = _grids_from_bounds(pair)
    scored = pair["mask"].values & np.isfinite(prediction)
    reference = pair["fine_truth"].values
    areas = target.cell_areas
    numerator = abs((areas * np.where(scored, prediction - reference, 0.0)).sum())
    return numerator / (areas * np.where(scored, np.abs(reference), 0.0)).sum()


def _per_block_defect(pair: xr.Dataset, prediction: np.ndarray) -> float:
    defect, weight = _block_defect(pair, prediction)
    coarse = pair["coarse"].values
    valid = np.isfinite(defect)
    return (weight[valid] * np.abs(defect[valid])).sum() / (
        weight[valid] * np.abs(coarse[valid])
    ).sum()


OPERATORS = {
    "nearest": nearest_regrid,
    "bilinear": bilinear_regrid,
    "conservative": conservative_regrid,
}

# (domain total, per-block L1) of each operator on the seed-1 rain field at 4:3,
# to three figures; the numbers quoted in the pull request.
UNNESTED_FORMS = {
    "nearest": (0.0192, 0.135),
    "bilinear": (0.00143, 0.188),
    "conservative": (0.0, 0.160),
}


def test_conservation_label_names_two_quantities_that_agree_only_under_nesting(tmp_path):
    """Shifted rows hold the domain total (the form of ATBD equation 15); both coarsening
    geometries hold the per-block L1 (equation 21). The two forms coincide only for an
    operator that is exact under nesting, so the frozen budget reads a different quantity
    on each row kind."""
    rain = _rain((8, 8), seed=1)
    export = TierBSweepWriter(tmp_path / "forms", timing_repeats=1).write(
        [
            _event("shifted", rain),
            _event("reconstruction", rain, factor=2),
            _event("unnested", rain, factor=4, coarse_cells=3),
        ]
    )
    reader = SweepExportReader(export)
    budget = TIERB_REGISTERED_BUDGETS["mrms"].conservation
    seen = set()
    for config_id, pair in reader.iter_pairs():
        geometry = pair.attrs["geometry"]
        seen.add(geometry)
        source, target = _grids_from_bounds(pair)
        rows = reader.labels_for_config(config_id).set_index("method")
        coarse = pair["coarse"].values
        for method, operator in OPERATORS.items():
            prediction = operator(coarse, source, target)
            label = float(rows.loc[method, "conservation_defect_rel"])
            domain_total = _domain_total_defect(pair, prediction)
            per_block = _per_block_defect(pair, prediction)
            if geometry == "shifted":
                assert label == pytest.approx(domain_total, rel=0.0, abs=1e-12)
                if method == "conservative":
                    assert label == 0.0
                    assert per_block > 0.5
                continue
            assert label == pytest.approx(per_block, rel=1e-12, abs=1e-14)
            if geometry == "reconstruction":
                if method == "bilinear":
                    assert label == pytest.approx(0.166, rel=5e-3)
                else:
                    assert label == pytest.approx(0.0, abs=1e-12)
                    assert domain_total < 1e-12
                continue
            expected_total, expected_block = UNNESTED_FORMS[method]
            assert domain_total == pytest.approx(expected_total, rel=5e-3, abs=1e-12)
            assert label == pytest.approx(expected_block, rel=5e-3)
            if method != "nearest":
                assert domain_total <= budget < label
    assert seen == {"shifted", "reconstruction", "unnested"}


def test_unnested_label_is_nan_only_when_handed_a_block_map_with_no_defined_cell(tmp_path):
    """The NaN arm of the unnested label is reached by a direct call alone. A block is
    undefined only where no scored target cell lies over it, and a scored cell always has a
    finite coarse cell under its centre, so the writer never builds an all-undefined map."""
    writer = TierBSweepWriter(tmp_path / "direct", timing_repeats=1)
    event = _event("unnested", _rain((8, 8), seed=6), factor=4, coarse_cells=3)
    item = writer._prepare_event(event)
    result = writer._measure_operator("conservative", item.coarse, item.source, item.target)
    features = compute_field_features(
        item.coarse,
        np.isfinite(item.coarse),
        item.source_resolution,
        lat_deg=float(item.source.y_centers.mean()),
    )
    block = _block_conservation(result.prediction, item)
    assert np.isfinite(block.defect).all()
    labelled = writer._label_row(item, "conservative", result, features, block)
    assert np.isfinite(labelled["conservation_defect_rel"])

    undefined = _BlockDefect(np.full(item.coarse.shape, np.nan), np.zeros(item.coarse.shape))
    row = writer._label_row(item, "conservative", result, features, undefined)
    assert np.isnan(row["conservation_defect_rel"])
    assert row["rmse"] == labelled["rmse"]


def test_writer_refuses_a_field_that_scores_no_cell_for_a_method(tmp_path):
    """NaN native rows 0, 3, 4 and 7 leave coarse rows 1 and 4 finite at 4:3, yet every
    finite target row straddles a NaN coarse row, so bilinear and conservative map no scored
    cell. The writer raises at the first of them instead of emitting a NaN label."""
    rain = _rain((8, 8), seed=7)
    rain[[0, 3, 4, 7], :] = np.nan
    writer = TierBSweepWriter(tmp_path / "no-scored-cell", timing_repeats=1)
    with pytest.raises(ValueError, match="method 'bilinear' mapped no valid cells"):
        writer.write([_event("unnested", rain, factor=4, coarse_cells=3)])
    assert not (tmp_path / "no-scored-cell").exists()


@pytest.mark.parametrize(("product", "step"), [("imerg", 0.1), ("mrms", 0.01)])
def test_course_sample_product_grids_nest_at_ten_to_one(product, step):
    """Every committed window's outer edges lie on the product's own lattice and on the
    0.01 degree lattice to 1e-5 degree, so IMERG edges are MRMS edges and a remap between
    the two products is a nested case. The unnested geometry is a construction, not a model
    of that pair."""
    labels = feather.read_table(COURSE_SAMPLE / "tier_b" / product / "labels.arrow").to_pandas()
    edges = labels[["lat_min", "lat_max", "lon_min", "lon_max"]].to_numpy(dtype=np.float64)
    for lattice in (step, 0.01):
        off_lattice = np.abs(edges / lattice - np.round(edges / lattice)) * lattice
        assert off_lattice.max() < 1e-5
    np.testing.assert_allclose(labels["dst_res_deg"], step, rtol=1e-6)
    assert labels["lat_min"].nunique() >= 3
