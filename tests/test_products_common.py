"""Offline scientific and contract tests for shared Tier B product ingestion."""

from __future__ import annotations

import hashlib
import tracemalloc
import weakref
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from fixtures.generate_fixtures import (
    assert_decoded_fixtures_equal,
    generate_fixtures,
)
from pydantic import ValidationError

from terraroute.data.contract import LABEL_COLUMNS, SweepExportReader, validate_pair_dataset
from terraroute.data.products import common as product_common
from terraroute.data.products import pilot, windows
from terraroute.data.products.common import (
    SpatialWindow,
    TierBEvent,
    TierBSweepWriter,
    cell_edges,
    compute_field_features,
    crop_window,
    overlap_weighted_average,
    shifted_edges,
)
from terraroute.data.products.imerg import decode_imerg
from terraroute.data.products.mrms import decode_mrms
from terraroute.manufactured import RectilinearGrid, conservative_regrid


def _field(values: np.ndarray, *, lat0: float = 30.0, lon0: float = -100.0) -> xr.DataArray:
    """Build a tiny regular product field whose coordinates are cell centres."""
    values = np.asarray(values, dtype=np.float64)
    ny, nx = values.shape
    return xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={
            "lat": lat0 + 0.25 * (np.arange(ny) + 0.5),
            "lon": lon0 + 0.25 * (np.arange(nx) + 0.5),
        },
        name="precipitation",
    )


def test_crop_window_selects_centres_and_preserves_rectilinear_coordinates():
    field = _field(np.arange(16).reshape(4, 4))
    window = SpatialWindow(
        region="middle",
        lat_min=30.25,
        lat_max=30.75,
        lon_min=-99.75,
        lon_max=-99.25,
    )

    cropped = crop_window(field, window)

    np.testing.assert_array_equal(cropped.values, np.array([[5.0, 6.0], [9.0, 10.0]]))
    np.testing.assert_allclose(cropped["lat"], [30.375, 30.625])
    np.testing.assert_allclose(cropped["lon"], [-99.625, -99.375])


def test_cell_edges_reconstruct_regular_cell_boundaries():
    np.testing.assert_allclose(cell_edges(np.array([0.5, 1.5, 2.5])), [0.0, 1.0, 2.0, 3.0])


def test_shifted_edges_anchor_finite_window_boundaries():
    native = np.arange(6.0)

    shifted = shifted_edges(native)

    # The finite window remains fully supported while every interior edge
    # receives the requested half-cell rightward offset.
    np.testing.assert_allclose(shifted, [0.0, 1.5, 2.5, 3.5, 4.5, 5.0])


def test_overlap_weighted_average_matches_hand_computed_quarter_cell_means():
    # Every destination cell is shifted half a cell in both axes and is
    # fully covered by four cells in this deliberately haloed source grid.
    source = RectilinearGrid(x_edges=np.arange(4.0), y_edges=np.arange(4.0))
    target = RectilinearGrid(
        x_edges=np.array([0.5, 1.5, 2.5]),
        y_edges=np.array([0.5, 1.5, 2.5]),
    )
    values = np.arange(1.0, 10.0).reshape(3, 3)

    actual = overlap_weighted_average(values, source, target)

    # [(1+2+4+5)/4, (2+3+5+6)/4; ...]
    expected = np.array([[3.0, 4.0], [6.0, 7.0]])
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)


def test_reference_operator_agrees_with_manufactured_conservative_regrid():
    native_edges = np.arange(6.0)
    target_edges = shifted_edges(native_edges)
    source = RectilinearGrid(x_edges=native_edges, y_edges=native_edges)
    target = RectilinearGrid(x_edges=target_edges, y_edges=target_edges)
    values = np.arange(25.0).reshape(5, 5)

    reference = overlap_weighted_average(values, source, target)
    measured = conservative_regrid(values, source, target)

    np.testing.assert_allclose(measured, reference, rtol=0.0, atol=1e-14)


def test_overlap_reference_rejects_destination_outside_source_support():
    source = RectilinearGrid(x_edges=np.arange(3.0), y_edges=np.arange(3.0))
    target = RectilinearGrid(
        x_edges=np.array([0.5, 1.5, 2.5]),
        y_edges=np.array([0.5, 1.5, 2.5]),
    )

    with pytest.raises(ValueError, match="cover"):
        overlap_weighted_average(np.ones((2, 2)), source, target)


def test_compute_field_features_reuses_the_synthetic_recipes():
    from terraroute.data.grid_ops import correlation_range_km

    field = np.array([[0.0, 0.0, 1.0], [0.0, 2.0, 4.0], [0.0, 3.0, 6.0]])
    mask = np.array([[True, False, True], [True, True, True], [False, True, True]])
    valid = field[mask]
    gy, gx = np.gradient(field)
    gradients = np.hypot(gy, gx)[mask]

    features = compute_field_features(field, mask, resolution_deg=0.25, lat_deg=30.0)

    assert features["gradient_p50"] == pytest.approx(np.percentile(gradients, 50))
    assert features["gradient_p95"] == pytest.approx(np.percentile(gradients, 95))
    assert features["zero_fraction"] == pytest.approx(np.mean(valid == 0.0))
    assert features["value_discreteness"] == pytest.approx(1.0 - np.unique(valid).size / valid.size)
    assert np.isfinite(features["variogram_range_km"])
    # There must remain one autocorrelation recipe: compute_field_features
    # reuses grid_ops.correlation_range_km rather than its own copy. Every
    # cell here is already finite, so the missing-value fill is a no-op and
    # calling the recipe directly on the same field must match exactly.
    assert features["variogram_range_km"] == pytest.approx(
        correlation_range_km(field, 0.25, lat_deg=30.0)
    )


def test_writer_reconstruction_features_come_from_coarse_not_fine_truth(tmp_path):
    # Every 2x2 block averages to the same 50.0, so the coarse source field
    # is perfectly flat (zero gradient, zero zero_fraction) while the fine
    # truth alternates sharply between 0.0 and 100.0 within every block
    # (large gradient, zero_fraction == 0.5).  This is the reconstruction
    # geometry the review flagged: item.reference (fine) and item.coarse
    # (block-averaged) differ materially, so an exported feature computed
    # from the wrong one is trivially distinguishable here.
    from terraroute.data.grid_ops import block_average

    fine = np.array(
        [
            [0.0, 100.0, 0.0, 100.0],
            [100.0, 0.0, 100.0, 0.0],
            [0.0, 100.0, 0.0, 100.0],
            [100.0, 0.0, 100.0, 0.0],
        ]
    )
    field = _field(fine)
    event = TierBEvent(
        product="mrms",
        region="feature-source-window",
        timestamp=datetime(2026, 8, 24, 3, tzinfo=UTC),
        geometry="reconstruction",
        field=field,
        units="mm/hr",
        variable="precipitation",
        fetch_identity="https://example.invalid/offline-fixture/feature-source",
        factor=2,
    )

    export = TierBSweepWriter(
        tmp_path / "feature-source-export",
        timing_repeats=1,
    ).write([event])
    labels = SweepExportReader(export).labels
    assert labels["config_id"].nunique() == 1
    # Features are identical across a config_id's method rows, so any one
    # row's values are the whole config's exported features.
    row = labels.iloc[0]

    coarse = block_average(fine, 2)
    source_resolution = 0.5  # native 0.25 deg spacing * factor 2
    target_resolution = 0.25
    from_coarse = compute_field_features(
        coarse, np.isfinite(coarse), source_resolution, lat_deg=30.5
    )
    from_fine = compute_field_features(fine, np.isfinite(fine), target_resolution, lat_deg=30.5)

    # The defect: features must come from the coarse field a user actually
    # holds before running any candidate, never from the fine truth.
    assert row["gradient_p95"] == pytest.approx(from_coarse["gradient_p95"])
    assert row["zero_fraction"] == pytest.approx(from_coarse["zero_fraction"])
    assert row["gradient_p95"] != pytest.approx(from_fine["gradient_p95"])
    assert row["zero_fraction"] != pytest.approx(from_fine["zero_fraction"])
    # Concretely: the coarse field is flat (zero gradient everywhere), the
    # fine field is not.
    assert from_coarse["gradient_p95"] == pytest.approx(0.0, abs=1e-12)
    assert from_fine["gradient_p95"] > 1.0
    assert from_coarse["zero_fraction"] == pytest.approx(0.0)
    assert from_fine["zero_fraction"] == pytest.approx(0.5)


def test_compute_field_features_handles_a_single_cell_wide_axis():
    # A coarse block-averaged field (now the features source -- see the
    # test above) can legitimately degenerate to one row or column, which
    # np.gradient cannot difference. That axis's gradient must be treated
    # as zero, not raise.
    row_field = np.array([[1.0, 2.0, 4.0]])
    row_mask = np.ones_like(row_field, dtype=bool)

    row_features = compute_field_features(row_field, row_mask, resolution_deg=0.5, lat_deg=30.0)

    assert np.isfinite(row_features["gradient_p95"])
    # Only the along-row (axis=1) gradient contributes; hand-computed via
    # np.gradient on the 1-D row.
    expected_row_gradient = np.hypot(np.gradient(row_field[0]), 0.0)
    assert row_features["gradient_p95"] == pytest.approx(np.percentile(expected_row_gradient, 95))

    col_field = row_field.T
    col_mask = np.ones_like(col_field, dtype=bool)
    col_features = compute_field_features(col_field, col_mask, resolution_deg=0.5, lat_deg=30.0)
    assert np.isfinite(col_features["gradient_p95"])


def test_tierb_event_identity_fields_cannot_change_after_validation():
    event = TierBEvent(
        product="mrms",
        region="immutable-window",
        timestamp=datetime(2026, 8, 24),
        geometry="shifted",
        field=_field(np.arange(16.0).reshape(4, 4)),
        units="mm/hr",
        variable="precipitation",
        fetch_identity="https://example.invalid/mrms/immutable",
    )

    with pytest.raises(ValidationError, match="frozen"):
        event.timestamp = datetime(2026, 8, 25)


def test_tierb_event_rejects_non_extensive_product_semantics():
    with pytest.raises(ValidationError, match="extensive"):
        TierBEvent(
            product="mrms",
            region="semantics-window",
            timestamp=datetime(2026, 8, 24),
            geometry="shifted",
            field=_field(np.arange(16.0).reshape(4, 4)),
            units="mm/hr",
            variable="precipitation",
            semantics="intensive",
            fetch_identity="https://example.invalid/mrms/semantics",
        )


def test_nan_safe_candidate_times_both_required_operator_passes(tmp_path, monkeypatch):
    calls: list[np.ndarray] = []
    peak_value_ref: weakref.ReferenceType[np.ndarray] | None = None

    def counting_operator(values, _source, _target):
        nonlocal peak_value_ref
        calls.append(np.array(values, copy=True))
        result = np.array(values, copy=True)
        if len(calls) == 2 * 3 + 1:
            peak_value_ref = weakref.ref(result)
        elif len(calls) == 2 * 3 + 2:
            # Peak instrumentation must model the live working set of the
            # two-pass candidate, not two isolated one-pass allocations.
            assert peak_value_ref is not None
            assert peak_value_ref() is not None
        return result

    monkeypatch.setitem(product_common._OPERATORS, "nearest", counting_operator)
    # The virtual clock exposes the number of operator executions inside each
    # timing interval without depending on noisy wall-clock thresholds.
    monkeypatch.setattr(product_common, "perf_counter", lambda: float(len(calls)))
    grid = RectilinearGrid.unit_square(2)
    writer = TierBSweepWriter(tmp_path / "timing-export", timing_repeats=3)

    measured = writer._measure_operator(
        "nearest",
        np.array([[1.0, np.nan], [3.0, 4.0]]),
        grid,
        grid,
    )

    # Each repeat includes the value pass and finite-support pass.  Two more
    # executions measure their combined peak, and one all-valid execution
    # independently measures geometric mapping.
    assert measured.runtime_s == 2.0
    assert len(calls) == 2 * writer.timing_repeats + 3
    np.testing.assert_array_equal(measured.geometrically_mapped, True)


def test_writer_reconstruction_round_trip_is_schema_06_and_fetch_identified(tmp_path):
    field = _field(
        np.array(
            [
                [0.0, 0.0, 1.0, 2.0],
                [0.0, 1.0, 2.0, 4.0],
                [1.0, 2.0, 4.0, 8.0],
                [2.0, 4.0, 8.0, 16.0],
            ]
        )
    )
    fetch_identity = "https://example.invalid/offline-fixture/reconstruction"
    event = TierBEvent(
        product="imerg",
        region="southern-plains",
        timestamp=datetime(2026, 8, 24, tzinfo=UTC),
        geometry="reconstruction",
        field=field,
        units="mm/day",
        variable="precipitation",
        fetch_identity=fetch_identity,
        factor=2,
    )

    export = TierBSweepWriter(
        tmp_path / "tierb-export",
        sweep_id="tierb-offline-test",
        timing_repeats=1,
    ).write([event])
    reader = SweepExportReader(export)

    assert reader.manifest.schema_version == "0.6"
    assert reader.manifest.n_configs == 1
    assert reader.manifest.n_methods == 3
    assert reader.manifest.n_label_rows == 3
    assert (
        reader.manifest.provenance.suite_digest
        == hashlib.sha256(fetch_identity.encode("utf-8")).hexdigest()
    )
    assert "reconstruction" in reader.manifest.notes.lower()
    assert list(reader.labels.columns) == list(LABEL_COLUMNS)
    assert set(reader.labels["method"]) == {"nearest", "bilinear", "conservative"}
    assert set(reader.labels["reference_provenance"]) == {"product-self-reference"}
    assert set(reader.labels["accuracy_discrimination"]) == {"discriminating"}
    assert np.isfinite(
        reader.labels[
            [
                "rmse",
                "mae",
                "bias",
                "conservation_defect_rel",
                "variance_ratio",
                "runtime_s",
                "peak_mem_mb",
            ]
        ].to_numpy()
    ).all()

    pairs = list(reader.iter_pairs())
    assert len(pairs) == 1
    _, pair = pairs[0]
    validate_pair_dataset(pair, str(pair.attrs["config_id"]), schema_version="0.6")
    assert pair["coarse"].shape == (2, 2)
    assert pair["fine_truth"].shape == (4, 4)
    assert pair["mask"].dtype == np.bool_


def test_writer_shifted_geometry_marks_only_conservative_as_vacuous(tmp_path):
    field = _field(
        np.array(
            [
                [0.0, 0.0, 1.0, 3.0],
                [0.0, 2.0, 4.0, 8.0],
                [1.0, 3.0, 9.0, 16.0],
                [2.0, 7.0, 14.0, 25.0],
            ]
        )
    )
    event = TierBEvent(
        product="mrms",
        region="shifted-window",
        timestamp=datetime(2026, 8, 24, 1, tzinfo=UTC),
        geometry="shifted",
        field=field,
        units="mm/hr",
        variable="precipitation",
        fetch_identity="https://example.invalid/offline-fixture/shifted",
        factor=1,
    )

    export = TierBSweepWriter(
        tmp_path / "shifted-export",
        sweep_id="tierb-shifted-test",
        timing_repeats=1,
    ).write([event])
    reader = SweepExportReader(export)

    labels = reader.labels.set_index("method")
    assert labels.loc["conservative", "accuracy_discrimination"] == ("vacuous-exact-agreement")
    assert set(labels.loc[["nearest", "bilinear"], "accuracy_discrimination"]) == {"discriminating"}
    assert set(labels["reference_provenance"]) == {"product-self-reference"}

    _, pair = next(reader.iter_pairs())
    source = RectilinearGrid(
        x_edges=cell_edges(pair["lon_src"].values),
        y_edges=cell_edges(pair["lat_src"].values),
    )
    target = RectilinearGrid(
        x_edges=shifted_edges(source.x_edges),
        y_edges=shifted_edges(source.y_edges),
    )
    np.testing.assert_allclose(pair["lon"], target.x_centers)
    np.testing.assert_allclose(pair["lat"], target.y_centers)
    expected_reference = overlap_weighted_average(pair["coarse"].values, source, target)
    measured_conservative = conservative_regrid(pair["coarse"].values, source, target)

    np.testing.assert_allclose(pair["fine_truth"], expected_reference, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(measured_conservative, expected_reference, rtol=0.0, atol=1e-14)
    np.testing.assert_array_equal(pair["mask"], np.isfinite(expected_reference))
    np.testing.assert_allclose(
        pair["lon_bounds"], np.column_stack((target.x_edges[:-1], target.x_edges[1:]))
    )
    np.testing.assert_allclose(
        pair["lat_bounds"], np.column_stack((target.y_edges[:-1], target.y_edges[1:]))
    )
    assert labels.loc["conservative", "rmse"] == pytest.approx(0.0, abs=1e-14)


def test_writer_distinguishes_nan_bleed_from_geometric_unmapping(tmp_path):
    values = np.arange(16.0).reshape(4, 4)
    values[0, 0] = np.nan
    event = TierBEvent(
        product="mrms",
        region="missing-window",
        timestamp=datetime(2026, 8, 24, 2, tzinfo=UTC),
        geometry="reconstruction",
        field=_field(values),
        units="mm/hr",
        variable="precipitation",
        fetch_identity="https://example.invalid/offline-fixture/missing",
        factor=2,
    )

    export = TierBSweepWriter(
        tmp_path / "missing-export",
        timing_repeats=1,
    ).write([event])
    labels = SweepExportReader(export).labels

    # The target lies wholly inside the source grid, so the missing coarse
    # block is source-sentinel propagation, never geometric unmapping.
    np.testing.assert_array_equal(labels["unmapped_target_frac"], 0.0)
    assert (labels["nan_bleed_count"] > 0).all()


def test_writer_config_ids_include_hour_and_normalize_to_utc(tmp_path):
    field = _field(np.arange(16.0).reshape(4, 4))
    common = {
        "product": "mrms",
        "region": "hourly-window",
        "geometry": "reconstruction",
        "field": field,
        "units": "mm/hr",
        "variable": "precipitation",
        "factor": 2,
    }
    events = [
        TierBEvent(
            **common,
            timestamp=datetime(2026, 8, 24, tzinfo=UTC),
            fetch_identity="https://example.invalid/mrms/hour-00",
        ),
        TierBEvent(
            **common,
            # This is 01:00 UTC on the same archive date.
            timestamp=datetime(
                2026,
                8,
                23,
                20,
                tzinfo=timezone(timedelta(hours=-5)),
            ),
            fetch_identity="https://example.invalid/mrms/hour-01",
        ),
    ]

    export = TierBSweepWriter(
        tmp_path / "hourly-export",
        timing_repeats=1,
    ).write(events)

    assert set(SweepExportReader(export).labels["config_id"]) == {
        "tierb-mrms-hourly-window-20260824t000000z-reconstruction-f2",
        "tierb-mrms-hourly-window-20260824t010000z-reconstruction-f2",
    }


def test_writer_records_an_event_index_sidecar_for_family_splitting(tmp_path):
    field = _field(np.arange(16.0).reshape(4, 4))
    events = [
        TierBEvent(
            product="mrms",
            region="southern-plains",
            timestamp=datetime(2026, 8, 24, tzinfo=UTC),
            geometry="reconstruction",
            field=field,
            units="mm/hr",
            variable="precipitation",
            fetch_identity="https://example.invalid/mrms/event-a",
            factor=2,
        ),
        TierBEvent(
            product="imerg",
            region="gulf-coast",
            timestamp=datetime(2026, 1, 3, 12, tzinfo=UTC),
            geometry="shifted",
            field=field,
            units="mm/day",
            variable="precipitation",
            fetch_identity="https://example.invalid/imerg/event-b",
        ),
    ]

    export = TierBSweepWriter(tmp_path / "event-index-export", timing_repeats=1).write(events)

    import json

    event_index = json.loads((export / "event_index.json").read_text())
    labels = SweepExportReader(export).labels
    assert set(event_index) == set(labels["config_id"])
    assert event_index["tierb-mrms-southern-plains-20260824t000000z-reconstruction-f2"] == {
        "product": "mrms",
        "region": "southern-plains",
        "event_timestamp": "2026-08-24T00:00:00+00:00",
        "geometry": "reconstruction",
    }
    assert event_index["tierb-imerg-gulf-coast-20260103t120000z-shifted"] == {
        "product": "imerg",
        "region": "gulf-coast",
        "event_timestamp": "2026-01-03T12:00:00+00:00",
        "geometry": "shifted",
    }


def test_writer_requires_the_complete_design_method_set(tmp_path):
    with pytest.raises(ValueError, match="exactly nearest, bilinear, and conservative"):
        TierBSweepWriter(tmp_path / "partial", methods=("conservative",))


def test_writer_does_not_publish_a_partial_export(tmp_path, monkeypatch):
    field = _field(np.arange(16.0).reshape(4, 4))
    event = TierBEvent(
        product="mrms",
        region="atomic-window",
        timestamp=datetime(2026, 8, 24, tzinfo=UTC),
        geometry="shifted",
        field=field,
        units="mm/hr",
        variable="precipitation",
        fetch_identity="https://example.invalid/mrms/atomic",
    )
    export = tmp_path / "atomic-export"

    def fail_to_write_labels(*_args, **_kwargs):
        raise RuntimeError("synthetic label failure")

    monkeypatch.setattr(
        "terraroute.data.products.common.write_labels",
        fail_to_write_labels,
    )

    with pytest.raises(RuntimeError, match="synthetic label failure"):
        TierBSweepWriter(export, timing_repeats=1).write([event])

    assert not export.exists()
    assert not list(tmp_path.glob(".atomic-export.*"))


def test_writer_preserves_a_preexisting_tracemalloc_session(tmp_path):
    if tracemalloc.is_tracing():
        pytest.skip("the test runner already owns the process-global trace")

    event = TierBEvent(
        product="mrms",
        region="traced-window",
        timestamp=datetime(2026, 8, 24, tzinfo=UTC),
        geometry="shifted",
        field=_field(np.arange(16.0).reshape(4, 4)),
        units="mm/hr",
        variable="precipitation",
        fetch_identity="https://example.invalid/mrms/traced",
    )
    export = tmp_path / "traced-export"

    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="tracemalloc.*inactive"):
            TierBSweepWriter(export, timing_repeats=1).write([event])
        assert tracemalloc.is_tracing()
    finally:
        tracemalloc.stop()

    assert not export.exists()


def test_geometry_siblings_must_contain_the_same_decoded_observation(tmp_path):
    common = {
        "product": "mrms",
        "region": "same-key-window",
        "timestamp": datetime(2026, 8, 24),
        "units": "mm/hr",
        "variable": "precipitation",
        "fetch_identity": "https://example.invalid/mrms/same-key",
    }
    events = [
        TierBEvent(
            **common,
            geometry="shifted",
            factor=1,
            field=_field(np.arange(16.0).reshape(4, 4)),
        ),
        TierBEvent(
            **common,
            geometry="reconstruction",
            factor=2,
            field=_field(np.arange(16.0).reshape(4, 4) + 1.0),
        ),
    ]

    with pytest.raises(ValueError, match="same physical observation"):
        TierBSweepWriter(tmp_path / "mismatched-siblings", timing_repeats=1).write(events)


def test_binary_fixtures_can_be_reconstructed_offline(tmp_path):
    """Keep the course-safe samples reproducible without pinning encoder bytes."""

    generate_fixtures(tmp_path)

    assert_decoded_fixtures_equal(tmp_path, Path(__file__).parent / "fixtures")


@pytest.mark.parametrize(
    ("product", "fixture_name", "decoder", "units"),
    [
        ("imerg", "imerg_daily_v07_tiny.nc4", decode_imerg, "mm/day"),
        ("mrms", "mrms_qpe_tiny.grib2.gz", decode_mrms, "mm/hr"),
    ],
    ids=("imerg-hdf5", "mrms-grib2"),
)
def test_real_container_fixture_decodes_through_pair_and_labels(
    tmp_path, product, fixture_name, decoder, units
):
    fixture = Path(__file__).parent / "fixtures" / fixture_name
    # Keep a finite 3x2 portion so this test isolates container-to-contract
    # integration; the product decode tests separately retain and assert the
    # fixture's missing sentinel.
    field = decoder(fixture.read_bytes()).isel(lon=slice(2, None))
    event = TierBEvent(
        product=product,
        region="fixture-window",
        timestamp=datetime(2026, 8, 24, tzinfo=UTC),
        geometry="shifted",
        field=field,
        units=units,
        variable="precipitation",
        fetch_identity=f"fixture://{fixture_name}",
        factor=1,
    )

    export = TierBSweepWriter(
        tmp_path / f"{product}-fixture-export",
        sweep_id=f"tierb-{product}-fixture-test",
        timing_repeats=1,
    ).write([event])
    reader = SweepExportReader(export)

    assert reader.manifest.schema_version == "0.6"
    assert len(reader.labels) == 3
    assert set(reader.labels["reference_provenance"]) == {"product-self-reference"}
    _, pair = next(reader.iter_pairs())
    validate_pair_dataset(pair, str(pair.attrs["config_id"]), schema_version="0.6")
    assert pair["coarse"].shape == field.shape
    assert pair["fine_truth"].shape == field.shape


def _efold_lag_of_sinusoid(period: int) -> int:
    autocorrelation = np.cos(2.0 * np.pi * np.arange(period) / period)
    return int(np.argmax(autocorrelation < 1.0 / np.e))


def test_writer_variogram_range_is_ground_distance_at_the_window_latitude(tmp_path):
    from terraroute.data.grid_ops import KM_PER_DEG

    fine_period = 64
    fine = np.tile(2.0 + np.sin(2.0 * np.pi * np.arange(2 * fine_period) / fine_period), (8, 1))
    field = _field(fine, lat0=30.0)
    event = TierBEvent(
        product="mrms",
        region="latitude-window",
        timestamp=datetime(2026, 8, 24, 3, tzinfo=UTC),
        geometry="reconstruction",
        field=field,
        units="mm/hr",
        variable="precipitation",
        fetch_identity="https://example.invalid/offline-fixture/latitude-window",
        factor=2,
    )

    export = TierBSweepWriter(tmp_path / "latitude-export", timing_repeats=1).write([event])
    row = SweepExportReader(export).labels.iloc[0]

    coarse_period = fine_period // 2
    efold_lag = _efold_lag_of_sinusoid(coarse_period)
    source_res_deg = 2 * 0.25
    centre_lat_deg = 0.5 * (float(field["lat"].min()) + float(field["lat"].max()))
    expected_km = efold_lag * source_res_deg * KM_PER_DEG * np.cos(np.radians(centre_lat_deg))
    assert row["variogram_range_km"] == pytest.approx(expected_km, rel=1e-3)


def _shifted_event(region: str, field: xr.DataArray, product: str = "imerg") -> TierBEvent:
    return TierBEvent(
        product=product,
        region=region,
        timestamp=datetime(2026, 8, 24, tzinfo=UTC),
        geometry="shifted",
        field=field,
        units="mm/hr",
        variable="precipitation",
        fetch_identity=f"https://example.invalid/{product}/{region}",
    )


def _coordinate_field(lat: np.ndarray, lon: np.ndarray) -> xr.DataArray:
    return xr.DataArray(
        np.ones((lat.size, lon.size)), dims=("lat", "lon"), coords={"lat": lat, "lon": lon}
    )


def test_writer_refuses_a_field_whose_longitude_edges_span_the_globe(tmp_path):
    field = _coordinate_field(30.0 + 0.25 * (np.arange(4) + 0.5), -175.0 + 10.0 * np.arange(36))
    event = _shifted_event("globe", field)
    writer = TierBSweepWriter(tmp_path / "globe", timing_repeats=1)

    with pytest.raises(ValueError, match="no periodic longitude"):
        writer.write([event])
    assert not (tmp_path / "globe").exists()


def test_writer_refuses_a_global_grid_before_any_operator_runs(tmp_path, monkeypatch):
    calls = []

    def recording_operator(values, _source, _target):
        calls.append(values)
        return np.array(values, copy=True)

    for method in list(product_common._OPERATORS):
        monkeypatch.setitem(product_common._OPERATORS, method, recording_operator)
    field = _coordinate_field(30.0 + 0.25 * (np.arange(4) + 0.5), -175.0 + 10.0 * np.arange(36))
    writer = TierBSweepWriter(tmp_path / "globe", timing_repeats=1)

    with pytest.raises(ValueError, match="no periodic longitude"):
        writer.write([_shifted_event("globe", field)])
    assert calls == []


def test_writer_refuses_a_global_grid_in_reconstruction_geometry(tmp_path):
    field = _coordinate_field(30.0 + 0.25 * (np.arange(4) + 0.5), -175.0 + 10.0 * np.arange(36))
    event = _shifted_event("globe", field).model_copy(
        update={"geometry": "reconstruction", "factor": 2}
    )
    writer = TierBSweepWriter(tmp_path / "globe", timing_repeats=1)

    with pytest.raises(ValueError, match="no periodic longitude"):
        writer.write([event])
    assert not (tmp_path / "globe").exists()


@pytest.mark.parametrize("pole", [90.0, -90.0], ids=["north", "south"])
def test_writer_refuses_a_field_whose_latitude_edges_reach_a_pole(tmp_path, pole):
    lat = np.sort(np.sign(pole) * (89.0 + 0.25 * (np.arange(4) + 0.5)))
    event = _shifted_event("polar", _coordinate_field(lat, -100.0 + 0.25 * (np.arange(4) + 0.5)))
    writer = TierBSweepWriter(tmp_path / "polar", timing_repeats=1)

    with pytest.raises(ValueError, match="no pole handling"):
        writer.write([event])
    assert not (tmp_path / "polar").exists()


@pytest.mark.parametrize(
    ("lat", "lon", "message"),
    [
        (
            30.0 + 0.1 * (np.arange(4) + 0.5),
            -179.95 + 0.1 * np.arange(3600),
            "no periodic longitude",
        ),
        (
            -89.95 + 0.1 * np.arange(1800),
            -100.0 + 0.1 * (np.arange(4) + 0.5),
            "no pole handling",
        ),
    ],
    ids=["seam", "poles"],
)
def test_writer_refuses_a_global_imerg_grid_stored_as_float32(tmp_path, lat, lon, message):
    field = _coordinate_field(lat.astype(np.float32), lon.astype(np.float32))
    event = _shifted_event("imerg-globe", field)
    writer = TierBSweepWriter(tmp_path / "imerg", timing_repeats=1)

    with pytest.raises(ValueError, match=message):
        writer.write([event])
    assert not (tmp_path / "imerg").exists()


_PRODUCT_LATTICES = {
    "imerg": (0.1, -89.95, -179.95, np.float32),
    "mrms": (0.01, 20.005, -129.995, np.float64),
}


def _lattice_around(window: SpatialWindow, product: str) -> xr.DataArray:
    spacing, lat_origin, lon_origin, dtype = _PRODUCT_LATTICES[product]

    def axis(origin: float, low: float, high: float) -> np.ndarray:
        first = int(np.ceil((low - 1.0 - origin) / spacing))
        last = int(np.floor((high + 1.0 - origin) / spacing))
        return (origin + spacing * np.arange(first, last + 1)).astype(dtype)

    lat = axis(lat_origin, window.lat_min, window.lat_max)
    lon = axis(lon_origin, window.lon_min, window.lon_max)
    return _coordinate_field(lat, lon)


@pytest.mark.parametrize("product", ["imerg", "mrms"])
@pytest.mark.parametrize(
    "window",
    [*pilot.REGISTERED_WINDOWS, *windows.proposed_windows().values()],
    ids=lambda window: window.region,
)
def test_writer_prepares_every_registered_window_on_each_product_lattice(tmp_path, window, product):
    cropped = crop_window(_lattice_around(window, product), window)
    writer = TierBSweepWriter(tmp_path / product, timing_repeats=1)

    prepared = writer._prepare_event(_shifted_event(window.region, cropped, product))

    assert prepared.mask.all()
    assert prepared.config_id.startswith(f"tierb-{product}-")


@pytest.mark.parametrize(
    ("lat", "lon"),
    [
        pytest.param(
            30.0 + 0.1 * (np.arange(4) + 0.5),
            -179.95 + 0.1 * np.arange(3599),
            id="one-column-short",
            marks=pytest.mark.slow,
        ),
        pytest.param(
            -89.85 + 0.1 * np.arange(1798),
            -100.0 + 0.1 * (np.arange(4) + 0.5),
            id="one-row-short-at-each-pole",
        ),
    ],
)
def test_writer_prepares_a_float32_grid_one_cell_short_of_the_limit(tmp_path, lat, lon):
    field = _coordinate_field(lat.astype(np.float32), lon.astype(np.float32))
    writer = TierBSweepWriter(tmp_path / "almost-global", timing_repeats=1)

    prepared = writer._prepare_event(_shifted_event("almost-global", field))

    assert prepared.mask.all()
