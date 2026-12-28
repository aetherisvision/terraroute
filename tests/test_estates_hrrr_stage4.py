"""Offline Wave-1 estate tests for HRRR, Stage IV, dry/flat QC, and sharded Schema 0.8."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pytest

from terraroute.data.contract import LABEL_COLUMNS_08, MAX_ESTATE_OBJECTS, SweepExportReader
from terraroute.data.products.hrrr_stage4 import (
    HRRR_DATUM,
    STAGE4_DATUM,
    normalize_hrrr_fields,
    normalize_stage4_field,
)
from terraroute.study.estates.cases import Geometry
from terraroute.study.estates.hrrr_stage4_cases import (
    HRRR_WAVE1_GEOMETRIES,
    STAGE4_WAVE1_GEOMETRIES,
    hrrr_cases_for_hour,
    hrrr_cases_from_bundle,
    stage4_cases_for_hour,
    stage4_cases_from_field,
    write_wave1_sharded_estate,
)
from terraroute.study.holdout import HeldOutDataError
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, proposed_wave1_manifest
from terraroute.study.operators.projected import ProjectedGrid
from terraroute.study.operators.vector import rotate_earth_to_grid


def _guard() -> Wave1HoldoutGuard:
    return Wave1HoldoutGuard(proposed_wave1_manifest())


def _dev_window(guard: Wave1HoldoutGuard, region: str = "wave1-dev-southern-plains"):
    return next(w for w in guard.manifest.development_regions if w.region == region)


def _never(*_args):
    raise AssertionError("opener must not be called when Wave1HoldoutGuard refuses")


def _make_hrrr_bundle(window, *, nx: int = 24, ny: int = 24, night_dswrf: bool = False):
    grid = ProjectedGrid.hrrr_lcc(
        nx=nx,
        ny=ny,
        dx_m=4000.0,
        dy_m=4000.0,
        lon1_deg=window.lon_min + 0.05,
        lat1_deg=window.lat_min + 0.05,
    )
    y = np.linspace(0.0, 2.0 * np.pi, ny)[:, None]
    x = np.linspace(0.0, 2.0 * np.pi, nx)[None, :]
    u_east = 10.0 + 4.0 * np.sin(y) + 2.0 * np.cos(x)
    v_north = -3.0 + 3.0 * np.cos(y) - 1.5 * np.sin(x)
    u_grid, v_grid = rotate_earth_to_grid(u_east, v_north, grid.meridian_convergence_deg())
    if night_dswrf:
        dswrf = np.zeros((ny, nx), dtype=np.float64)
    else:
        dswrf = 450.0 + 180.0 * np.sin(0.5 * y) * np.cos(0.5 * x)
    return normalize_hrrr_fields(
        u_grid,
        v_grid,
        dswrf,
        grid,
        uv_relative_to_grid=True,
        rotate_winds_to_earth=True,
        timestamp=datetime(2025, 5, 6, 18, tzinfo=UTC),
        identity="https://example.invalid/hrrr/2025050618",
    )


def _make_stage4_field(window, *, nx: int = 24, ny: int = 24, all_dry: bool = False):
    grid = ProjectedGrid.stage4_polar_stereographic(
        nx=nx,
        ny=ny,
        dx_m=4762.5,
        dy_m=4762.5,
        lon1_deg=window.lon_min + 0.05,
        lat1_deg=window.lat_min + 0.05,
    )
    if all_dry:
        precip = np.zeros((ny, nx), dtype=np.float64)
    else:
        y = np.linspace(-1.0, 1.0, ny)[:, None]
        x = np.linspace(-1.0, 1.0, nx)[None, :]
        precip = np.maximum(0.0, 14.0 * np.exp(-3.0 * (x * x + y * y)) - 1.5)
    return normalize_stage4_field(
        precip,
        grid,
        timestamp=datetime(2025, 5, 6, 18, tzinfo=UTC),
        identity="https://example.invalid/stage4/2025050618",
    )


def test_hrrr_and_stage4_refuse_held_out_blocks_and_buffer_before_fetch(tmp_path):
    guard = _guard()
    held_win = guard.manifest.held_out_regions[0]
    dev_win = _dev_window(guard)

    # Held-out spatial block refused before any network call.
    with pytest.raises(HeldOutDataError, match="held-out"):
        hrrr_cases_for_hour(
            guard,
            held_win,
            datetime(2025, 5, 6, 18, tzinfo=UTC),
            tmp_path,
            idx_opener=_never,
            range_opener=_never,
        )
    with pytest.raises(HeldOutDataError, match="held-out"):
        stage4_cases_for_hour(
            guard,
            held_win,
            datetime(2025, 5, 6, 18, tzinfo=UTC),
            tmp_path,
            opener=_never,
        )

    # 7-day buffer before held-out year 2026 refused (2025-12-28 is 4 days before 2026-01-01).
    with pytest.raises(HeldOutDataError, match="temporal gap buffer"):
        hrrr_cases_for_hour(
            guard,
            dev_win,
            datetime(2025, 12, 28, 12, tzinfo=UTC),
            tmp_path,
            idx_opener=_never,
            range_opener=_never,
        )
    with pytest.raises(HeldOutDataError, match="2026"):
        stage4_cases_for_hour(
            guard,
            dev_win,
            datetime(2026, 2, 1, 0, tzinfo=UTC),
            tmp_path,
            opener=_never,
        )


def test_hrrr_nighttime_dswrf_and_dry_stage4_are_flagged_separately_from_active():
    guard = _guard()
    win = _dev_window(guard)
    ts = datetime(2025, 5, 6, 6, tzinfo=UTC)
    geoms = (Geometry("coarsening", factor=2), Geometry("refinement", factor=2))

    # HRRR at night: winds active, DSWRF == 0 -> DSWRF separated into dry_or_flat_cases.
    bundle = _make_hrrr_bundle(win, nx=16, ny=16, night_dswrf=True)
    hrrr_batch = hrrr_cases_from_bundle(
        guard, win, ts, bundle, bundle.identity, geometries=geoms
    )
    assert len(hrrr_batch.active_cases) == 2
    assert len(hrrr_batch.dry_or_flat_cases) == 2
    assert {c.variable for c in hrrr_batch.active_cases} == {"wind_10m"}
    assert {c.variable for c in hrrr_batch.dry_or_flat_cases} == {"DSWRF"}
    assert all(c.attributes["is_active"] == 1 for c in hrrr_batch.active_cases)
    assert all(c.attributes["is_active"] == 0 for c in hrrr_batch.dry_or_flat_cases)
    assert all(c.attributes["is_flat"] == 1 for c in hrrr_batch.dry_or_flat_cases)
    assert hrrr_batch.summary()["active"] == 2 and hrrr_batch.summary()["dry_or_flat"] == 2

    # Stage IV all-dry scene -> all cases separated into dry_or_flat_cases.
    dry_st4 = _make_stage4_field(win, nx=16, ny=16, all_dry=True)
    st4_batch = stage4_cases_from_field(
        guard, win, ts, dry_st4, dry_st4.identity, geometries=geoms
    )
    assert len(st4_batch.active_cases) == 0
    assert len(st4_batch.dry_or_flat_cases) == 2
    assert all(c.attributes["activity_class"] == "all_dry" for c in st4_batch.dry_or_flat_cases)
    assert all(c.attributes["is_all_dry"] == 1 for c in st4_batch.dry_or_flat_cases)


def test_hrrr_and_stage4_write_sharded_schema_08_estates_under_500_objects(tmp_path):
    guard = _guard()
    win = _dev_window(guard)
    ts = datetime(2025, 5, 6, 18, tzinfo=UTC)

    # 1. Active HRRR estate (winds + DSWRF across all Wave-1 geometries including 2x/4x/8x).
    bundle = _make_hrrr_bundle(win, nx=24, ny=24, night_dswrf=False)
    hrrr_batch = hrrr_cases_from_bundle(
        guard, win, ts, bundle, bundle.identity, geometries=HRRR_WAVE1_GEOMETRIES
    )
    assert len(hrrr_batch.active_cases) == 12 and len(hrrr_batch.dry_or_flat_cases) == 0

    hrrr_dir = write_wave1_sharded_estate(
        tmp_path / "hrrr-estate-08",
        hrrr_batch.active_cases,
        sweep_id="wave1-hrrr-test",
        generator="hrrr_stage4_cases",
        cases_per_shard=4,
        rows_per_label_shard=12,
    )
    hrrr_files = [p for p in hrrr_dir.rglob("*") if p.is_file()]
    assert len(hrrr_files) < MAX_ESTATE_OBJECTS

    hrrr_reader = SweepExportReader(hrrr_dir)
    assert hrrr_reader.manifest.schema_version == "0.8"
    assert hrrr_reader.manifest.storage_format == "sharded-parquet-nc"
    assert list(hrrr_reader.labels.columns) == list(LABEL_COLUMNS_08)
    assert set(hrrr_reader.labels["semantics"]) == {"vector", "flux_extensive"}
    assert set(hrrr_reader.labels["src_datum"]) == {HRRR_DATUM}
    assert all("+nadgrids=@null" in crs for crs in set(hrrr_reader.labels["src_crs"]))
    vec_rows = hrrr_reader.labels[hrrr_reader.labels["semantics"] == "vector"]
    assert np.isfinite(
        vec_rows[["vector_rmse", "vector_curl_rmse", "vector_divergence_rmse", "nrmse"]].to_numpy()
    ).all()
    index_json = json.loads((hrrr_dir / "event_index.json").read_text())
    assert all(entry["is_active"] == 1 for entry in index_json.values())

    # 2. Active Stage IV estate (flux_extensive, mm, Polar Stereo +nadgrids=@null).
    st4 = _make_stage4_field(win, nx=24, ny=24, all_dry=False)
    st4_batch = stage4_cases_from_field(
        guard, win, ts, st4, st4.identity, geometries=STAGE4_WAVE1_GEOMETRIES
    )
    assert len(st4_batch.active_cases) == 6 and len(st4_batch.dry_or_flat_cases) == 0

    st4_dir = write_wave1_sharded_estate(
        tmp_path / "stage4-estate-08",
        st4_batch.active_cases,
        sweep_id="wave1-stage4-test",
        generator="hrrr_stage4_cases",
        cases_per_shard=3,
    )
    st4_files = [p for p in st4_dir.rglob("*") if p.is_file()]
    assert len(st4_files) < MAX_ESTATE_OBJECTS

    st4_reader = SweepExportReader(st4_dir)
    assert st4_reader.manifest.schema_version == "0.8"
    assert set(st4_reader.labels["semantics"]) == {"flux_extensive"}
    assert set(st4_reader.labels["units"]) == {"mm"}
    assert set(st4_reader.labels["src_datum"]) == {STAGE4_DATUM}
    assert all("+nadgrids=@null" in crs for crs in set(st4_reader.labels["src_crs"]))
    assert set(st4_reader.labels["operation_direction"]) == {
        "same_scale_shift",
        "coarsening",
        "refinement",
    }
    for cfg_id in st4_reader.config_ids():
        ds = st4_reader.load_pair(cfg_id)
        assert ds.attrs["activity_class"] == "active"
