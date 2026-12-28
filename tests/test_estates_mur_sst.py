"""Offline coastal/frontal MUR SST estate tests: 4x/8x, FRACAREA vs DESTAREA, Schema 0.8."""

from __future__ import annotations

import io
import json
from datetime import UTC, date, datetime

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from terraroute.data.contract import (
    LABEL_COLUMNS_08,
    MAX_ESTATE_OBJECTS,
    SweepExportReader,
)
from terraroute.data.products.mur_sst import (
    EARTHDATA_TOKEN_ENV,
    MASK_LAND,
    MASK_OPEN_OCEAN,
    PRODUCT_ID,
    QUANTITY_CLASS,
    UNITS,
    RegionalBounds,
    wave1_mur_sst_development_windows,
)
from terraroute.study.estates.cases import Geometry
from terraroute.study.estates.mur_sst_cases import (
    ESTATE,
    MUR_SST_EVAL_METHODS,
    MUR_SST_FACTORS,
    MUR_SST_GEOMETRIES,
    MUR_SST_MASK_POLICIES,
    build_mur_sst_cases,
    cases_for_day,
    classify_mur_sst_regime,
    compare_fracarea_vs_destarea,
    evaluate_mur_sst_suite,
    masked_spherical_overlap_average,
    write_mur_sst_estate,
)
from terraroute.study.holdout_wave1 import (
    HeldOutDataError,
    Wave1HoldoutGuard,
    proposed_wave1_manifest,
)
from terraroute.study.operators.geographic import GeoGrid

pytest.importorskip("xesmf")

DEV_TIMESTAMP = datetime(2025, 7, 15, 0, 0, tzinfo=UTC)
DEV_DAY = date(2025, 7, 15)
GRANULE = "G2999000042-POCLOUD"


def _guard() -> Wave1HoldoutGuard:
    return Wave1HoldoutGuard(proposed_wave1_manifest())


def _coastal_sst_field(
    *,
    lat_min: float = 38.6,
    lon_min: float = -124.8,
    ny: int = 48,
    nx: int = 48,
    step: float = 0.01,
    land_start_col: int | None = 36,
    frontal: bool = True,
    constant_k: float | None = None,
) -> xr.DataArray:
    """Deterministic offline MUR SST 0.01-deg scene with optional coastline and thermal front."""
    lat = lat_min + (np.arange(ny) + 0.5) * step
    lon = lon_min + (np.arange(nx) + 0.5) * step
    lon2d, lat2d = np.meshgrid(lon, lat)

    if constant_k is not None:
        sst = np.full((ny, nx), float(constant_k), dtype=np.float64)
    elif frontal:
        # Strong Gulf-Stream / upwelling-style thermal front (~4 K over ~20 km -> > 0.1 K/km).
        lat_mid = float(lat.mean())
        lon_mid = float(lon.mean())
        front_coord = (lat2d - lat_mid) + 0.4 * (lon2d - lon_mid)
        sst = (
            290.5
            + 2.4 * np.tanh(front_coord / 0.06)
            + 0.4 * np.cos(14.0 * (lat2d - lat_min)) * np.sin(12.0 * (lon2d - lon_min))
        )
    else:
        # Gentle open-ocean SST field (< 0.01 K/km).
        sst = (
            291.0
            + 0.04 * np.sin(3.0 * (lat2d - lat_min))
            + 0.03 * np.cos(3.0 * (lon2d - lon_min))
        )

    ocean_mask = np.ones((ny, nx), dtype=bool)
    if land_start_col is not None:
        ocean_mask[:, land_start_col:] = False
        sst = np.where(ocean_mask, sst, np.nan)

    return xr.DataArray(
        sst,
        dims=("lat", "lon"),
        coords={
            "lat": ("lat", lat, {"standard_name": "latitude", "units": "degrees_north"}),
            "lon": ("lon", lon, {"standard_name": "longitude", "units": "degrees_east"}),
            "ocean_mask": (("lat", "lon"), ocean_mask),
        },
        name="analysed_sst",
        attrs={
            "units": UNITS,
            "quantity_class": QUANTITY_CLASS,
            "semantics": QUANTITY_CLASS,
            "product": PRODUCT_ID,
        },
    )


def _hdf5_from_da(da: xr.DataArray) -> bytes:
    buf = io.BytesIO()
    vals = np.asarray(da.values, dtype=np.float64)
    mask = np.where(np.isfinite(vals), MASK_OPEN_OCEAN, MASK_LAND).astype(np.int8)
    filled = np.where(np.isfinite(vals), vals, -999.0)
    with h5py.File(buf, "w") as handle:
        handle.create_dataset("lat", data=np.asarray(da["lat"].values, dtype=np.float64))
        handle.create_dataset("lon", data=np.asarray(da["lon"].values, dtype=np.float64))
        ds = handle.create_dataset("analysed_sst", data=filled[None, :, :])
        ds.attrs["units"] = "kelvin"
        ds.attrs["_FillValue"] = np.float64(-999.0)
        ds.attrs["DimensionNames"] = "time,lat,lon"
        mds = handle.create_dataset("mask", data=mask[None, :, :])
        mds.attrs["_FillValue"] = np.int8(-128)
    return buf.getvalue()


def test_regime_classifier_distinguishes_coastal_frontal_and_open_ocean():
    coastal_frontal = classify_mur_sst_regime(_coastal_sst_field(land_start_col=36, frontal=True))
    assert coastal_frontal.regime == "coastal-frontal"
    assert coastal_frontal.coastal_boundary_fraction > 0.0
    assert coastal_frontal.gradient_p95_k_per_km > 0.05

    coastal_uniform = classify_mur_sst_regime(
        _coastal_sst_field(land_start_col=36, constant_k=295.0)
    )
    assert coastal_uniform.regime == "coastal"
    assert coastal_uniform.gradient_p95_k_per_km == pytest.approx(0.0, abs=1e-12)

    open_frontal = classify_mur_sst_regime(_coastal_sst_field(land_start_col=None, frontal=True))
    assert open_frontal.regime == "frontal"
    assert open_frontal.land_ice_fraction == 0.0

    open_calm = classify_mur_sst_regime(_coastal_sst_field(land_start_col=None, frontal=False))
    assert open_calm.regime == "open-ocean"


@pytest.mark.parametrize("factor", MUR_SST_FACTORS)
def test_fracarea_preserves_constant_coastal_sst_while_destarea_conserves_masked_integral(factor):
    # Coastline at col 34 splits a 4x target cell (cols 32..35) 50/50 and an 8x cell (cols 32..39)
    # 25/75 ocean/land, creating genuine partial coastal cells for both 4x and 8x coarsening.
    const_coastal = _coastal_sst_field(ny=48, nx=48, land_start_col=34, constant_k=295.0)
    cmp = compare_fracarea_vs_destarea(const_coastal, factor=factor)

    assert cmp.factor == factor
    assert cmp.n_partial_coastal_cells > 0
    assert cmp.n_full_ocean_cells > 0
    assert cmp.n_all_land_cells > 0

    # FRACAREA preserves constant coastal SST to machine precision on partial coastal cells.
    assert cmp.fracarea_max_coastal_err_k < 1e-11
    assert abs(cmp.fracarea_coastal_bias_k) < 1e-11

    # DESTAREA matches its exact coverage-scaled box reference within the great-circle
    # polygon vs. lat-lon box discrepancy (~1e-5 relative * 295 K < 1e-2 K) while
    # attenuating coastal SST proportionally to ocean coverage.
    assert cmp.destarea_max_coastal_err_k < 1e-2
    assert cmp.destarea_coastal_bias_k < -100.0  # 50% or 75% land cuts 295 K down drastically

    # DESTAREA conserves the masked extensive integral; FRACAREA inflates it across coastal cells.
    assert cmp.destarea_integral_rel_err < 1e-5
    assert cmp.fracarea_integral_rel_err > 0.02

    # All-land target cells stay NaN under both policies.
    all_land = cmp.ocean_coverage <= 1e-6
    assert np.isnan(cmp.fracarea_values[all_land]).all()
    assert np.isnan(cmp.destarea_values[all_land]).all()


def test_masked_spherical_overlap_average_invariants():
    src = GeoGrid(np.linspace(-125.0, -124.2, 9), np.linspace(38.0, 38.8, 9))
    dst = GeoGrid(np.linspace(-125.0, -124.2, 3), np.linspace(38.0, 38.8, 3))
    vals = np.full(src.shape, 290.0)
    vals[:, 6:] = np.nan  # target col 1 is 50% ocean, col 0 is 100% ocean.

    frac, cov = masked_spherical_overlap_average(vals, src, dst, mask_policy="fracarea")
    dest, _ = masked_spherical_overlap_average(vals, src, dst, mask_policy="destarea")
    np.testing.assert_allclose(cov[:, 0], 1.0, atol=1e-12)
    np.testing.assert_allclose(cov[:, 1], 0.5, atol=1e-12)
    np.testing.assert_allclose(frac, 290.0, atol=1e-12)
    np.testing.assert_allclose(dest[:, 0], 290.0, atol=1e-12)
    np.testing.assert_allclose(dest[:, 1], 145.0, atol=1e-12)


def test_mur_sst_4x_8x_coarsening_and_refinement_evaluate_all_methods_and_policies():
    guard = _guard()
    dev_win = wave1_mur_sst_development_windows()["wave1-dev-sst-norcal-upwelling"]
    field = _coastal_sst_field(
        lat_min=dev_win.lat_min + 0.1,
        lon_min=dev_win.lon_min + 0.1,
        ny=48,
        nx=48,
        land_start_col=34,
        frontal=True,
    )
    cases = build_mur_sst_cases(
        guard,
        field,
        region=dev_win.region,
        timestamp=DEV_TIMESTAMP,
        identity="https://harmony.earthdata.nasa.gov/C1996881146-POCLOUD/ogc-api-coverages/1.0.0/collections/analysed_sst,mask/coverage/rangeset?granuleId=G1&subset=lat(38.5:40)&subset=lon(-125:-123.5)&format=application/x-netcdf4",
        geometries=MUR_SST_GEOMETRIES,
    )
    assert len(cases) == 4
    assert [c.geometry for c in cases] == [
        "coarsening-f4",
        "coarsening-f8",
        "refinement-f4",
        "refinement-f8",
    ]
    assert {c.operation_direction for c in cases} == {"coarsening", "refinement"}
    assert all(
        c.estate == ESTATE and c.units == UNITS and c.semantics == QUANTITY_CLASS for c in cases
    )
    assert all(c.attributes["regime"] == "coastal-frontal" for c in cases)

    eval_df = evaluate_mur_sst_suite(cases)
    # Per case: nearest + bilinear + bicubic + conservative(fracarea, destarea) = 5 rows.
    assert len(eval_df) == 4 * 5
    assert set(eval_df["method"]) == set(MUR_SST_EVAL_METHODS)
    assert set(eval_df["mask_policy"]) == set(MUR_SST_MASK_POLICIES)
    assert (eval_df["scale_src"] > 0.0).all()
    metrics_arr = eval_df[["rmse", "mae", "nrmse", "wall_time_ms", "peak_rss_mb"]].to_numpy()
    assert np.isfinite(metrics_arr).all()

    # On smooth frontal 4x refinement, higher-order bicubic/patch beats bilinear.
    ref4 = eval_df[eval_df["geometry"] == "refinement-f4"].set_index("method")
    assert float(ref4.loc["bicubic", "rmse"]) < float(ref4.loc["bilinear", "rmse"])

    # On coastal 4x/8x coarsening, FRACAREA has much lower coastal intensive bias than DESTAREA,
    # whereas DESTAREA has much smaller masked integral relative error.
    for geom in ("coarsening-f4", "coarsening-f8"):
        cons = eval_df[(eval_df["geometry"] == geom) & (eval_df["method"] == "conservative")]
        frac_row = cons[cons["mask_policy"] == "fracarea"].iloc[0]
        dest_row = cons[cons["mask_policy"] == "destarea"].iloc[0]
        assert abs(frac_row["intensive_coastal_bias_k"]) < 1e-2
        assert dest_row["intensive_coastal_bias_k"] < -50.0
        assert dest_row["masked_integral_rel_err"] < 1e-4
        assert frac_row["masked_integral_rel_err"] > 0.02


def test_build_mur_sst_cases_enforces_wave1_holdout_guard_and_writes_sharded_schema_08(tmp_path):
    guard = _guard()
    dev_win = wave1_mur_sst_development_windows()["wave1-dev-sst-mid-atlantic-bight"]

    # Held-out coastal block refused before building any case.
    held_win = next(
        w for w in guard.manifest.held_out_regions if w.region == "wave1-held-sst-california-bight"
    )
    held_field = _coastal_sst_field(
        lat_min=held_win.lat_min + 0.1, lon_min=held_win.lon_min + 0.1, ny=32, nx=32
    )
    with pytest.raises(HeldOutDataError, match="held-out"):
        build_mur_sst_cases(
            guard,
            held_field,
            region=held_win.region,
            timestamp=DEV_TIMESTAMP,
            identity="https://example.invalid/mur",
        )

    # Held-out year 2026 refused before building any case.
    dev_field = _coastal_sst_field(
        lat_min=dev_win.lat_min + 0.1,
        lon_min=dev_win.lon_min + 0.1,
        ny=48,
        nx=48,
        land_start_col=34,
        frontal=True,
    )
    with pytest.raises(HeldOutDataError, match="2026"):
        build_mur_sst_cases(
            guard,
            dev_field,
            region=dev_win.region,
            timestamp=datetime(2026, 3, 1, 0, 0, tzinfo=UTC),
            identity="https://example.invalid/mur",
        )

    # Valid development cases publish cleanly to sharded Schema 0.8 (< 500 objects).
    cases = build_mur_sst_cases(
        guard,
        dev_field,
        region=dev_win.region,
        timestamp=DEV_TIMESTAMP,
        identity="https://harmony.earthdata.nasa.gov/C1996881146-POCLOUD/ogc-api-coverages/1.0.0/collections/analysed_sst,mask/coverage/rangeset?granuleId=G2&subset=lat(35.5:37)&subset=lon(-75.5:-74)&format=application/x-netcdf4",
        geometries=MUR_SST_GEOMETRIES,
    )
    result = write_mur_sst_estate(
        tmp_path / "mur-sst-estate-08",
        cases,
        sweep_id="wave1-mur-sst-test",
        cases_per_shard=2,
        rows_per_label_shard=6,
    )

    assert result.n_cases == 4
    assert result.n_objects < MAX_ESTATE_OBJECTS
    assert result.extended_eval_path is not None and result.extended_eval_path.is_file()
    ext_df = pd.read_parquet(result.extended_eval_path)
    assert len(ext_df) == 20
    assert set(ext_df["method"]) == set(MUR_SST_EVAL_METHODS)

    reader = SweepExportReader(result.export_dir)
    assert reader.manifest.schema_version == "0.8"
    assert reader.manifest.storage_format == "sharded-parquet-nc"
    assert reader.manifest.n_configs == 4
    assert reader.manifest.n_pair_shards == 2
    assert list(reader.labels.columns) == list(LABEL_COLUMNS_08)
    assert set(reader.labels["semantics"]) == {QUANTITY_CLASS}
    assert set(reader.labels["units"]) == {UNITS}
    assert set(reader.labels["operation_direction"]) == {"coarsening", "refinement"}
    assert (reader.labels["scale_src"] > 0.0).all()
    assert np.isfinite(
        reader.labels[["scale_src", "nrmse", "wall_time_ms", "peak_rss_mb"]].to_numpy()
    ).all()

    pairs = dict(reader.iter_pairs())
    assert len(pairs) == 4
    for pair in pairs.values():
        assert pair.attrs["semantics"] == QUANTITY_CLASS
        assert pair.attrs["units"] == UNITS


def test_cases_for_day_handles_antimeridian_wrap_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv(EARTHDATA_TOKEN_ENV, "offline-test-token")
    guard = _guard()
    am_bounds = RegionalBounds(
        region="wave1-dev-aleutian-front",
        lat_min=51.0,
        lat_max=51.4,
        lon_min=179.84,
        lon_max=-179.84,
    )
    # Two 16-col segments on either side of 180 deg -> stitched 32x32 grid (divisible by 4 & 8).
    east_da = _coastal_sst_field(
        lat_min=51.04, lon_min=179.84, ny=32, nx=16, land_start_col=None, frontal=True
    )
    west_da = _coastal_sst_field(
        lat_min=51.04, lon_min=-180.0, ny=32, nx=16, land_start_col=12, frontal=True
    )
    p_east = _hdf5_from_da(east_da)
    p_west = _hdf5_from_da(west_da)

    def opener(url: str) -> bytes:
        return p_east if "subset=lon(179.84:180)" in url else p_west

    cmr_bytes = json.dumps({"feed": {"entry": [{"id": GRANULE}]}}).encode("utf-8")
    cases = cases_for_day(
        guard,
        am_bounds,
        DEV_DAY,
        tmp_path / "cache",
        opener=opener,
        cmr_opener=lambda _: cmr_bytes,
        geometries=(Geometry("coarsening", factor=4), Geometry("refinement", factor=4)),
    )
    assert len(cases) == 2
    assert all(c.attributes["crosses_antimeridian"] == 1 for c in cases)
    assert cases[0].source.lon_edges[0] < 180.0 < cases[0].source.lon_edges[-1]

    export = write_mur_sst_estate(
        tmp_path / "am-export",
        cases,
        sweep_id="wave1-mur-sst-antimeridian",
    )
    reader = SweepExportReader(export.export_dir)
    assert reader.manifest.schema_version == "0.8"
    assert reader.manifest.n_configs == 2
