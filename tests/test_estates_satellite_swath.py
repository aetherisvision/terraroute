"""Unit, BDD, integration, and regression tests for real NOAA GOES/VIIRS satellite-swath estate.

Verifies (100% offline with synthetic NetCDF/HDF5 fixture files — zero live network calls):
1. Real GOES-16/18 ABI ``ABI-L2-CMIPC`` (Band 13 ``M6C13``) CF decoding (``CMI``, ``x``,
   ``y``, ``goes_imager_projection``, ``scale_factor``/``add_offset``, ``_FillValue``) and
   ``64x64``-``128x128`` target/source case construction behind :class:`Wave1HoldoutGuard`.
2. Real NOAA-20 VIIRS ``VIIRS-I5-SDR`` + ``VIIRS-IMG-GEO-TC`` HDF5 decoding
   (``BrightnessTemperature``, ``BrightnessTemperatureFactors``, ``Latitude``, ``Longitude``,
   ``SatelliteZenithAngle``, fill-value filtering) and ``64x64``-``128x128`` case construction.
3. Fail-closed :class:`Wave1HoldoutGuard` enforcement refusing 2026 held-out dates and
   held-out spatial blocks.
4. Stratified 2020-2025 monthly family math yielding ``>= 40`` validation families and
   ``>= 30`` calibration families with zero held-out ``test`` rows in E1-E4a estates.
5. Schema 0.8 sharded ``EstateWriter`` round-trip (``< 500`` objects) and regression proofs
   for MRMS and MUR SST pre-freeze family counts.
"""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from datetime import UTC, datetime, time
from pathlib import Path

import h5netcdf
import h5py
import numpy as np
import pytest

from terraroute.data.contract import MAX_ESTATE_OBJECTS
from terraroute.data.products.mur_sst import wave1_mur_sst_development_windows
from terraroute.study.estates.mrms_scaleup import (
    select_wave1_mrms_events,
    wave1_monthly_family,
)
from terraroute.study.estates.satellite_swath import (
    ESTATE,
    GOES16_S3_BUCKET_URL,
    GOES18_S3_BUCKET_URL,
    NOAA20_VIIRS_S3_BUCKET_URL,
    build_goes_abi_cases,
    build_satellite_swath_schedule,
    build_viirs_swath_cases,
    check_satellite_holdout_guard,
    decode_goes_abi_cmi,
    decode_viirs_i5_pair,
    ingest_satellite_swath_cases,
    write_satellite_swath_estate,
)
from terraroute.study.features.frame import assign_split, load_ladder_frame
from terraroute.study.holdout import HeldOutDataError
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, load_frozen_wave1
from terraroute.study.operators.geos import (
    GOES_PERSPECTIVE_HEIGHT_M,
    GRS80_SEMI_MAJOR_M,
    GRS80_SEMI_MINOR_M,
    lonlat_to_geos_rad,
)
from terraroute.study.preregistration import WAVE1_MIN_CALIBRATION_FAMILIES

REPO_ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_DIR = REPO_ROOT / "data" / "holdout"
E1_SCRIPT = REPO_ROOT / "scripts" / "run_wave1_e1.py"


def _load_e1_module():
    spec = importlib.util.spec_from_file_location("run_wave1_e1_math", E1_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_fixture_goes_nc(
    path: Path,
    *,
    subsat_lon: float,
    lon_bounds: tuple[float, float],
    lat_bounds: tuple[float, float],
    nx: int = 80,
    ny: int = 80,
) -> Path:
    """Write a realistic GOES-R ABI-L2-CMIPC NetCDF4 fixture with CF packing."""
    lons = np.array([lon_bounds[0] - 0.5, lon_bounds[1] + 0.5])
    lats = np.array([lat_bounds[0] - 0.5, lat_bounds[1] + 0.5])
    ll_lon, ll_lat = np.meshgrid(lons, lats)
    x_corners, y_corners, vis = lonlat_to_geos_rad(
        ll_lon, ll_lat, subsatellite_lon_deg=subsat_lon
    )
    assert bool(np.all(vis))
    x_min, x_max = float(np.min(x_corners)), float(np.max(x_corners))
    y_min, y_max = float(np.min(y_corners)), float(np.max(y_corners))

    x_scale = (x_max - x_min) / (nx - 1)
    y_scale = -(y_max - y_min) / (ny - 1)
    x_idx = np.arange(nx, dtype=np.int16)
    y_idx = np.arange(ny, dtype=np.int16)

    # Realistic land-sea thermal contrast (288 K ocean, 298 K land, 240 K cloud band)
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, ny), np.linspace(0.0, 1.0, nx), indexing="ij")
    bt_k = np.where(xx > 0.45, 296.0 - 4.0 * yy, 286.0 + 2.0 * yy)
    bt_k = np.where((yy > 0.65) & (xx < 0.55), 242.0, bt_k)

    cmi_scale = np.float32(0.06145332)
    cmi_offset = np.float32(89.62)
    cmi_raw = np.round((bt_k - float(cmi_offset)) / float(cmi_scale)).astype(np.int16)
    cmi_raw[0, 0] = -1  # _FillValue

    with h5netcdf.File(path, "w") as ds:
        ds.dimensions = {"y": ny, "x": nx}
        vx = ds.create_variable("x", ("x",), data=x_idx)
        vx.attrs["scale_factor"] = np.float32(x_scale)
        vx.attrs["add_offset"] = np.float32(x_min)
        vx.attrs["units"] = "rad"

        vy = ds.create_variable("y", ("y",), data=y_idx)
        vy.attrs["scale_factor"] = np.float32(y_scale)
        vy.attrs["add_offset"] = np.float32(y_max)
        vy.attrs["units"] = "rad"

        vcmi = ds.create_variable("CMI", ("y", "x"), data=cmi_raw)
        vcmi.attrs["_FillValue"] = np.int16(-1)
        vcmi.attrs["_Unsigned"] = "true"
        vcmi.attrs["valid_range"] = np.array([0, 4095], dtype=np.int16)
        vcmi.attrs["scale_factor"] = cmi_scale
        vcmi.attrs["add_offset"] = cmi_offset
        vcmi.attrs["units"] = "K"

        vproj = ds.create_variable("goes_imager_projection", (), data=np.int32(0))
        vproj.attrs["perspective_point_height"] = np.float64(GOES_PERSPECTIVE_HEIGHT_M)
        vproj.attrs["semi_major_axis"] = np.float64(GRS80_SEMI_MAJOR_M)
        vproj.attrs["semi_minor_axis"] = np.float64(GRS80_SEMI_MINOR_M)
        vproj.attrs["longitude_of_projection_origin"] = np.float64(subsat_lon)
        vproj.attrs["sweep_angle_axis"] = b"x"
    return path


def _write_fixture_viirs_pair(
    sdr_path: Path,
    geo_path: Path,
    *,
    lon_bounds: tuple[float, float],
    lat_bounds: tuple[float, float],
    n_along: int = 96,
    n_across: int = 96,
) -> tuple[Path, Path]:
    """Write realistic NOAA-20 VIIRS-I5-SDR + VIIRS-IMG-GEO-TC HDF5 fixtures."""
    lat_1d = np.linspace(lat_bounds[0] - 0.4, lat_bounds[1] + 0.4, n_along, dtype=np.float32)
    lon_1d = np.linspace(lon_bounds[0] - 0.4, lon_bounds[1] + 0.4, n_across, dtype=np.float32)
    lon_2d, lat_2d = np.meshgrid(lon_1d, lat_1d)
    # Slight orbital tilt + off-nadir widening toward edges
    u = np.linspace(-1.0, 1.0, n_across, dtype=np.float32)
    lon_2d = lon_2d + 0.08 * (u[None, :] ** 3)
    vza_2d = np.broadcast_to((12.0 + 42.0 * np.abs(u))[None, :], (n_along, n_across)).astype(
        np.float32
    )

    # Inject realistic NOAA-20 fill values (-999.3) in outer corner pixels
    lat_2d[0, :2] = -999.3
    lon_2d[0, :2] = -999.3
    vza_2d[0, :2] = -999.3

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, n_along), np.linspace(0.0, 1.0, n_across), indexing="ij"
    )
    bt_k = np.where(yy > 0.5, 294.5 - 3.0 * xx, 287.0 + 2.0 * xx)
    scale = np.float32(0.0035100034)
    offset = np.float32(150.0)
    bt_raw = np.round((bt_k - float(offset)) / float(scale)).astype(np.uint16)
    bt_raw[0, :2] = 65533  # VIIRS bowtie/fill code

    with h5py.File(geo_path, "w") as gf:
        grp = gf.create_group("All_Data/VIIRS-IMG-GEO-TC_All")
        grp.create_dataset("Latitude", data=lat_2d)
        grp.create_dataset("Longitude", data=lon_2d)
        grp.create_dataset("SatelliteZenithAngle", data=vza_2d)

    with h5py.File(sdr_path, "w") as sf:
        grp = sf.create_group("All_Data/VIIRS-I5-SDR_All")
        grp.create_dataset("BrightnessTemperature", data=bt_raw)
        grp.create_dataset("BrightnessTemperatureFactors", data=np.array([scale, offset]))

    return sdr_path, geo_path


def test_goes_abi_decode_and_real_case_resolution_and_attributes(tmp_path: Path) -> None:
    """Unit: GOES-16 ABI decoder applies CF scaling/masking and builds 64x64-128x128 cases."""
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = Wave1HoldoutGuard(manifest)
    window = next(
        w for w in manifest.development_regions if w.region == "wave1-dev-sst-northern-gulf"
    )
    nc_path = _write_fixture_goes_nc(
        tmp_path / "goes16_c13.nc",
        subsat_lon=-75.0,
        lon_bounds=(window.lon_min, window.lon_max),
        lat_bounds=(window.lat_min, window.lat_max),
    )
    ts = datetime(2024, 6, 15, 18, 0, tzinfo=UTC)
    url = f"{GOES16_S3_BUCKET_URL}/ABI-L2-CMIPC/2024/167/18/OR_ABI-L2-CMIPC-M6C13_G16_test.nc"
    scene = decode_goes_abi_cmi(
        nc_path, satellite="goes16", source_url=url, timestamp=ts, window=window
    )
    assert np.isfinite(scene.bt_k).mean() > 0.95
    assert 230.0 <= float(np.nanmin(scene.bt_k)) <= 310.0

    cases = build_goes_abi_cases(
        guard,
        scene,
        window,
        operations=("coarsening-f2", "refinement-f2", "shifted"),
        fine_size=128,
        coarse_size=64,
    )
    assert len(cases) == 3
    for case in cases:
        assert case.estate == ESTATE
        assert case.units == "K"
        assert case.semantics == "smooth_intensive"
        assert case.identity == url
        assert case.family == "goes16-wave1-dev-sst-northern-gulf-2024-06"
        assert case.source.shape in ((64, 64), (128, 128))
        assert case.target.shape in ((64, 64), (128, 128))
        assert np.isfinite(float(case.attributes["vza_mean_deg"]))
        assert float(case.attributes["limb_area_stretch_max"]) >= 1.0
        assert "+proj=geos" in case.src_crs


def test_viirs_i5_decode_and_real_case_resolution_and_attributes(tmp_path: Path) -> None:
    """Unit: NOAA-20 VIIRS-I5-SDR + GITCO decoder filters fill values and sets real VZA/stretch."""
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = Wave1HoldoutGuard(manifest)
    window = next(
        w for w in manifest.development_regions if w.region == "wave1-dev-sst-mid-atlantic-bight"
    )
    sdr_path, geo_path = _write_fixture_viirs_pair(
        tmp_path / "SVI05_test.h5",
        tmp_path / "GITCO_test.h5",
        lon_bounds=(window.lon_min, window.lon_max),
        lat_bounds=(window.lat_min, window.lat_max),
    )
    ts = datetime(2024, 6, 15, 18, 30, tzinfo=UTC)
    sdr_url = f"{NOAA20_VIIRS_S3_BUCKET_URL}/VIIRS-I5-SDR/2024/06/15/SVI05_test.h5"
    geo_url = f"{NOAA20_VIIRS_S3_BUCKET_URL}/VIIRS-IMG-GEO-TC/2024/06/15/GITCO_test.h5"

    scene = decode_viirs_i5_pair(
        sdr_path,
        geo_path,
        sdr_url=sdr_url,
        geo_url=geo_url,
        timestamp=ts,
        window=window,
        stride=1,
    )
    assert scene is not None
    assert np.isfinite(scene.bt_k).mean() > 0.90

    cases = build_viirs_swath_cases(
        guard,
        scene,
        window,
        operations=("coarsening-f2", "refinement-f2"),
        fine_size=128,
        coarse_size=64,
    )
    assert len(cases) == 2
    for case in cases:
        assert case.estate == ESTATE
        assert case.units == "K"
        assert case.identity == sdr_url
        assert case.family == "viirs-wave1-dev-sst-mid-atlantic-bight-2024-06"
        assert case.source.shape in ((64, 64), (128, 128))
        assert case.target.shape in ((64, 64), (128, 128))
        assert np.isfinite(float(case.attributes["vza_mean_deg"]))
        assert float(case.attributes["bowtie_stretch_max"]) >= 1.0
        assert float(case.attributes["max_widening_ratio"]) >= 1.0
        assert case.attributes["sensor_family"] == "swath"
        assert case.attributes["satellite"] == "viirs"


def test_holdout_guard_refuses_2026_dates_and_held_out_regions() -> None:
    """Unit: satellite holdout guard fails closed on held-out 2026 dates and regions."""
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = Wave1HoldoutGuard(manifest)
    dev_window = manifest.development_regions[0]
    held_window = manifest.held_out_regions[0]

    with pytest.raises(HeldOutDataError):
        check_satellite_holdout_guard(guard, held_window, datetime(2024, 6, 15, 18, 0, tzinfo=UTC))

    with pytest.raises(HeldOutDataError):
        check_satellite_holdout_guard(guard, dev_window, datetime(2026, 1, 15, 18, 0, tzinfo=UTC))

    with pytest.raises(HeldOutDataError):
        check_satellite_holdout_guard(guard, dev_window, datetime(2025, 12, 28, 18, 0, tzinfo=UTC))


def test_satellite_swath_schedule_family_math_exceeds_40_val_and_30_cal() -> None:
    """Regression: 2020-2025 GOES-16/18 + VIIRS monthly schedule yields >= 40 val & >= 30 cal."""
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = Wave1HoldoutGuard(manifest)
    schedule = build_satellite_swath_schedule(guard)

    families: set[str] = set()
    for sat, ts, win in schedule.goes_tasks:
        check_satellite_holdout_guard(guard, win, ts)
        families.add(wave1_monthly_family(sat, win.region, ts))
    for day, windows in schedule.viirs_tasks:
        ts = datetime.combine(day, time(18, 0), tzinfo=UTC)
        for win in windows:
            check_satellite_holdout_guard(guard, win, ts)
            families.add(wave1_monthly_family("viirs", win.region, ts))

    split_counts = Counter(assign_split(fam) for fam in families)
    assert split_counts["validation"] >= 40
    assert split_counts["calibration"] >= WAVE1_MIN_CALIBRATION_FAMILIES
    assert split_counts.get("test", 0) == 0


def test_bdd_offline_ingest_and_sharded_estate_round_trip(tmp_path: Path) -> None:
    """BDD: Given offline NOAA fixtures, When ingested into Schema 0.8, Then splits load cleanly."""
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = Wave1HoldoutGuard(manifest)

    # Pre-build fixture payloads for GOES-16, GOES-18, and NOAA-20 VIIRS
    g16_win = next(
        w for w in manifest.development_regions if w.region == "wave1-dev-sst-northern-gulf"
    )
    g18_win = next(
        w for w in manifest.development_regions if w.region == "wave1-dev-sst-norcal-upwelling"
    )
    g16_bytes = _write_fixture_goes_nc(
        tmp_path / "fixture_g16.nc",
        subsat_lon=-75.0,
        lon_bounds=(-91.0, -73.0),
        lat_bounds=(28.0, 43.5),
        nx=64,
        ny=64,
    ).read_bytes()
    g18_bytes = _write_fixture_goes_nc(
        tmp_path / "fixture_g18.nc",
        subsat_lon=-137.0,
        lon_bounds=(-125.5, -120.5),
        lat_bounds=(38.0, 41.0),
        nx=64,
        ny=64,
    ).read_bytes()
    sdr_p, geo_p = _write_fixture_viirs_pair(
        tmp_path / "fixture_svi05.h5",
        tmp_path / "fixture_gitco.h5",
        lon_bounds=(g16_win.lon_min, g16_win.lon_max),
        lat_bounds=(g16_win.lat_min, g16_win.lat_max),
        n_along=64,
        n_across=64,
    )
    sdr_bytes = sdr_p.read_bytes()
    geo_bytes = geo_p.read_bytes()

    def _s3_xml(keys: list[str]) -> bytes:
        items = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in keys)
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"{items}</ListBucketResult>"
        ).encode()

    def fake_opener(url: str) -> bytes:
        if "list-type=2" in url:
            if GOES16_S3_BUCKET_URL in url:
                return _s3_xml(
                    ["ABI-L2-CMIPC/2024/167/18/OR_ABI-L2-CMIPC-M6C13_G16_s20241671801_test.nc"]
                )
            if GOES18_S3_BUCKET_URL in url:
                return _s3_xml(
                    ["ABI-L2-CMIPC/2024/167/18/OR_ABI-L2-CMIPC-M6C13_G18_s20241671801_test.nc"]
                )
            if NOAA20_VIIRS_S3_BUCKET_URL in url and "VIIRS-I5-SDR" in url:
                return _s3_xml(
                    [
                        "VIIRS-I5-SDR/2024/06/15/"
                        "SVI05_j01_d20240615_t1830000_e1831250_b34000_c2024_ops.h5"
                    ]
                )
            if NOAA20_VIIRS_S3_BUCKET_URL in url and "VIIRS-IMG-GEO-TC" in url:
                return _s3_xml(
                    [
                        "VIIRS-IMG-GEO-TC/2024/06/15/"
                        "GITCO_j01_d20240615_t1830000_e1831250_b34000_c2024_ops.h5"
                    ]
                )
            return _s3_xml([])
        if GOES16_S3_BUCKET_URL in url:
            return g16_bytes
        if GOES18_S3_BUCKET_URL in url:
            return g18_bytes
        if "SVI05" in url:
            return sdr_bytes
        if "GITCO" in url:
            return geo_bytes
        raise RuntimeError(f"Unexpected URL in offline test: {url}")

    cases, split_df, stats = ingest_satellite_swath_cases(
        guard,
        tmp_path / "cache",
        opener=fake_opener,
        goes16_months=3,
        goes18_months=3,
        viirs_months=3,
        operations=("coarsening-f2",),
        fine_size=64,
        coarse_size=32,
        viirs_stride=1,
    )
    assert len(cases) > 0
    assert stats["goes_cases"] > 0
    assert stats["viirs_cases"] > 0
    assert "test" not in set(split_df["split"])
    assert all(c.identity.startswith("https://") for c in cases)

    export_dir = tmp_path / "satellite-swath"
    result = write_satellite_swath_estate(
        export_dir,
        cases,
        split_df,
        seed=20261228,
        cases_per_shard=16,
    )
    assert result.n_cases == len(cases)
    assert result.n_objects < MAX_ESTATE_OBJECTS
    assert (export_dir / "manifest.json").is_file()
    assert (export_dir / "split_assignments.csv").is_file()
    manifest_out = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_out["schema_version"] == "0.8"

    present_splits = sorted(set(split_df["split"]))
    seen_fams: dict[str, set[str]] = {}
    for split_name in present_splits:
        frame = load_ladder_frame(
            export_dir,
            splits=(split_name,),
            require_pairs=False,
            include_schema_08_columns=True,
        )
        assert len(frame.keys) > 0
        seen_fams[split_name] = set(frame.keys["family"].astype(str))
    for left in seen_fams:
        for right in seen_fams:
            if left != right:
                assert seen_fams[left].isdisjoint(seen_fams[right])
    assert g18_win.region in {c.attributes.get("region") for c in cases}


def test_regression_mrms_prefreeze_validation_and_calibration_family_math() -> None:
    """Regression: MRMS default target_events guarantees >= 36 val and >= 30 cal families."""
    e1 = _load_e1_module()
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = Wave1HoldoutGuard(manifest)

    target_events = e1.DEFAULT_MRMS_TARGET_EVENTS
    assert target_events >= 420
    events = select_wave1_mrms_events(
        guard,
        start_year=2020,
        end_year=2025,
        target_events=target_events,
        seed=20261228,
    )
    assert len(events) == target_events

    full_families = {wave1_monthly_family("mrms", ev.region, ev.timestamp) for ev in events}
    full_splits = Counter(assign_split(fam) for fam in full_families)
    assert full_splits["validation"] >= 45
    assert full_splits["calibration"] >= 40

    rng = np.random.default_rng(20261228)
    surviving = [ev for ev in events if rng.random() >= 0.20]
    surviving_families = {
        wave1_monthly_family("mrms", ev.region, ev.timestamp) for ev in surviving
    }
    surviving_splits = Counter(assign_split(fam) for fam in surviving_families)
    assert surviving_splits["validation"] >= 36
    assert surviving_splits["calibration"] >= WAVE1_MIN_CALIBRATION_FAMILIES


def test_regression_mur_sst_prefreeze_validation_and_calibration_family_math() -> None:
    """Regression: MUR SST 2020-2025 monthly families yield >= 35 val and >= 30 cal families."""
    e1 = _load_e1_module()
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = Wave1HoldoutGuard(manifest)
    windows = wave1_mur_sst_development_windows(manifest)

    days = e1._stratified_mur_days(2020, 2025)[: e1.DEFAULT_MUR_SST_TARGET_DAYS]
    assert len(days) == e1.DEFAULT_MUR_SST_TARGET_DAYS
    assert len(days) >= 72

    families: set[str] = set()
    for window in windows.values():
        guard.check_window(window, product="mur_sst")
        for day in days:
            ts = datetime.combine(day, time.min, tzinfo=UTC)
            guard.check_time("mur_sst", ts)
            families.add(wave1_monthly_family("mur_sst", window.region, ts))

    split_counts = Counter(assign_split(fam) for fam in families)
    assert len(families) == 216
    assert split_counts["validation"] >= 35
    assert split_counts["calibration"] >= WAVE1_MIN_CALIBRATION_FAMILIES
