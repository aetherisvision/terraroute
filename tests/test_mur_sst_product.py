"""Offline deterministic tests for JPL MUR SST v4.1 regional Harmony subsetting & decoding."""

from __future__ import annotations

import io
import json
from datetime import date

import h5py
import numpy as np
import pytest

from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.mur_sst import (
    COLLECTION_ID,
    EARTHDATA_TOKEN_ENV,
    MASK_LAKE_ICE,
    MASK_LAND,
    MASK_OPEN_LAKE,
    MASK_OPEN_OCEAN,
    MASK_SEA_ICE,
    MAX_LAT_SPAN_DEG,
    MAX_LON_SPAN_DEG,
    MAX_SUBSET_AREA_DEG2,
    NATIVE_RESOLUTION_DEG,
    PRODUCT,
    PRODUCT_ID,
    QUANTITY_CLASS,
    TERRAROUTE_INGEST_TOKEN_ENV,
    UNITS,
    EarthdataAuthRequired,
    HarmonySubsetError,
    MurSstDecodeError,
    RegionalBounds,
    RegionalSubsetError,
    check_wave1_guard,
    cmr_granule_id,
    cmr_search_url,
    decode_mur_sst,
    fetch_mur_sst_subset,
    harmony_subset_url,
    harmony_subset_urls,
    normalize_subset_bounds,
    stitch_antimeridian_subsets,
    validate_harmony_mur_url,
    wave1_mur_sst_development_windows,
)
from terraroute.study.holdout_wave1 import (
    DEFERRED_WAVE2_PRODUCTS,
    HeldOutDataError,
    Wave1HoldoutGuard,
    proposed_wave1_manifest,
    validate_wave1_product,
)

GRANULE = "G2999000001-POCLOUD"
DEV_DAY = date(2025, 7, 15)


def _guard() -> Wave1HoldoutGuard:
    return Wave1HoldoutGuard(proposed_wave1_manifest())


def _never(url: str) -> bytes:
    raise AssertionError(f"no network call may happen before validation/guard: {url}")


def _cmr_feed(*granules: str) -> bytes:
    return json.dumps({"feed": {"entry": [{"id": g} for g in granules]}}).encode("utf-8")


def _build_mur_hdf5(
    lat: np.ndarray,
    lon: np.ndarray,
    sst_k: np.ndarray,
    mask: np.ndarray,
    *,
    units: str = "kelvin",
    pack_int16: bool = True,
    include_mask: bool = True,
    sea_ice_fraction: np.ndarray | None = None,
    with_time_axis: bool = True,
) -> bytes:
    """Create a realistic in-memory MUR SST v4.1 NetCDF4/HDF5 byte payload."""
    buf = io.BytesIO()
    with h5py.File(buf, "w") as handle:
        handle.create_dataset("lat", data=np.asarray(lat, dtype=np.float64))
        handle.create_dataset("lon", data=np.asarray(lon, dtype=np.float64))

        sst_arr = np.asarray(sst_k, dtype=np.float64)
        mask_arr = np.asarray(mask, dtype=np.int8)
        if with_time_axis:
            sst_arr = sst_arr[None, :, :]
            mask_arr = mask_arr[None, :, :]

        if pack_int16:
            scale = 0.001
            offset = 298.15
            fill = np.int16(-32768)
            packed = np.where(
                np.isfinite(sst_arr),
                np.rint((sst_arr - offset) / scale),
                fill,
            ).astype(np.int16)
            ds = handle.create_dataset("analysed_sst", data=packed)
            ds.attrs["scale_factor"] = np.float64(scale)
            ds.attrs["add_offset"] = np.float64(offset)
            ds.attrs["_FillValue"] = fill
        else:
            ds = handle.create_dataset("analysed_sst", data=sst_arr.astype(np.float64))
            ds.attrs["_FillValue"] = np.float64(-999.0)

        ds.attrs["units"] = units
        ds.attrs["long_name"] = "analysed sea surface temperature"
        if with_time_axis:
            ds.attrs["DimensionNames"] = "time,lat,lon"

        if include_mask:
            mds = handle.create_dataset("mask", data=mask_arr)
            mds.attrs["_FillValue"] = np.int8(-128)

        if sea_ice_fraction is not None:
            ice_arr = np.asarray(sea_ice_fraction, dtype=np.float64)
            if with_time_axis:
                ice_arr = ice_arr[None, :, :]
            ids = handle.create_dataset("sea_ice_fraction", data=ice_arr)
            ids.attrs["_FillValue"] = np.float64(-128.0)

    return buf.getvalue()


def test_mur_sst_constants_and_wave1_scope_exclude_wave2_products():
    assert PRODUCT == "mur_sst"
    assert PRODUCT_ID == "MUR-JPL-L4-GLOB-v4.1"
    assert COLLECTION_ID == "C1996881146-POCLOUD"
    assert NATIVE_RESOLUTION_DEG == pytest.approx(0.01)
    assert UNITS == "K"
    assert QUANTITY_CLASS == "smooth_intensive"

    dev_windows = wave1_mur_sst_development_windows()
    assert set(dev_windows) == {
        "wave1-dev-sst-norcal-upwelling",
        "wave1-dev-sst-mid-atlantic-bight",
        "wave1-dev-sst-northern-gulf",
    }
    for deferred in DEFERRED_WAVE2_PRODUCTS:
        with pytest.raises(HeldOutDataError, match="deferred to Wave 2"):
            validate_wave1_product(deferred)


def test_regional_subsetting_cap_strictly_refuses_global_and_oversized_bounds():
    global_box = SpatialWindow(
        region="global-mur", lat_min=-90.0, lat_max=90.0, lon_min=-180.0, lon_max=180.0
    )
    with pytest.raises(RegionalSubsetError, match="2.5 GB/day"):
        normalize_subset_bounds(global_box)

    global_0360 = SpatialWindow(
        region="global-360", lat_min=-89.0, lat_max=89.0, lon_min=0.0, lon_max=360.0
    )
    with pytest.raises(RegionalSubsetError, match="prohibited|refused"):
        normalize_subset_bounds(global_0360)

    too_tall = SpatialWindow(
        region="too-tall",
        lat_min=25.0,
        lat_max=25.0 + MAX_LAT_SPAN_DEG + 0.5,
        lon_min=-90.0,
        lon_max=-89.0,
    )
    with pytest.raises(RegionalSubsetError, match="latitude span"):
        normalize_subset_bounds(too_tall)

    too_wide = SpatialWindow(
        region="too-wide",
        lat_min=30.0,
        lat_max=31.0,
        lon_min=-90.0,
        lon_max=-90.0 + MAX_LON_SPAN_DEG + 0.5,
    )
    with pytest.raises(RegionalSubsetError, match="longitude span"):
        normalize_subset_bounds(too_wide)

    too_large_area = SpatialWindow(
        region="too-large-area",
        lat_min=30.0,
        lat_max=37.0,
        lon_min=-95.0,
        lon_max=-88.0,  # 7 x 7 = 49 deg^2 > MAX_SUBSET_AREA_DEG2 (36 deg^2)
    )
    assert 49.0 > MAX_SUBSET_AREA_DEG2
    with pytest.raises(RegionalSubsetError, match="bounding-box area"):
        normalize_subset_bounds(too_large_area)

    # A valid 1.5 x 1.5 deg Wave-1 coastal block passes cleanly.
    ok_window = wave1_mur_sst_development_windows()["wave1-dev-sst-norcal-upwelling"]
    norm = normalize_subset_bounds(ok_window)
    assert norm.lat_span_deg == pytest.approx(1.5)
    assert norm.lon_span_deg == pytest.approx(1.5)
    assert norm.area_deg2 == pytest.approx(2.25)
    assert not norm.crosses_antimeridian
    assert len(norm.segments) == 1


def test_harmony_url_builder_and_validator_refuse_unbounded_global_urls():
    window = wave1_mur_sst_development_windows()["wave1-dev-sst-mid-atlantic-bight"]
    search = cmr_search_url(DEV_DAY)
    assert f"collection_concept_id={COLLECTION_ID}" in search
    assert "temporal=2025-07-15T00:00:00Z,2025-07-15T23:59:59Z" in search

    url = harmony_subset_url(GRANULE, window)
    assert url.startswith(f"https://harmony.earthdata.nasa.gov/{COLLECTION_ID}/ogc-api-coverages/")
    assert "collections/analysed_sst,mask/coverage/rangeset" in url
    assert f"granuleId={GRANULE}" in url
    assert "subset=lat(35.5:37)" in url and "subset=lon(-75.5:-74)" in url
    assert url.endswith("format=application/x-netcdf4")
    validate_harmony_mur_url(url)

    # Un-subsetted global Harmony URL is refused.
    no_subset_url = (
        f"https://harmony.earthdata.nasa.gov/{COLLECTION_ID}/ogc-api-coverages/1.0.0/"
        f"collections/analysed_sst,mask/coverage/rangeset?granuleId={GRANULE}"
        "&format=application/x-netcdf4"
    )
    with pytest.raises(RegionalSubsetError, match="missing explicit subset"):
        validate_harmony_mur_url(no_subset_url)

    # Full-globe query params are refused.
    global_url = (
        f"https://harmony.earthdata.nasa.gov/{COLLECTION_ID}/ogc-api-coverages/1.0.0/"
        f"collections/analysed_sst,mask/coverage/rangeset?granuleId={GRANULE}"
        "&subset=lat(-90:90)&subset=lon(-180:180)&format=application/x-netcdf4"
    )
    with pytest.raises(RegionalSubsetError, match="refused"):
        validate_harmony_mur_url(global_url)

    # Non-Harmony host or missing mask variable refused.
    with pytest.raises(ValueError, match="harmony.earthdata.nasa.gov"):
        validate_harmony_mur_url(url.replace("harmony.earthdata.nasa.gov", "example.com"))
    with pytest.raises(ValueError, match="'mask'"):
        harmony_subset_url(GRANULE, window, variables=("analysed_sst",))


def test_antimeridian_wrap_bounds_normalize_split_and_stitch():
    # Explicit [-180, 180] wrap: 179.0 E -> -179.0 E (2.0 deg wide across dateline).
    wrap_180 = RegionalBounds(
        region="aleutian-dateline", lat_min=51.0, lat_max=52.5, lon_min=179.0, lon_max=-179.0
    )
    norm_180 = normalize_subset_bounds(wrap_180)
    assert norm_180.crosses_antimeridian
    assert norm_180.lon_min_continuous == pytest.approx(179.0)
    assert norm_180.lon_max_continuous == pytest.approx(181.0)
    assert norm_180.lon_span_deg == pytest.approx(2.0)
    assert len(norm_180.segments) == 2
    assert (norm_180.segments[0].lon_min, norm_180.segments[0].lon_max) == (179.0, 180.0)
    assert (norm_180.segments[1].lon_min, norm_180.segments[1].lon_max) == (-180.0, -179.0)

    # Equivalent [0, 360] representation: 179.0 .. 181.0.
    wrap_360 = SpatialWindow(
        region="aleutian-dateline", lat_min=51.0, lat_max=52.5, lon_min=179.0, lon_max=181.0
    )
    norm_360 = normalize_subset_bounds(wrap_360)
    assert norm_360 == norm_180

    # Pure western hemisphere in [0, 360] folds into [-180, 180] with 1 segment.
    west_360 = SpatialWindow(
        region="norcal-360", lat_min=38.5, lat_max=40.0, lon_min=235.0, lon_max=236.5
    )
    norm_west = normalize_subset_bounds(west_360)
    assert not norm_west.crosses_antimeridian
    assert (norm_west.lon_min_continuous, norm_west.lon_max_continuous) == (-125.0, -123.5)

    # Oversized antimeridian wrap (20 deg wide) trips RegionalSubsetError.
    too_wide_wrap = RegionalBounds(
        region="wide-pacific", lat_min=20.0, lat_max=21.0, lon_min=170.0, lon_max=-170.0
    )
    with pytest.raises(RegionalSubsetError, match="longitude span"):
        normalize_subset_bounds(too_wide_wrap)

    # harmony_subset_urls splits into 2 valid [-180, 180] URLs.
    urls = harmony_subset_urls(GRANULE, wrap_180)
    assert len(urls) == 2
    assert "subset=lon(179:180)" in urls[0]
    assert "subset=lon(-180:-179)" in urls[1]
    for url in urls:
        validate_harmony_mur_url(url)

    # Stitching east [179.96..179.99] and west [-179.99..-179.96] yields monotonic [179.96..180.04].
    lat = np.array([51.01, 51.02, 51.03])
    lon_e = np.array([179.96, 179.97, 179.98, 179.99])
    lon_w = np.array([-179.99, -179.98, -179.97, -179.96])
    sst_e = np.full((3, 4), 281.2)
    sst_w = np.full((3, 4), 281.6)
    mask_all = np.full((3, 4), MASK_OPEN_OCEAN, dtype=np.int8)

    da_e = decode_mur_sst(_build_mur_hdf5(lat, lon_e, sst_e, mask_all))
    da_w = decode_mur_sst(_build_mur_hdf5(lat, lon_w, sst_w, mask_all))
    stitched = stitch_antimeridian_subsets(da_e, da_w)

    assert stitched.shape == (3, 8)
    assert np.all(np.diff(stitched["lon"].values) > 0)
    np.testing.assert_allclose(stitched["lon"].values[0], 179.96, atol=1e-9)
    np.testing.assert_allclose(stitched["lon"].values[-1], 180.04, atol=1e-9)
    assert stitched.attrs["crosses_antimeridian"] is True
    assert stitched.attrs["units"] == "K"
    assert stitched.attrs["quantity_class"] == "smooth_intensive"


def test_decode_mur_sst_preserves_kelvin_smooth_intensive_and_masks_land_ice_lake():
    lat = np.linspace(38.51, 38.54, 4)
    lon = np.linspace(-124.99, -124.95, 5)
    sst = np.full((4, 5), 287.65, dtype=np.float64)
    sst[0, 0] = 290.123
    mask = np.full((4, 5), MASK_OPEN_OCEAN, dtype=np.int8)
    mask[:, 3] = MASK_LAND
    mask[0, 4] = MASK_OPEN_LAKE
    mask[1, 4] = MASK_SEA_ICE
    mask[2, 4] = MASK_LAKE_ICE
    mask[3, 4] = MASK_OPEN_OCEAN

    # Add sea_ice_fraction > 0 on one nominal open-ocean cell (2, 1) and NaN elsewhere.
    ice = np.full((4, 5), -128.0, dtype=np.float64)  # _FillValue -> NaN (ice-free)
    ice[2, 1] = 0.25

    payload = _build_mur_hdf5(lat, lon, sst, mask, sea_ice_fraction=ice)
    da = decode_mur_sst(payload)

    assert da.dims == ("lat", "lon")
    assert da.shape == (4, 5)
    assert da.attrs["units"] == "K"
    assert da.attrs["quantity_class"] == "smooth_intensive"
    assert da.attrs["semantics"] == "smooth_intensive"
    assert da.attrs["product"] == PRODUCT_ID

    # Open ocean cells preserve unpacked Kelvin values to int16 packing precision (0.001 K).
    assert da.values[0, 0] == pytest.approx(290.123, abs=1e-3)
    assert da.values[3, 4] == pytest.approx(287.65, abs=1e-3)
    assert bool(da["ocean_mask"].values[0, 0]) is True

    # Land (2), lake (5), sea ice (9), lake ice (13), and sea_ice_fraction > 0 are all NaN.
    assert np.isnan(da.values[:, 3]).all()
    assert np.isnan(da.values[0, 4])
    assert np.isnan(da.values[1, 4])
    assert np.isnan(da.values[2, 4])
    assert np.isnan(da.values[2, 1])
    assert not bool(da["ocean_mask"].values[2, 1])

    # Non-Kelvin units and missing mask fail closed.
    bad_units = _build_mur_hdf5(lat, lon, sst, mask, units="degC")
    with pytest.raises(MurSstDecodeError, match="Kelvin"):
        decode_mur_sst(bad_units)

    missing_mask = _build_mur_hdf5(lat, lon, sst, mask, include_mask=False)
    with pytest.raises(MurSstDecodeError, match="missing required"):
        decode_mur_sst(missing_mask)

    celsius_values = _build_mur_hdf5(lat, lon, np.full((4, 5), 15.0), mask, pack_int16=False)
    with pytest.raises(MurSstDecodeError, match="physical Kelvin bounds"):
        decode_mur_sst(celsius_values)


def test_wave1_holdout_guard_refuses_held_out_regions_proximity_and_temporal_buffer(tmp_path):
    guard = _guard()
    manifest = guard.manifest

    # Held-out coastal MUR SST block refused before any network/token/cache access.
    held_gulf_maine = next(
        w for w in manifest.held_out_regions if w.region == "wave1-held-sst-gulf-maine"
    )
    with pytest.raises(HeldOutDataError, match="held-out"):
        fetch_mur_sst_subset(
            guard, held_gulf_maine, DEV_DAY, tmp_path, opener=_never, cmr_opener=_never
        )

    # Window within < 400 km of a held-out block refused fail-closed.
    too_close = SpatialWindow(
        region="too-close-to-maine", lat_min=41.0, lat_max=42.0, lon_min=-69.5, lon_max=-68.5
    )
    with pytest.raises(HeldOutDataError, match="400.0 km"):
        check_wave1_guard(guard, too_close, DEV_DAY)

    # Held-out calendar year 2026 refused before any network access.
    dev_win = wave1_mur_sst_development_windows()["wave1-dev-sst-norcal-upwelling"]
    with pytest.raises(HeldOutDataError, match="2026"):
        fetch_mur_sst_subset(
            guard, dev_win, date(2026, 2, 1), tmp_path, opener=_never, cmr_opener=_never
        )

    # Date inside the 7-day temporal buffer before 2026-01-01 refused fail-closed.
    with pytest.raises(HeldOutDataError, match="7-day temporal gap"):
        fetch_mur_sst_subset(
            guard, dev_win, date(2025, 12, 28), tmp_path, opener=_never, cmr_opener=_never
        )


def test_fetch_mur_sst_subset_gates_auth_caches_decoded_payload_and_handles_antimeridian(
    tmp_path, monkeypatch
):
    guard = _guard()
    dev_win = wave1_mur_sst_development_windows()["wave1-dev-sst-norcal-upwelling"]

    monkeypatch.delenv(EARTHDATA_TOKEN_ENV, raising=False)
    monkeypatch.delenv(TERRAROUTE_INGEST_TOKEN_ENV, raising=False)
    with pytest.raises(EarthdataAuthRequired):
        fetch_mur_sst_subset(
            guard,
            dev_win,
            DEV_DAY,
            tmp_path,
            opener=_never,
            cmr_opener=lambda _: _cmr_feed(GRANULE),
        )

    lat = np.linspace(38.55, 38.62, 8)
    lon = np.linspace(-124.95, -124.88, 8)
    sst = np.full((8, 8), 286.5)
    mask = np.full((8, 8), MASK_OPEN_OCEAN, dtype=np.int8)
    mask[:, 6:] = MASK_LAND
    payload = _build_mur_hdf5(lat, lon, sst, mask)

    # Accepts Vertex Spot terraroute-ingest fallback token env var too.
    monkeypatch.setenv(TERRAROUTE_INGEST_TOKEN_ENV, "spot-secret-token")

    # Rejects HTML/JSON non-NetCDF Harmony response without caching anything.
    with pytest.raises(HarmonySubsetError, match="not a decodable MUR SST"):
        fetch_mur_sst_subset(
            guard,
            dev_win,
            DEV_DAY,
            tmp_path,
            opener=lambda _: b'{"status":"running"}',
            cmr_opener=lambda _: _cmr_feed(GRANULE),
        )
    assert list(tmp_path.iterdir()) == []

    # CMR single-granule check.
    assert cmr_granule_id(DEV_DAY, opener=lambda _: _cmr_feed(GRANULE)) == GRANULE
    with pytest.raises(HarmonySubsetError, match="no MUR-JPL"):
        cmr_granule_id(DEV_DAY, opener=lambda _: _cmr_feed())

    # Successful regional fetch writes cache and returns decoded Kelvin DataArray.
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return payload

    res1 = fetch_mur_sst_subset(
        guard, dev_win, DEV_DAY, tmp_path, opener=opener, cmr_opener=lambda _: _cmr_feed(GRANULE)
    )
    assert not res1.cached
    assert res1.granule_id == GRANULE
    assert len(calls) == 1
    assert res1.field.attrs["units"] == "K"
    assert res1.field.attrs["quantity_class"] == "smooth_intensive"
    assert np.isnan(res1.field.values[:, 6:]).all()

    # Cached read needs neither token nor network.
    monkeypatch.delenv(TERRAROUTE_INGEST_TOKEN_ENV, raising=False)
    res2 = fetch_mur_sst_subset(
        guard, dev_win, DEV_DAY, tmp_path, opener=_never, cmr_opener=_never
    )
    assert res2.cached
    assert res2.urls == res1.urls
    np.testing.assert_array_equal(
        np.isnan(res2.field.values), np.isnan(res1.field.values)
    )

    # Antimeridian-crossing regional fetch (far from CONUS held-out blocks) stitches 2 segments.
    monkeypatch.setenv(EARTHDATA_TOKEN_ENV, "earthdata-token")
    am_bounds = RegionalBounds(
        region="wave1-dev-aleutian-dateline",
        lat_min=51.0,
        lat_max=51.5,
        lon_min=179.8,
        lon_max=-179.8,
    )
    lat_am = np.linspace(51.1, 51.4, 4)
    p_east = _build_mur_hdf5(
        lat_am,
        np.array([179.85, 179.90, 179.95, 179.99]),
        np.full((4, 4), 280.1),
        np.full((4, 4), MASK_OPEN_OCEAN, dtype=np.int8),
    )
    p_west = _build_mur_hdf5(
        lat_am,
        np.array([-179.99, -179.95, -179.90, -179.85]),
        np.full((4, 4), 280.5),
        np.full((4, 4), MASK_OPEN_OCEAN, dtype=np.int8),
    )

    am_calls: list[str] = []

    def am_opener(url: str) -> bytes:
        am_calls.append(url)
        return p_east if "subset=lon(179.8:180)" in url else p_west

    am_res = fetch_mur_sst_subset(
        guard,
        am_bounds,
        DEV_DAY,
        tmp_path / "am-cache",
        opener=am_opener,
        cmr_opener=lambda _: _cmr_feed(GRANULE),
    )
    assert len(am_calls) == 2
    assert am_res.bounds.crosses_antimeridian
    assert am_res.field.shape == (4, 8)
    assert np.all(np.diff(am_res.field["lon"].values) > 0)
    assert float(am_res.field["lon"].values[0]) < 180.0 < float(am_res.field["lon"].values[-1])
