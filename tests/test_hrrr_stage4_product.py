"""Offline unit tests for NOAA HRRR (.idx byte-range) and NCEP Stage IV HRAP adapters."""

from __future__ import annotations

import gzip
from datetime import UTC, datetime

import eccodes
import numpy as np
import pytest

from terraroute.data.products.hrrr_stage4 import (
    DEFAULT_HRRR_TARGETS,
    HRRR_DATUM,
    HRRR_FULL_FILE_ESTIMATE_BYTES,
    HRRR_PROJ4,
    STAGE4_DATUM,
    STAGE4_PROJ4,
    HRRRDecodeError,
    HRRRFetchError,
    HRRRIdxParseError,
    Stage4DecodeError,
    build_hrrr_urls,
    build_stage4_url,
    classify_field_activity,
    classify_vector_activity,
    decode_hrrr_grib2_messages,
    decode_stage4_grib2,
    fetch_hrrr_subset,
    fetch_stage4,
    normalize_hrrr_fields,
    normalize_stage4_field,
    parse_hrrr_idx,
    plan_hrrr_byte_ranges,
    select_wave1_synoptic_events,
)
from terraroute.study.holdout import HeldOutDataError
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, proposed_wave1_manifest
from terraroute.study.operators.projected import DatumMismatchError, ProjectedGrid
from terraroute.study.operators.vector import (
    UnrotatedVectorError,
    rotate_earth_to_grid,
)

SAMPLE_IDX = """\
1:0:d=2025050616:REFC:entire atmosphere:anl:
70:40500000:d=2025050616:TMP:2 m above ground:anl:
71:42100512:d=2025050616:UGRD:10 m above ground:anl:
72:43820128:d=2025050616:VGRD:10 m above ground:anl:
73:45510000:d=2025050616:POT:2 m above ground:anl:
121:87200000:d=2025050616:LHTFL:surface:anl:
122:89100256:d=2025050616:DSWRF:surface:anl:
123:90940120:d=2025050616:DLWRF:surface:anl:
170:148500000:d=2025050616:PRMSL:mean sea level:anl:
"""


class _FakeHTTPError(RuntimeError):
    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.code = status


def _encode_hrrr_lambert_msg(
    values: np.ndarray,
    *,
    discipline: int,
    category: int,
    number: int,
    uv_relative_to_grid: int = 1,
    lat1_deg: float = 35.0,
    lon1_deg: float = -98.0,
) -> bytes:
    ny, nx = values.shape
    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "gridType", "lambert")
        eccodes.codes_set(gid, "Ni", nx)
        eccodes.codes_set(gid, "Nj", ny)
        eccodes.codes_set(gid, "DxInMetres", 3000)
        eccodes.codes_set(gid, "DyInMetres", 3000)
        eccodes.codes_set(gid, "LaDInDegrees", 38.5)
        eccodes.codes_set(gid, "LoVInDegrees", 262.5)
        eccodes.codes_set(gid, "Latin1InDegrees", 38.5)
        eccodes.codes_set(gid, "Latin2InDegrees", 38.5)
        eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", lat1_deg)
        eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", lon1_deg % 360.0)
        eccodes.codes_set(gid, "uvRelativeToGrid", uv_relative_to_grid)
        eccodes.codes_set(gid, "discipline", discipline)
        eccodes.codes_set(gid, "parameterCategory", category)
        eccodes.codes_set(gid, "parameterNumber", number)
        eccodes.codes_set_values(gid, np.asarray(values, dtype=np.float64).ravel())
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def _encode_stage4_ps_msg(
    values: np.ndarray,
    *,
    lat1_deg: float = 35.0,
    lon1_deg: float = -98.0,
) -> bytes:
    ny, nx = values.shape
    gid = eccodes.codes_grib_new_from_samples("GRIB2")
    try:
        eccodes.codes_set(gid, "gridType", "polar_stereographic")
        eccodes.codes_set(gid, "Ni", nx)
        eccodes.codes_set(gid, "Nj", ny)
        eccodes.codes_set(gid, "DxInMetres", 4762.5)
        eccodes.codes_set(gid, "DyInMetres", 4762.5)
        eccodes.codes_set(gid, "LaDInDegrees", 60.0)
        eccodes.codes_set(gid, "orientationOfTheGridInDegrees", 255.0)
        eccodes.codes_set(gid, "latitudeOfFirstGridPointInDegrees", lat1_deg)
        eccodes.codes_set(gid, "longitudeOfFirstGridPointInDegrees", lon1_deg % 360.0)
        eccodes.codes_set(gid, "discipline", 0)
        eccodes.codes_set(gid, "parameterCategory", 1)
        eccodes.codes_set(gid, "parameterNumber", 8)
        eccodes.codes_set_values(gid, np.asarray(values, dtype=np.float64).ravel())
        return bytes(eccodes.codes_get_message(gid))
    finally:
        eccodes.codes_release(gid)


def _wave1_guard() -> Wave1HoldoutGuard:
    return Wave1HoldoutGuard(proposed_wave1_manifest())


def test_hrrr_urls_and_idx_parser_handle_ranges_and_submessages():
    ts = datetime(2025, 5, 6, 16, tzinfo=UTC)
    grib_url, idx_url = build_hrrr_urls(ts, forecast_hour=0)
    assert grib_url.endswith("/hrrr.20250506/conus/hrrr.t16z.wrfsfcf00.grib2")
    assert idx_url == grib_url + ".idx"

    records = parse_hrrr_idx(SAMPLE_IDX)
    assert len(records) == 9
    ugrd = next(r for r in records if r.variable == "UGRD")
    vgrd = next(r for r in records if r.variable == "VGRD")
    dswrf = next(r for r in records if r.variable == "DSWRF")
    last = records[-1]

    assert ugrd.byte_start == 42100512 and ugrd.byte_end == 43820127
    assert vgrd.byte_start == 43820128 and vgrd.byte_end == 45509999
    assert dswrf.byte_start == 89100256 and dswrf.byte_end == 90940119
    assert last.byte_end is None and last.http_range_header == "bytes=148500000-"

    # Sub-messages sharing one byte offset share the enclosing message byte range.
    sub_idx = (
        "71.1:100:d=2025050616:UGRD:10 m above ground:anl:\n"
        "71.2:100:d=2025050616:VGRD:10 m above ground:anl:\n"
        "72:500:d=2025050616:DSWRF:surface:anl:\n"
    )
    sub_recs = parse_hrrr_idx(sub_idx)
    assert sub_recs[0].byte_start == 100 and sub_recs[0].byte_end == 499
    assert sub_recs[1].byte_start == 100 and sub_recs[1].byte_end == 499
    assert sub_recs[2].byte_start == 500 and sub_recs[2].byte_end is None


def test_hrrr_idx_parser_rejects_empty_malformed_and_non_monotonic():
    with pytest.raises(HRRRIdxParseError, match="empty"):
        parse_hrrr_idx("   \n\n")
    with pytest.raises(HRRRIdxParseError, match="malformed"):
        parse_hrrr_idx("1:0:d=2025050616:UGRD")
    with pytest.raises(HRRRIdxParseError, match="non-monotonic"):
        parse_hrrr_idx(
            "1:500:d=2025050616:UGRD:10 m above ground:anl:\n"
            "2:400:d=2025050616:VGRD:10 m above ground:anl:\n"
        )


def test_hrrr_byte_range_planner_coalesces_adjacent_winds_and_saves_bandwidth():
    ts = datetime(2025, 5, 6, 16, tzinfo=UTC)
    grib_url, idx_url = build_hrrr_urls(ts)
    records = parse_hrrr_idx(SAMPLE_IDX)
    plan = plan_hrrr_byte_ranges(records, grib_url, idx_url, targets=DEFAULT_HRRR_TARGETS)

    # UGRD (71) and VGRD (72) are contiguous -> coalesced into one range; DSWRF (122) separate.
    assert plan.coalesced is True
    assert len(plan.requests) == 2
    assert plan.requests[0].range_header == "bytes=42100512-45509999"
    assert plan.requests[1].range_header == "bytes=89100256-90940119"
    # ~5.25 MB vs ~150 MB full wrfsfcf file (> 96% bandwidth saved).
    assert 4_000_000 < plan.total_bytes < 6_000_000
    assert plan.total_bytes < 0.05 * HRRR_FULL_FILE_ESTIMATE_BYTES
    assert plan.estimated_savings_ratio > 0.95

    # Missing target fails closed.
    incomplete_idx = "\n".join(line for line in SAMPLE_IDX.splitlines() if "DSWRF" not in line)
    with pytest.raises(HRRRIdxParseError, match="DSWRF@surface"):
        plan_hrrr_byte_ranges(parse_hrrr_idx(incomplete_idx), grib_url, idx_url)


def test_hrrr_byte_range_fetch_decode_rotation_and_cache(tmp_path):
    ts = datetime(2025, 5, 6, 16, tzinfo=UTC)
    grid = ProjectedGrid.hrrr_lcc(nx=6, ny=6, lon1_deg=-118.0, lat1_deg=38.0)
    # Pure due-East 15 m/s wind rotated to LCC grid-relative components.
    u_true = np.full(grid.shape, 15.0)
    v_true = np.zeros(grid.shape)
    u_grid, v_grid = rotate_earth_to_grid(u_true, v_true, grid.meridian_convergence_deg())
    dswrf = np.linspace(120.0, 780.0, 36).reshape(6, 6)

    msg_u = _encode_hrrr_lambert_msg(
        u_grid,
        discipline=0,
        category=2,
        number=2,
        uv_relative_to_grid=1,
        lat1_deg=38.0,
        lon1_deg=-118.0,
    )
    msg_v = _encode_hrrr_lambert_msg(
        v_grid,
        discipline=0,
        category=2,
        number=3,
        uv_relative_to_grid=1,
        lat1_deg=38.0,
        lon1_deg=-118.0,
    )
    msg_dswrf = _encode_hrrr_lambert_msg(
        dswrf,
        discipline=0,
        category=4,
        number=7,
        uv_relative_to_grid=0,
        lat1_deg=38.0,
        lon1_deg=-118.0,
    )

    # Synthetic byte layout with a 1 MB gap between winds and DSWRF.
    off_u = 10_000
    off_v = off_u + len(msg_u)
    off_other = off_v + len(msg_v)
    off_dswrf = 1_500_000
    off_end = off_dswrf + len(msg_dswrf)
    idx_text = (
        f"71:{off_u}:d=2025050616:UGRD:10 m above ground:anl:\n"
        f"72:{off_v}:d=2025050616:VGRD:10 m above ground:anl:\n"
        f"73:{off_other}:d=2025050616:POT:2 m above ground:anl:\n"
        f"122:{off_dswrf}:d=2025050616:DSWRF:surface:anl:\n"
        f"123:{off_end}:d=2025050616:DLWRF:surface:anl:\n"
    ).encode()

    slices = {
        f"bytes={off_u}-{off_other - 1}": msg_u + msg_v,
        f"bytes={off_dswrf}-{off_end - 1}": msg_dswrf,
    }
    range_calls: list[str | None] = []
    attempts = {"n": 0}

    def range_opener(url: str, rng_hdr: str | None) -> bytes:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise _FakeHTTPError(503)
        range_calls.append(rng_hdr)
        assert rng_hdr in slices, f"unexpected range request {rng_hdr}"
        return slices[rng_hdr]

    subset = fetch_hrrr_subset(
        ts,
        tmp_path,
        idx_opener=lambda _url: idx_text,
        range_opener=range_opener,
        sleep=lambda _s: None,
    )
    assert len(range_calls) == 2
    assert subset.range_headers == (
        f"bytes={off_u}-{off_other - 1}",
        f"bytes={off_dswrf}-{off_end - 1}",
    )

    # Second fetch is served from local cache without invoking any opener.
    def _never(*_args):
        raise AssertionError("network opener must not be called on cache hit")

    cached = fetch_hrrr_subset(ts, tmp_path, idx_opener=_never, range_opener=_never)
    assert cached.raw_bytes == subset.raw_bytes

    # Decode and verify Earth-relative wind rotation + DSWRF flux_extensive tagging.
    bundle = decode_hrrr_grib2_messages(
        subset.raw_bytes, timestamp=ts, identity=subset.plan.grib2_url
    )
    assert bundle.uv_relative_to_grid is True
    assert bundle.dswrf_semantics == "flux_extensive"
    assert bundle.dswrf_units == "W/m^2"
    assert bundle.wind_semantics == "vector"
    assert bundle.datum == HRRR_DATUM
    assert "+nadgrids=@null" in bundle.crs
    # Rotation eliminates LCC meridian convergence error near lon=-118 (theta ~ -12.7 deg).
    assert np.max(np.abs(bundle.u_grid - u_true)) > 0.2
    np.testing.assert_allclose(bundle.u_east, u_true, atol=1e-2)
    np.testing.assert_allclose(bundle.v_north, v_true, atol=1e-2)
    np.testing.assert_allclose(bundle.dswrf, dswrf, atol=1e-1)

    # Unrotated averaging is deterministically refused.
    with pytest.raises(UnrotatedVectorError):
        decode_hrrr_grib2_messages(subset.raw_bytes, rotate_winds_to_earth=False)

    # uvRelativeToGrid=0 on HRRR UGRD/VGRD fails closed.
    bad_u = _encode_hrrr_lambert_msg(
        u_grid,
        discipline=0,
        category=2,
        number=2,
        uv_relative_to_grid=0,
        lat1_deg=38.0,
        lon1_deg=-118.0,
    )
    with pytest.raises(HRRRDecodeError, match="uvRelativeToGrid=1"):
        decode_hrrr_grib2_messages(bad_u + msg_v + msg_dswrf)

    # Exhausted retries raise HRRRFetchError.
    with pytest.raises(HRRRFetchError):
        fetch_hrrr_subset(
            datetime(2025, 5, 7, 12, tzinfo=UTC),
            tmp_path,
            idx_opener=lambda _u: (_ for _ in ()).throw(_FakeHTTPError(429)),
            max_attempts=2,
            sleep=lambda _s: None,
        )


def test_stage4_adapter_enforces_polar_stereo_nadgrids_null_and_flux_extensive(tmp_path):
    ts = datetime(2025, 7, 14, 18, tzinfo=UTC)
    url = build_stage4_url(ts)
    assert url.endswith("/2025/07/14/st4_conus.2025071418.01h.grb2")

    precip = np.array(
        [
            [0.0, 0.2, 1.5, 4.0],
            [0.0, 2.3, 8.7, 12.1],
            [0.0, 0.0, 3.2, 5.4],
            [0.0, 0.0, 0.0, 0.4],
        ],
        dtype=np.float64,
    )
    raw_msg = _encode_stage4_ps_msg(precip)
    gz_msg = gzip.compress(raw_msg)

    calls: list[str] = []

    def opener(u: str) -> bytes:
        calls.append(u)
        return gz_msg

    fetched = fetch_stage4(ts, tmp_path, opener=opener)
    assert calls == [url]
    # Cache hit skips opener.
    def _fail_opener(_u: str) -> bytes:
        raise AssertionError("opener must not be called on cache hit")

    assert fetch_stage4(ts, tmp_path, opener=_fail_opener) == fetched

    st4 = decode_stage4_grib2(fetched, timestamp=ts, identity=url)
    assert st4.semantics == "flux_extensive"
    assert st4.units == "mm"
    assert st4.datum == STAGE4_DATUM
    assert "+nadgrids=@null" in st4.crs
    assert st4.grid.projection_family == "polar_stereographic"
    np.testing.assert_allclose(st4.values, precip, atol=1e-2)

    # Sentinel handling: negative and >= 9999 become NaN, 0.0 stays finite.
    with_sentinels = precip.copy()
    with_sentinels[0, 0] = -1.0
    with_sentinels[3, 3] = 9999.0
    cleaned = normalize_stage4_field(with_sentinels, st4.grid)
    assert np.isnan(cleaned.values[0, 0]) and np.isnan(cleaned.values[3, 3])
    assert cleaned.values[1, 0] == 0.0

    # Wrong projection family rejected.
    lcc_grid = ProjectedGrid.hrrr_lcc(nx=4, ny=4)
    with pytest.raises(Stage4DecodeError, match="polar_stereographic"):
        normalize_stage4_field(precip, lcc_grid)

    # Naive sphere-to-WGS84 (+towgs84=0,0,0) fails closed with DatumMismatchError.
    bad_proj = STAGE4_PROJ4.replace("+nadgrids=@null", "+towgs84=0,0,0")
    explicit_bad_grid = ProjectedGrid(
        x_edges=st4.grid.x_edges,
        y_edges=st4.grid.y_edges,
        proj4=bad_proj,
        projection_family="polar_stereographic",
        datum_policy="explicit_transform",
    )
    with pytest.raises(DatumMismatchError):
        normalize_stage4_field(precip, explicit_bad_grid, datum_policy="nadgrids_null")

    # HRRR also refuses naive sphere-to-WGS84.
    bad_hrrr_proj = HRRR_PROJ4.replace("+nadgrids=@null", "+towgs84=0,0,0")
    bad_hrrr_grid = ProjectedGrid(
        x_edges=lcc_grid.x_edges,
        y_edges=lcc_grid.y_edges,
        proj4=bad_hrrr_proj,
        projection_family="lcc",
        datum_policy="explicit_transform",
    )
    with pytest.raises(DatumMismatchError):
        normalize_hrrr_fields(
            np.ones((4, 4)),
            np.ones((4, 4)),
            np.ones((4, 4)),
            bad_hrrr_grid,
            datum_policy="nadgrids_null",
        )


def test_dry_and_flat_qc_stratification_separates_degenerate_from_active_scenes():
    active_precip = np.array([[0.0, 0.5], [2.4, 8.1]])
    dry_precip = np.zeros((4, 4))
    trace_precip = np.full((4, 4), 0.02)
    flat_nonzero = np.full((4, 4), 5.0)
    night_dswrf = np.zeros((4, 4))
    day_dswrf = np.array([[450.0, 520.0], [610.0, 680.0]])

    r_active = classify_field_activity(active_precip, precipitation=True)
    assert r_active.activity_class == "active" and r_active.is_active is True

    r_dry = classify_field_activity(dry_precip, precipitation=True)
    assert r_dry.activity_class == "all_dry"
    assert r_dry.is_all_dry is True and r_dry.is_active is False

    r_trace = classify_field_activity(trace_precip, precipitation=True, wet_threshold=0.1)
    assert r_trace.activity_class == "all_dry" and r_trace.is_active is False

    r_flat = classify_field_activity(flat_nonzero, precipitation=True)
    assert r_flat.activity_class == "flat" and r_flat.is_flat is True and r_flat.is_active is False

    r_night = classify_field_activity(night_dswrf, precipitation=False)
    assert r_night.is_active is False and r_night.is_flat is True

    r_day = classify_field_activity(day_dswrf, precipitation=False)
    assert r_day.activity_class == "active" and r_day.is_active is True

    # Vector activity check.
    v_flat = classify_vector_activity(np.full((4, 4), 5.0), np.full((4, 4), -2.0))
    assert v_flat.activity_class == "flat" and v_flat.is_active is False

    v_active = classify_vector_activity(
        np.array([[3.0, 7.0], [5.0, 11.0]]), np.array([[-1.0, 2.0], [0.5, -3.0]])
    )
    assert v_active.activity_class == "active" and v_active.is_active is True


def test_stratified_multi_year_synoptic_selection_honors_wave1_guard():
    guard = _wave1_guard()
    events = select_wave1_synoptic_events(
        guard, "hrrr", start_year=2020, end_year=2025, target_events=280, seed=42
    )
    assert len(events) == 280
    # Deterministic repeat.
    assert events == select_wave1_synoptic_events(
        guard, "hrrr", start_year=2020, end_year=2025, target_events=280, seed=42
    )
    assert {e.year for e in events} == {2020, 2021, 2022, 2023, 2024, 2025}
    assert {e.season for e in events} == {"DJF", "MAM", "JJA", "SON"}
    assert {e.diurnal_slot_utc for e in events} == {0, 6, 12, 18}
    # Every selected event satisfies the 7-day buffer before held-out 2026.
    cutoff = datetime(2025, 12, 25, 0, tzinfo=UTC)
    assert all(e.timestamp <= cutoff for e in events)
    for ev in events:
        guard.check_window(ev.window, product="hrrr")
        guard.check_time("hrrr", ev.timestamp)

    # Wave-1 event count bounds [200, 400] enforced by default.
    with pytest.raises(ValueError, match="200, 400"):
        select_wave1_synoptic_events(guard, "stage4", target_events=50)

    # Deferred Wave-2 product refused fail-closed.
    with pytest.raises(HeldOutDataError, match="Wave 2"):
        select_wave1_synoptic_events(guard, "goes_abi", target_events=240)  # type: ignore[arg-type]

    # Held-out spatial block refused fail-closed.
    with pytest.raises(HeldOutDataError, match="held-out"):
        select_wave1_synoptic_events(
            guard,
            "stage4",
            target_events=240,
            windows=[guard.manifest.held_out_regions[0]],
        )
