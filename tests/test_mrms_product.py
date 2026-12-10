"""Offline fetch and real-container decode tests for NOAA MRMS."""

from __future__ import annotations

import gzip
import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes
import numpy as np
import pytest
import xarray as xr

from terraroute.data.products.mrms import (
    MRMS_PRODUCT,
    MRMS_UNITS,
    MRMSDecodeError,
    MRMSFetchError,
    build_mrms_url,
    cache_path_for_url,
    decode_mrms,
    decode_mrms_grib2,
    fetch_mrms,
    normalize_mrms_dataarray,
)

FIXTURE = Path(__file__).parent / "fixtures" / "mrms_qpe_tiny.grib2.gz"


class _CodeError(RuntimeError):
    def __init__(self, code: int):
        self.code = code
        super().__init__(f"HTTP {code}")


class _StatusError(RuntimeError):
    def __init__(self, status: int):
        self.status = status
        super().__init__(f"HTTP {status}")


class _StatusCodeError(RuntimeError):
    def __init__(self, status_code: int):
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}")


def test_build_mrms_url_uses_exact_archive_pattern_and_utc():
    local = datetime(2024, 7, 3, 1, 2, 3, tzinfo=timezone(timedelta(hours=2)))

    assert build_mrms_url(local) == (
        "https://noaa-mrms-pds.s3.amazonaws.com/CONUS/"
        "MultiSensor_QPE_01H_Pass2_00.00/20240702/"
        "MRMS_MultiSensor_QPE_01H_Pass2_00.00_20240702-230203.grib2.gz"
    )


def test_fetch_retries_429_and_5xx_then_caches_without_refetch(tmp_path):
    fixture_bytes = FIXTURE.read_bytes()
    outcomes: list[BaseException | bytes] = [
        _StatusError(429),
        _StatusCodeError(503),
        fixture_bytes,
    ]
    calls: list[str] = []
    delays: list[float] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    timestamp = "2024-07-02T23:02:03Z"
    payload = fetch_mrms(
        timestamp,
        tmp_path,
        opener=opener,
        max_attempts=3,
        backoff_s=0.125,
        sleep=delays.append,
    )

    expected_url = build_mrms_url(timestamp)
    assert payload == fixture_bytes
    assert calls == [expected_url, expected_url, expected_url]
    assert delays == [0.125, 0.25]
    expected_name = hashlib.sha256(expected_url.encode("utf-8")).hexdigest()
    assert cache_path_for_url(expected_url, tmp_path) == tmp_path / expected_name

    def no_refetch(_url: str) -> bytes:
        raise AssertionError("cache hit unexpectedly invoked opener")

    assert fetch_mrms(timestamp, tmp_path, opener=no_refetch) == fixture_bytes


def test_fetch_does_not_retry_nonretryable_client_status(tmp_path):
    calls = 0

    def opener(_url: str) -> bytes:
        nonlocal calls
        calls += 1
        raise _CodeError(404)

    with pytest.raises(_CodeError, match="HTTP 404"):
        fetch_mrms(
            "2024-07-02T23:02:03",
            tmp_path,
            opener=opener,
            max_attempts=3,
            sleep=lambda _delay: pytest.fail("404 must not back off"),
        )
    assert calls == 1


def test_fetch_raises_typed_error_after_bounded_retry_exhaustion(tmp_path):
    calls = 0

    def opener(_url: str) -> bytes:
        nonlocal calls
        calls += 1
        raise _StatusError(500)

    with pytest.raises(MRMSFetchError, match="after 2 attempts"):
        fetch_mrms(
            "2024-07-02T23:02:03",
            tmp_path,
            opener=opener,
            max_attempts=2,
            backoff_s=0,
            sleep=lambda _delay: None,
        )
    assert calls == 2


def test_fetch_rejects_empty_payload_without_caching(tmp_path):
    timestamp = "2024-07-02T23:02:03"

    with pytest.raises(ValueError, match="empty payload"):
        fetch_mrms(timestamp, tmp_path, opener=lambda _url: b"")

    url = build_mrms_url(timestamp)
    assert not cache_path_for_url(url, tmp_path).exists()


@pytest.mark.parametrize(
    "payload",
    [
        b"<html>object-store error</html>",
        gzip.compress(b"not GRIB2"),
        b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff" + b"\x07" + b"\x00" * 8,
    ],
    ids=("html", "compressed-non-grib", "corrupt-deflate"),
)
def test_fetch_rejects_invalid_success_payload_without_caching(tmp_path, payload):
    timestamp = "2024-07-02T23:02:03"

    with pytest.raises(MRMSDecodeError, match="gzip/GRIB2"):
        fetch_mrms(timestamp, tmp_path, opener=lambda _url: payload)

    url = build_mrms_url(timestamp)
    assert not cache_path_for_url(url, tmp_path).exists()


def test_fetch_rejects_non_grib2_edition_without_caching(tmp_path):
    timestamp = "2024-07-02T23:02:03"
    grib1_shaped = bytearray(gzip.decompress(FIXTURE.read_bytes()))
    grib1_shaped[7] = 1
    payload = gzip.compress(grib1_shaped)

    with pytest.raises(MRMSDecodeError, match="gzip/GRIB2"):
        fetch_mrms(timestamp, tmp_path, opener=lambda _url: payload)

    url = build_mrms_url(timestamp)
    assert not cache_path_for_url(url, tmp_path).exists()


def test_fetch_does_not_retry_statusless_transport_error(tmp_path):
    calls = 0

    def opener(_url: str) -> bytes:
        nonlocal calls
        calls += 1
        raise ConnectionError("offline transport failed")

    with pytest.raises(ConnectionError, match="offline transport failed"):
        fetch_mrms(
            "2024-07-02T23:02:03",
            tmp_path,
            opener=opener,
            max_attempts=3,
            sleep=lambda _delay: pytest.fail("transport errors must not back off"),
        )

    assert calls == 1


def test_decode_real_tiny_grib2_fixture_to_lat_lon_with_nan_sentinel():
    field = decode_mrms(FIXTURE.read_bytes())

    assert field.name == MRMS_PRODUCT
    assert field.dims == ("lat", "lon")
    assert field.attrs["semantics"] == "extensive"
    assert field.attrs["product"] == MRMS_PRODUCT
    assert field.attrs["units"] == MRMS_UNITS
    np.testing.assert_allclose(field.lat, [38.0, 39.0, 40.0])
    np.testing.assert_allclose(field.lon, [-105.0, -104.0, -103.0, -102.0])
    expected = np.array(
        [
            [8.0, 9.0, 10.0, 11.0],
            [4.0, np.nan, 6.0, 7.0],
            [0.0, 1.0, 2.0, 3.0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(field.values, expected, equal_nan=True)


def test_post_decode_normalization_handles_aux_coords_and_declared_fill():
    decoded = xr.DataArray(
        [[1.0, 999.0, 3.0], [4.0, 5.0, 6.0]],
        dims=("row", "column"),
        coords={
            "latitude": ("row", [2.0, 1.0]),
            "longitude": ("column", [359.0, 0.0, 1.0]),
        },
        attrs={"missing_value": 999.0, "units": "mm"},
    )

    field = normalize_mrms_dataarray(decoded)

    assert field.dims == ("lat", "lon")
    np.testing.assert_allclose(field.lat, [1.0, 2.0])
    np.testing.assert_allclose(field.lon, [-1.0, 0.0, 1.0])
    np.testing.assert_allclose(
        field.values,
        [[4.0, 5.0, 6.0], [1.0, np.nan, 3.0]],
        equal_nan=True,
    )
    assert field.attrs["units"] == MRMS_UNITS


def test_normalize_overrides_an_unresolvable_grib_units_attribute():
    """Real MultiSensor_QPE_01H_Pass2 granules decode with units="unknown".

    Confirmed against two live archive granules (2026-08-25 Tier B pilot,
    docs/VERIFICATION_MAP.md Known catches): the real GRIB2 encodes a WMO
    local-use discipline (209) that no standard eccodes table can resolve to a units
    string, so the attribute is *present* with the literal value "unknown"
    rather than missing -- a caller-side dict.get(..., default) fallback
    never fires. normalize_mrms_dataarray must therefore assert the known
    correct unit unconditionally rather than trust the decoded attrs.
    """

    decoded = xr.DataArray(
        [[1.0, 2.0], [3.0, 4.0]],
        dims=("row", "column"),
        coords={
            "latitude": ("row", [2.0, 1.0]),
            "longitude": ("column", [0.0, 1.0]),
        },
        attrs={"units": "unknown", "GRIB_shortName": "unknown"},
    )

    field = normalize_mrms_dataarray(decoded)

    assert field.attrs["units"] == MRMS_UNITS
    assert field.attrs["units"] != "unknown"


def test_decode_rejects_non_gzip_bytes_with_typed_error():
    with pytest.raises(MRMSDecodeError, match="valid gzip"):
        decode_mrms(b"not a gzip stream")


def test_decode_normalizes_corrupt_deflate_error():
    corrupt = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff" + b"\x07" + b"\x00" * 8

    with pytest.raises(MRMSDecodeError, match="valid gzip"):
        decode_mrms(corrupt)


def test_decode_grib2_rejects_pure_garbage_bytes():
    with pytest.raises(MRMSDecodeError, match="eccodes could not decode"):
        decode_mrms_grib2(b"not a grib message at all, just padding padding padding")


def test_decode_grib2_rejects_a_truncated_message():
    real_grib2 = gzip.decompress(FIXTURE.read_bytes())

    with pytest.raises(MRMSDecodeError, match="not exactly one complete GRIB message"):
        decode_mrms_grib2(real_grib2[:20])


def test_decode_grib2_rejects_two_concatenated_messages():
    real_grib2 = gzip.decompress(FIXTURE.read_bytes())

    with pytest.raises(MRMSDecodeError, match="not exactly one complete GRIB message"):
        decode_mrms_grib2(real_grib2 + real_grib2)


def test_decode_grib2_rejects_a_non_regular_ll_grid():
    gid = eccodes.codes_grib_new_from_samples("reduced_gg_pl_32_grib2")
    try:
        non_regular = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    with pytest.raises(MRMSDecodeError, match="regular latitude/longitude grid"):
        decode_mrms_grib2(non_regular)


def test_decode_grib2_rejects_j_points_are_consecutive():
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid, "jPointsAreConsecutive", 1)
        column_major = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    with pytest.raises(MRMSDecodeError, match="jPointsAreConsecutive"):
        decode_mrms_grib2(column_major)


def test_decode_grib2_rejects_alternative_row_scanning():
    gid = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
    try:
        eccodes.codes_set(gid, "alternativeRowScanning", 1)
        boustrophedon = eccodes.codes_get_message(gid)
    finally:
        eccodes.codes_release(gid)

    with pytest.raises(MRMSDecodeError, match="alternative row scanning"):
        decode_mrms_grib2(boustrophedon)
