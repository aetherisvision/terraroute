"""Offline tests for the IMERG daily-product adapter.

The fixture is a genuine HDF5/netCDF4-style container with the axis ordering
used by IMERG (``time, lon, lat``).  Network behavior is exercised only through
injected byte openers or a monkeypatched ``urllib`` boundary; these tests must
remain safe in environments where outbound traffic is prohibited.
"""

from __future__ import annotations

import hashlib
import io
import urllib.error
from pathlib import Path

import h5py
import numpy as np
import pytest

from terraroute.data.products import imerg

FIXTURE = Path(__file__).parent / "fixtures" / "imerg_daily_v07_tiny.nc4"
TEST_URL = "https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGDF.07/2024/001/tiny.nc4"


def test_decode_imerg_real_hdf5_fixture() -> None:
    precipitation = imerg.decode_imerg(FIXTURE.read_bytes())

    assert precipitation.dims == ("lat", "lon")
    assert precipitation.shape == (3, 4)
    np.testing.assert_allclose(precipitation.lat, [34.95, 35.05, 35.15])
    np.testing.assert_allclose(
        precipitation.lon,
        [-100.15, -100.05, -99.95, -99.85],
    )
    np.testing.assert_allclose(
        precipitation.values,
        [
            [0.0, 3.0, 6.0, 9.0],
            [1.0, np.nan, 7.0, 10.0],
            [2.0, 5.0, 8.0, 11.0],
        ],
        equal_nan=True,
    )
    assert precipitation.attrs["units"] == "mm/day"
    assert precipitation.attrs["semantics"] == "extensive"
    assert precipitation.attrs["product"] == imerg.PRODUCT_ID
    assert precipitation.attrs["source_hdf5_path"] == "/Grid/precipitation"


def test_decode_imerg_flat_root_layout_with_no_grid_group() -> None:
    """Real GPM_3IMERGDF.07 granules have no ``Grid`` group at all.

    Confirmed against two live archive granules (2026-08-25 Tier B pilot):
    ``precipitation``/``lat``/``lon`` sit as direct children of HDF5 root,
    not nested under ``/Grid``. The checked-in fixture only ever exercised
    the nested layout, so ``_find_data_set``'s direct ``handle.get(...)``
    fast path (as opposed to its ``visititems`` fallback) had no coverage
    against a real-shaped container before this test.
    """

    lat = np.array([34.95, 35.05, 35.15], dtype=np.float32)
    lon = np.array([-100.15, -100.05, -99.95, -99.85], dtype=np.float32)
    precipitation = np.array(
        [[[0.0, 1.0, 2.0], [3.0, -9999.9, 5.0], [6.0, 7.0, 8.0], [9.0, 10.0, 11.0]]],
        dtype=np.float32,
    )

    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as handle:
        handle.create_dataset("lat", data=lat)
        handle.create_dataset("lon", data=lon)
        data = handle.create_dataset("precipitation", data=precipitation)
        data.attrs["DimensionNames"] = "time,lon,lat"
        data.attrs["_FillValue"] = np.float32(-9999.9)
        data.attrs["units"] = "mm/day"

    field = imerg.decode_imerg(buffer.getvalue())

    assert field.dims == ("lat", "lon")
    assert field.shape == (3, 4)
    np.testing.assert_allclose(field.lat, [34.95, 35.05, 35.15])
    np.testing.assert_allclose(field.lon, [-100.15, -100.05, -99.95, -99.85])
    np.testing.assert_allclose(
        field.values,
        [[0.0, 3.0, 6.0, 9.0], [1.0, np.nan, 7.0, 10.0], [2.0, 5.0, 8.0, 11.0]],
        equal_nan=True,
    )
    assert field.attrs["source_hdf5_path"] == "/precipitation"


def test_fetch_imerg_retries_retryable_statuses_then_uses_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(imerg.EARTHDATA_TOKEN_ENV, "offline-test-token")
    payload = FIXTURE.read_bytes()
    calls: list[str] = []
    delays: list[float] = []

    def flaky_opener(url: str) -> bytes:
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(url, 503, "unavailable", None, None)
        if len(calls) == 2:
            raise urllib.error.HTTPError(url, 429, "rate limited", None, None)
        return payload

    fetched = imerg.fetch_imerg(
        TEST_URL,
        tmp_path,
        opener=flaky_opener,
        max_attempts=3,
        backoff_s=0.01,
        sleep=delays.append,
    )

    assert fetched == payload
    assert calls == [TEST_URL, TEST_URL, TEST_URL]
    assert delays == [0.01, 0.02]
    cache_path = imerg.cache_path_for_url(TEST_URL, tmp_path)
    assert cache_path.name == hashlib.sha256(TEST_URL.encode("utf-8")).hexdigest()
    assert cache_path.read_bytes() == payload

    # A cache hit is intentionally independent of credentials and must never
    # call the injected network boundary.
    monkeypatch.delenv(imerg.EARTHDATA_TOKEN_ENV)

    def unexpected_opener(_url: str) -> bytes:
        raise AssertionError("cache hit attempted a refetch")

    assert imerg.fetch_imerg(TEST_URL, tmp_path, opener=unexpected_opener) == payload
    assert calls == [TEST_URL, TEST_URL, TEST_URL]


def test_fetch_imerg_does_not_retry_nonretryable_http_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(imerg.EARTHDATA_TOKEN_ENV, "offline-test-token")
    calls = 0
    delays: list[float] = []

    def missing_opener(url: str) -> bytes:
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(url, 404, "missing", None, None)

    with pytest.raises(urllib.error.HTTPError, match="404"):
        imerg.fetch_imerg(
            TEST_URL,
            tmp_path,
            opener=missing_opener,
            max_attempts=5,
            sleep=delays.append,
        )

    assert calls == 1
    assert delays == []


def test_fetch_imerg_stops_at_retry_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(imerg.EARTHDATA_TOKEN_ENV, "offline-test-token")
    calls = 0
    delays: list[float] = []

    def unavailable(url: str) -> bytes:
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(url, 503, "unavailable", None, None)

    with pytest.raises(urllib.error.HTTPError, match="503"):
        imerg.fetch_imerg(
            TEST_URL,
            tmp_path,
            opener=unavailable,
            max_attempts=2,
            backoff_s=0.01,
            sleep=delays.append,
        )

    assert calls == 2
    assert delays == [0.01]


def test_fetch_imerg_rejects_non_hdf5_response_without_caching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(imerg.EARTHDATA_TOKEN_ENV, "offline-test-token")

    with pytest.raises(imerg.IMERGDecodeError, match="HDF5"):
        imerg.fetch_imerg(
            TEST_URL,
            tmp_path,
            opener=lambda _url: b"<html>Earthdata login</html>",
        )

    assert not imerg.cache_path_for_url(TEST_URL, tmp_path).exists()


def test_fetch_imerg_auth_error_names_required_environment_variable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(imerg.EARTHDATA_TOKEN_ENV, raising=False)

    def unexpected_opener(_url: str) -> bytes:
        raise AssertionError("an unauthenticated cache miss reached the opener")

    with pytest.raises(imerg.EarthdataAuthRequired) as caught:
        imerg.fetch_imerg(TEST_URL, tmp_path, opener=unexpected_opener)

    assert caught.value.env_var == "OG_SOURCE_NASA_EARTHDATA_TOKEN"
    assert "OG_SOURCE_NASA_EARTHDATA_TOKEN" in str(caught.value)


def test_earthdata_auth_required_message_overrides_text_but_not_env_var() -> None:
    # full_scale.py's pre-flight passes a full sentence as `message=`; env_var
    # must stay exactly the variable name (for programmatic handling) while
    # the rendered exception text becomes the caller-supplied sentence
    # verbatim, not a garbled fold of the two.
    error = imerg.EarthdataAuthRequired(
        imerg.EARTHDATA_TOKEN_ENV,
        message="OG_SOURCE_NASA_EARTHDATA_TOKEN is not set and 3 registered IMERG "
        "event(s) would miss the cache -- refusing before running the MRMS leg.",
    )

    assert error.env_var == "OG_SOURCE_NASA_EARTHDATA_TOKEN"
    assert str(error) == (
        "OG_SOURCE_NASA_EARTHDATA_TOKEN is not set and 3 registered IMERG "
        "event(s) would miss the cache -- refusing before running the MRMS leg."
    )


def test_default_opener_sends_bearer_token_without_live_http(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(imerg.EARTHDATA_TOKEN_ENV, "earthdata-secret")
    payload = FIXTURE.read_bytes()
    requests: list[tuple[urllib.request.Request, float]] = []

    class FakeResponse:
        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return payload

    def fake_urlopen(
        request: urllib.request.Request,
        *,
        timeout: float,
    ) -> FakeResponse:
        requests.append((request, timeout))
        return FakeResponse()

    monkeypatch.setattr(imerg.urllib.request, "urlopen", fake_urlopen)

    assert imerg.fetch_imerg(TEST_URL, tmp_path, timeout_s=17.0) == payload
    assert len(requests) == 1
    request, timeout = requests[0]
    assert request.full_url == TEST_URL
    assert request.get_method() == "GET"
    assert request.get_header("Authorization") == "Bearer earthdata-secret"
    assert timeout == 17.0


def test_decode_square_grid_understands_full_dimension_names() -> None:
    stream = io.BytesIO()
    with h5py.File(stream, "w") as handle:
        grid = handle.create_group("Grid")
        grid.create_dataset("latitude", data=np.array([10.0, 20.0]))
        grid.create_dataset("longitude", data=np.array([30.0, 40.0]))
        precipitation = grid.create_dataset(
            "precipitation",
            data=np.array([[[1.0, 2.0], [3.0, 4.0]]]),
        )
        precipitation.attrs["DimensionNames"] = "time,longitude,latitude"

    field = imerg.decode_imerg(stream.getvalue())

    np.testing.assert_allclose(field.values, [[1.0, 3.0], [2.0, 4.0]])


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        (("time", "lon", "lat"), [[1.0, 3.0], [2.0, 4.0]]),
        (("time", "lat", "lon"), [[1.0, 2.0], [3.0, 4.0]]),
    ],
)
def test_decode_square_grid_reads_the_dimension_scales_without_dimension_names(
    order: tuple[str, ...], expected: list[list[float]]
) -> None:
    """A Harmony subset drops ``DimensionNames`` and keeps the netCDF dimension scales."""
    stream = io.BytesIO()
    with h5py.File(stream, "w") as handle:
        scales = {
            "time": handle.create_dataset("time", data=np.array([0.0])),
            "lat": handle.create_dataset("lat", data=np.array([10.0, 20.0])),
            "lon": handle.create_dataset("lon", data=np.array([30.0, 40.0])),
        }
        for name, scale in scales.items():
            scale.make_scale(name)
        precipitation = handle.create_dataset(
            "precipitation", data=np.array([[[1.0, 2.0], [3.0, 4.0]]])
        )
        for axis, name in enumerate(order):
            precipitation.dims[axis].attach_scale(scales[name])

    field = imerg.decode_imerg(stream.getvalue())

    assert field.dims == ("lat", "lon")
    np.testing.assert_allclose(field.values, expected)


@pytest.mark.parametrize(
    "url",
    [
        "http://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_3IMERGDF.07/file.nc4",
        "https://example.invalid/data/GPM_3IMERGDF.07/file.nc4",
        "https://gpm1.gesdisc.eosdis.nasa.gov/data/not-imerg/file.nc4",
    ],
)
def test_fetch_imerg_rejects_non_product_urls(url: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="IMERG url"):
        imerg.fetch_imerg(url, tmp_path, opener=lambda _url: b"unused")
