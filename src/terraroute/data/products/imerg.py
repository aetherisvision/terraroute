"""Fetch and decode GPM IMERG daily-final precipitation granules.

The Tier B design intentionally does not guess a daily-granule filename:
GES DISC's live ``GPM_3IMERGDF.07`` archive template must be confirmed during
the pilot.  Consequently :func:`fetch_imerg` accepts the complete, immutable
GES DISC URL as its fetch identity.  This also makes the cache/provenance key
unambiguous: it is the SHA-256 digest of exactly that URL.

Network access is isolated behind a one-argument ``opener``.  Production uses
an opener closed over the NASA Earthdata bearer token, while tests inject a
pure ``url -> bytes`` callable and never touch the network.  Authentication is
still required for a cache miss with an injected opener: otherwise an offline
test could accidentally prove a path that production cannot execute.

Rubric element: Data Cleaning.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
import time
import urllib.request
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import h5py
import numpy as np
import xarray as xr

EARTHDATA_TOKEN_ENV = "OG_SOURCE_NASA_EARTHDATA_TOKEN"
PRODUCT_ID = "GPM_3IMERGDF.07"
# Confirmed live via the public NASA CMR granule-search API against
# collection C2723754864-GES_DISC (docs/ROADMAP.md M1, 2026-08-25; latest
# published granule re-confirmed 2026-08-28). The pilot's own gate on this
# template ("deliberately absent until... verified during the pilot",
# fetch_imerg's docstring) has cleared -- build_imerg_url exists because
# the naming rule is now a confirmed fact, not a guess.
IMERG_URL_TEMPLATE = (
    "https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGDF.07/"
    "{YYYY}/{MM:02d}/3B-DAY.MS.MRG.3IMERG.{YYYYMMDD}-S000000-E235959.V07B.nc4"
)

BytesOpener = Callable[[str], bytes]
Sleep = Callable[[float], None]


class EarthdataAuthRequired(RuntimeError):
    """A GES DISC cache miss cannot be fetched without an Earthdata token.

    ``env_var`` is data, not only prose, so a caller can handle this condition
    without parsing a message.  The message still names the variable because
    this commonly reaches a human through a CLI error boundary.

    ``message`` lets a caller supply a longer, situation-specific explanation
    (e.g. how many registered events would miss the cache) without corrupting
    ``env_var``, which must stay exactly the environment variable name for
    programmatic handling.
    """

    def __init__(self, env_var: str = EARTHDATA_TOKEN_ENV, message: str | None = None):
        self.env_var = env_var
        super().__init__(
            message
            if message is not None
            else f"NASA Earthdata authentication requires environment variable {env_var!r}"
        )


class IMERGDecodeError(ValueError):
    """A byte payload is not a decodable IMERG daily HDF5 granule."""


def build_imerg_url(day: date) -> str:
    """Return the exact anonymous-but-token-gated GES DISC daily-final URL.

    Valid only for dates the archive has actually published under
    ``GPM_3IMERGDF.07`` -- Final-run production runs roughly a year behind
    real time (docs/ROADMAP.md M1: ~11 months of latency observed
    2026-08-25, not the ~3.5 months originally assumed). A caller choosing
    a date for a new event must re-confirm it is published, the same way
    the pilot's own dates were confirmed, rather than assuming this
    template's existence implies availability for every date.
    """

    return IMERG_URL_TEMPLATE.format(YYYY=day.year, MM=day.month, YYYYMMDD=day.strftime("%Y%m%d"))


def cache_path_for_url(url: str, cache_dir: str | Path) -> Path:
    """Return the content-cache path keyed by SHA-256 of the fetch identity.

    No filename or query parameter is discarded.  Two archive URLs therefore
    cannot alias merely because NASA gave their granules the same basename.
    """

    _validate_imerg_url(url)
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return Path(cache_dir) / digest


def fetch_imerg(
    url: str,
    cache_dir: str | Path,
    *,
    opener: BytesOpener | None = None,
    max_attempts: int = 3,
    backoff_s: float = 0.25,
    sleep: Sleep = time.sleep,
    timeout_s: float = 120.0,
) -> bytes:
    """Fetch one ``GPM_3IMERGDF.07`` granule, returning cached HDF5 bytes.

    Args:
        url: Complete GES DISC HTTPS granule URL -- see :func:`build_imerg_url`
            for the confirmed date-to-filename rule.  ``fetch_imerg`` still takes
            the full URL explicitly rather than a date, so the fetch identity
            recorded in provenance is exactly what was requested, not silently
            reconstructed at fetch time.
        cache_dir: Caller-owned download cache.  The cache filename is
            ``sha256(url)`` and cache hits require neither a token nor an opener.
        opener: Optional test/embedding seam with the exact signature
            ``url -> bytes``.  If omitted, ``urllib`` performs a bearer-authenticated
            HTTPS GET.
        max_attempts: Total attempts including the first.  Only HTTP 429 and
            5xx responses are retried.
        backoff_s: Initial exponential-backoff delay.  Zero is valid for callers
            that provide their own rate limiting.
        sleep: Injectable delay function, primarily so offline tests do not wait.
        timeout_s: Timeout used only by the production ``urllib`` opener.

    Raises:
        EarthdataAuthRequired: On a cache miss when
            ``OG_SOURCE_NASA_EARTHDATA_TOKEN`` is absent or blank.
        ValueError: For an invalid GES DISC/product URL or retry configuration.
        Exception: The original opener error when it is non-retryable or the
            bounded attempts are exhausted.

    The token check happens after the cache check.  A previously authenticated
    download remains reproducible in a deliberately credential-free process,
    while every actual HTTP attempt still has an explicit authentication gate.
    """

    cache_path = cache_path_for_url(url, cache_dir)
    if cache_path.is_file():
        return cache_path.read_bytes()

    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int):
        raise ValueError("max_attempts must be an integer")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if backoff_s < 0:
        raise ValueError("backoff_s must be >= 0")
    if timeout_s <= 0:
        raise ValueError("timeout_s must be > 0")

    token = os.environ.get(EARTHDATA_TOKEN_ENV, "").strip()
    if not token:
        raise EarthdataAuthRequired()

    effective_opener = opener or _bearer_opener(token, timeout_s=timeout_s)
    payload: bytes | None = None
    for attempt in range(max_attempts):
        try:
            opened = effective_opener(url)
            if not isinstance(opened, (bytes, bytearray, memoryview)):
                raise TypeError(f"IMERG opener must return bytes, got {type(opened).__name__}")
            payload = bytes(opened)
            if not payload:
                raise ValueError("IMERG opener returned an empty payload")
            break
        except Exception as exc:
            status = _http_status(exc)
            retryable = status == 429 or (status is not None and 500 <= status <= 599)
            if not retryable or attempt + 1 >= max_attempts:
                raise
            sleep(backoff_s * 2**attempt)

    assert payload is not None
    _validate_hdf5_container(payload)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(cache_path, payload)
    return payload


def decode_imerg(
    payload: bytes | bytearray | memoryview,
    *,
    variable: str = "precipitation",
) -> xr.DataArray:
    """Decode an IMERG HDF5/netCDF4 payload to ``DataArray(lat, lon)``.

    Daily IMERG containers encountered across NASA tools use both root-level
    datasets and a ``Grid`` group, and the precipitation axis order is often
    ``(time, lon, lat)`` rather than xarray's conventional ``(lat, lon)``.
    This decoder locates coordinates beside the requested variable, removes
    singleton non-spatial axes, and determines orientation from coordinate
    lengths instead of assuming an order.

    Declared ``_FillValue`` and ``missing_value`` sentinels are replaced with
    NaN *before* any scale/offset transform.  The known IMERG negative fill
    range (values at or below -999) is also treated as missing; precipitation
    is nonnegative, so this protects older synthetic/producer files whose
    sentinel attribute was lost without discarding a physically valid value.
    """

    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")
    if not variable or not variable.strip("/"):
        raise ValueError("variable must be a non-empty HDF5 dataset name")

    try:
        with h5py.File(io.BytesIO(bytes(payload)), "r") as handle:
            data_set = _find_data_set(handle, variable)
            lat_set = _find_coordinate_set(handle, data_set, ("lat", "latitude"))
            lon_set = _find_coordinate_set(handle, data_set, ("lon", "longitude"))

            lat = _one_dimensional_coordinate(lat_set, "lat")
            lon = _one_dimensional_coordinate(lon_set, "lon")
            raw = _two_dimensional_values(data_set)
            values = _orient_lat_lon(raw, len(lat), len(lon), data_set)

            missing = ~np.isfinite(values)
            for sentinel in _missing_sentinels(data_set):
                missing |= values == sentinel
            # GPM precipitation is nonnegative.  IMERG producers have used
            # -999/-9999-family fills, sometimes without surviving CF attrs.
            missing |= values <= -999.0

            scale = _numeric_attr(data_set, "scale_factor", default=1.0)
            offset = _numeric_attr(data_set, "add_offset", default=0.0)
            values = values * scale + offset
            values[missing | ~np.isfinite(values)] = np.nan

            source_path = data_set.name
            name = source_path.rsplit("/", maxsplit=1)[-1]
            units = _text_attr(data_set, ("units", "Units"), default="mm/day")
            long_name = _text_attr(
                data_set,
                ("long_name", "LongName"),
                default="GPM IMERG daily precipitation",
            )
    except IMERGDecodeError:
        raise
    except OSError as exc:
        raise IMERGDecodeError(f"payload is not a readable HDF5/netCDF4 file: {exc}") from exc

    return xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={
            "lat": (
                "lat",
                lat,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "lon": (
                "lon",
                lon,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
        },
        name=name,
        attrs={
            "units": units,
            "long_name": long_name,
            "semantics": "extensive",
            "product": PRODUCT_ID,
            "source_hdf5_path": source_path,
        },
    )


def _validate_imerg_url(url: str) -> None:
    if not isinstance(url, str) or not url:
        raise ValueError("IMERG url must be a non-empty string")
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").lower()
    valid_host = hostname.endswith(".gesdisc.eosdis.nasa.gov") or hostname.endswith(
        ".gesdisc.earthdata.nasa.gov"
    )
    if parsed.scheme != "https" or not valid_host:
        raise ValueError(
            "IMERG url must use HTTPS on a NASA GES DISC host "
            "(*.gesdisc.eosdis.nasa.gov or *.gesdisc.earthdata.nasa.gov)"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("IMERG url must not embed credentials")
    if parsed.fragment:
        raise ValueError("IMERG url must not contain a fragment")
    if PRODUCT_ID not in parsed.path:
        raise ValueError(f"IMERG url path must identify product {PRODUCT_ID!r}")


def _bearer_opener(token: str, *, timeout_s: float) -> BytesOpener:
    def open_url(url: str) -> bytes:
        request = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {token}"},
            method="GET",
        )
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            return response.read()

    return open_url


def _http_status(exc: Exception) -> int | None:
    """Extract a status without coupling injected openers to urllib classes."""

    for name in ("code", "status", "status_code"):
        raw = getattr(exc, name, None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
    return None


def _atomic_write(path: Path, payload: bytes) -> None:
    """Publish a complete cache entry so readers never observe a partial file."""

    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _find_data_set(handle: h5py.File, variable: str) -> h5py.Dataset:
    requested = variable.strip("/")
    direct = handle.get(requested)
    if isinstance(direct, h5py.Dataset):
        return direct

    basename = requested.rsplit("/", maxsplit=1)[-1].casefold()
    matches: list[h5py.Dataset] = []

    def collect(_name: str, item: h5py.Dataset | h5py.Group) -> None:
        if (
            isinstance(item, h5py.Dataset)
            and item.name.rsplit("/", maxsplit=1)[-1].casefold() == basename
        ):
            matches.append(item)

    handle.visititems(collect)
    if not matches:
        raise IMERGDecodeError(f"missing IMERG variable {variable!r}")
    if len(matches) > 1:
        paths = [item.name for item in matches]
        raise IMERGDecodeError(
            f"IMERG variable name {variable!r} is ambiguous; matching paths: {paths}"
        )
    return matches[0]


def _find_coordinate_set(
    handle: h5py.File,
    data_set: h5py.Dataset,
    candidates: tuple[str, ...],
) -> h5py.Dataset:
    folded = {candidate.casefold() for candidate in candidates}

    for group in (data_set.parent, handle):
        for key, item in group.items():
            if isinstance(item, h5py.Dataset) and key.casefold() in folded:
                return item

    matches: list[h5py.Dataset] = []

    def collect(_name: str, item: h5py.Dataset | h5py.Group) -> None:
        if (
            isinstance(item, h5py.Dataset)
            and item.name.rsplit("/", maxsplit=1)[-1].casefold() in folded
        ):
            matches.append(item)

    handle.visititems(collect)
    if not matches:
        canonical = candidates[0]
        raise IMERGDecodeError(
            f"missing {canonical!r} coordinate beside IMERG variable {data_set.name!r}"
        )
    if len(matches) > 1:
        paths = [item.name for item in matches]
        raise IMERGDecodeError(
            f"ambiguous {candidates[0]!r} coordinate paths for {data_set.name!r}: {paths}"
        )
    return matches[0]


def _one_dimensional_coordinate(data_set: h5py.Dataset, name: str) -> np.ndarray:
    values = np.asarray(data_set[...], dtype=np.float64).squeeze()
    if values.ndim != 1 or values.size < 2:
        raise IMERGDecodeError(
            f"IMERG coordinate {data_set.name!r} for {name!r} must be one-dimensional "
            "with at least two values"
        )
    if not np.isfinite(values).all():
        raise IMERGDecodeError(f"IMERG coordinate {data_set.name!r} contains non-finite values")
    return values


def _two_dimensional_values(data_set: h5py.Dataset) -> np.ndarray:
    values = np.asarray(data_set[...], dtype=np.float64)
    while values.ndim > 2:
        singleton_axes = [axis for axis, size in enumerate(values.shape) if size == 1]
        if not singleton_axes:
            raise IMERGDecodeError(
                f"IMERG variable {data_set.name!r} has unsupported shape {data_set.shape}; "
                "non-spatial axes must be singleton"
            )
        values = np.squeeze(values, axis=singleton_axes[0])
    if values.ndim != 2:
        raise IMERGDecodeError(
            f"IMERG variable {data_set.name!r} has unsupported shape {data_set.shape}; "
            "expected two spatial axes after removing singleton axes"
        )
    return values


def _orient_lat_lon(
    values: np.ndarray,
    n_lat: int,
    n_lon: int,
    data_set: h5py.Dataset,
) -> np.ndarray:
    if values.shape == (n_lat, n_lon) and values.shape != (n_lon, n_lat):
        return np.array(values, copy=True)
    if values.shape == (n_lon, n_lat) and values.shape != (n_lat, n_lon):
        return np.array(values.T, copy=True)
    if values.shape == (n_lat, n_lon) == (n_lon, n_lat):
        dimensions = _dimension_names(data_set)
        if dimensions[-2:] == ("lat", "lon"):
            return np.array(values, copy=True)
        if dimensions[-2:] == ("lon", "lat"):
            return np.array(values.T, copy=True)
        raise IMERGDecodeError(
            f"IMERG variable {data_set.name!r} has square spatial shape {values.shape}; "
            "lat/lon orientation is ambiguous without a DimensionNames attribute"
        )
    raise IMERGDecodeError(
        f"IMERG variable {data_set.name!r} shape {values.shape} does not match "
        f"lat/lon lengths {(n_lat, n_lon)} in either orientation"
    )


def _dimension_names(data_set: h5py.Dataset) -> tuple[str, ...]:
    for key in ("DimensionNames", "dimension_names", "dimensions"):
        if key not in data_set.attrs:
            continue
        raw = data_set.attrs[key]
        if isinstance(raw, np.ndarray):
            parts = [_as_text(item) for item in raw.reshape(-1)]
        else:
            parts = _as_text(raw).replace(",", " ").split()
        spatial = _spatial_axes(parts)
        if len(spatial) >= 2:
            return spatial
    # A Harmony subset drops DimensionNames and keeps the netCDF dimension scales.
    scales: list[str] = []
    for axis in data_set.dims:
        attached = list(axis.values())
        if not attached:
            return ()
        scales.append(attached[0].name.rsplit("/", 1)[-1])
    spatial = _spatial_axes(scales)
    return spatial if len(spatial) >= 2 else ()


def _spatial_axes(parts: Iterable[str]) -> tuple[str, ...]:
    aliases = {"latitude": "lat", "longitude": "lon"}
    normalized = tuple(
        aliases.get(part.strip().casefold(), part.strip().casefold())
        for part in parts
        if part.strip()
    )
    return tuple(part for part in normalized if part not in {"time", "t"})


def _validate_hdf5_container(payload: bytes) -> None:
    """Reject successful HTTP error pages before publishing them to cache.

    GES DISC can answer an authentication redirect with a successful HTML
    response.  The fetch layer intentionally checks only the container here;
    product-variable validation remains :func:`decode_imerg`'s responsibility
    so callers may cache a valid granule before choosing a variable.
    """

    try:
        with h5py.File(io.BytesIO(payload), "r"):
            pass
    except OSError as exc:
        raise IMERGDecodeError(
            f"IMERG response is not a readable HDF5/netCDF4 container: {exc}"
        ) from exc


def _missing_sentinels(data_set: h5py.Dataset) -> tuple[float, ...]:
    sentinels: list[float] = []
    for key in ("_FillValue", "missing_value"):
        if key not in data_set.attrs:
            continue
        for raw in np.asarray(data_set.attrs[key]).reshape(-1):
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                sentinels.append(value)
    return tuple(sentinels)


def _numeric_attr(data_set: h5py.Dataset, name: str, *, default: float) -> float:
    if name not in data_set.attrs:
        return default
    raw = np.asarray(data_set.attrs[name]).reshape(-1)
    if raw.size != 1:
        raise IMERGDecodeError(
            f"IMERG variable {data_set.name!r} attribute {name!r} must be scalar"
        )
    try:
        value = float(raw[0])
    except (TypeError, ValueError) as exc:
        raise IMERGDecodeError(
            f"IMERG variable {data_set.name!r} attribute {name!r} is not numeric"
        ) from exc
    if not np.isfinite(value):
        raise IMERGDecodeError(f"IMERG variable {data_set.name!r} attribute {name!r} is not finite")
    return value


def _text_attr(
    data_set: h5py.Dataset,
    names: tuple[str, ...],
    *,
    default: str,
) -> str:
    for name in names:
        if name in data_set.attrs:
            return _as_text(data_set.attrs[name])
    return default


def _as_text(raw: Any) -> str:
    if isinstance(raw, np.ndarray) and raw.size == 1:
        raw = raw.reshape(-1)[0]
    if isinstance(raw, (bytes, np.bytes_)):
        return bytes(raw).decode("utf-8", errors="replace")
    return str(raw)


# The shorter name mirrors og-fetch terminology and gives callers a generic
# exception spelling without losing the product-specific public type.
AuthRequired = EarthdataAuthRequired

__all__ = [
    "AuthRequired",
    "EARTHDATA_TOKEN_ENV",
    "EarthdataAuthRequired",
    "IMERGDecodeError",
    "IMERG_URL_TEMPLATE",
    "PRODUCT_ID",
    "build_imerg_url",
    "cache_path_for_url",
    "decode_imerg",
    "fetch_imerg",
]
