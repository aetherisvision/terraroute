"""Fetch and decode NOAA MRMS hourly quantitative precipitation estimates.

MRMS is public, but keeping HTTP behind an injected ``url -> bytes`` callable
is still important: sweep generation can use the real network while unit tests
remain incapable of reaching it.  The cache key is derived from the complete
URL rather than just the timestamp so a future archive-path or product-version
change cannot silently reuse bytes fetched under a different identity.

The GRIB seam is deliberately narrow.  :func:`decode_mrms_grib2` reads the
one message it expects directly through eccodes' low-level message API --
values via one vectorized ``codes_get_values`` call, coordinates
reconstructed analytically from the grid definition -- rather than
cfgrib's higher-level xarray Dataset-building layer, which cannot resolve
MRMS's WMO local-use table (see MRMS_UNITS) and offers no benefit here
since exactly one field is ever expected.  Everything after that seam is
ordinary xarray normalization and is therefore straightforward to
exercise with small synthetic datasets as well as a real GRIB2 fixture.

Rubric element: Data Cleaning.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import tempfile
import time
import urllib.request
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import eccodes
import numpy as np
import xarray as xr

MRMS_PRODUCT = "MultiSensor_QPE_01H_Pass2"
# Real MultiSensor_QPE_01H_Pass2 granules encode discipline=209 (a WMO
# 192-254 local-use table NOAA repurposes for its own product catalog), which
# no standard eccodes/cfgrib table can ever resolve -- confirmed against two
# live archive granules, where the decoded variable's GRIB units attribute is
# the literal string "unknown" (present, not missing, so a dict.get() default
# never fires). NOAA's own MultiSensor_QPE_01H documentation states this
# product's physical unit is millimeters of accumulated liquid precipitation,
# and NSSL's operational MRMS GRIB2 table (nssl.noaa.gov/projects/mrms/
# operational/tables.php) lists 209/6/37 as MultiSensor_QPE_01H_Pass2, 60-min,
# mm. GRIB2 states a parameter's units through its table entry, not as text, so
# the units are defined by the file's code; only the decoder lacks NOAA's table.
# wgrib2 bundles that table (wgrib2/gribtables/mrms, since at least v3.6.0);
# ecCodes, and pygrib on top of it, do not, hence "unknown" here.
MRMS_UNITS = "mm"
MRMS_URL_TEMPLATE = (
    "https://noaa-mrms-pds.s3.amazonaws.com/CONUS/"
    "MultiSensor_QPE_01H_Pass2_00.00/{YYYYMMDD}/"
    "MRMS_MultiSensor_QPE_01H_Pass2_00.00_"
    "{YYYYMMDD}-{HHMMSS}.grib2.gz"
)

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 0.25

Opener = Callable[[str], bytes]
Sleeper = Callable[[float], Any]


class MRMSFetchError(RuntimeError):
    """A retryable MRMS response remained unsuccessful after all attempts."""


class MRMSDecodeError(ValueError):
    """Downloaded bytes cannot be represented as one rectilinear QPE field."""


def build_mrms_url(timestamp: datetime | str) -> str:
    """Return the exact anonymous-HTTPS archive URL for ``timestamp``.

    MRMS filenames are UTC.  A timezone-aware datetime is therefore converted
    to UTC before formatting; a naive datetime is treated as already UTC,
    matching the archive convention without silently applying the host's local
    timezone.  ISO-8601 strings are accepted because registered event metadata
    commonly reaches ingestion from JSON/YAML rather than Python objects.
    """

    instant = _coerce_timestamp(timestamp)
    date = instant.strftime("%Y%m%d")
    return MRMS_URL_TEMPLATE.format(
        YYYYMMDD=date,
        HHMMSS=instant.strftime("%H%M%S"),
    )


def cache_path_for_url(url: str, cache_dir: str | Path) -> Path:
    """Return the URL-sha256 cache path used by :func:`fetch_mrms`.

    The filename is exactly the full 64-character digest.  Matching IMERG's
    convention keeps cache tooling product-agnostic; container type belongs to
    the immutable URL identity and does not need a second filename suffix.
    """

    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return Path(cache_dir) / digest


def fetch_mrms(
    timestamp: datetime | str,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_s: float = DEFAULT_BACKOFF_SECONDS,
    sleep: Sleeper = time.sleep,
) -> bytes:
    """Fetch one compressed MRMS granule, returning cached gzip bytes.

    Only explicit rate limiting (HTTP 429) and server failures (HTTP 5xx) are
    retried.  Authentication/client errors and transport exceptions without an
    HTTP status are returned to the caller immediately: retrying those would
    hide a deterministic request problem and make offline failures needlessly
    slow.  Cache publication uses ``os.replace`` so an interrupted process can
    leave at most an ignorable dot-prefixed temporary file, never a truncated
    object at the canonical cache path.

    Args:
        timestamp: Archive timestamp, as a datetime or ISO-8601 string.
        cache_dir: Caller-owned directory shared across pilot/full reruns.
        opener: Injected ``url -> bytes`` function.  If omitted, stdlib HTTPS
            is used.  Tests should always inject this argument.
        max_attempts: Total calls, including the initial request.
        backoff_s: Initial retry delay in seconds; subsequent delays double.
        sleep: Injectable sleeper used to keep retry tests instantaneous.
    """

    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int):
        raise ValueError("max_attempts must be an integer")
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    if backoff_s < 0:
        raise ValueError("backoff_s must be non-negative")

    url = build_mrms_url(timestamp)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_path_for_url(url, cache_root)
    if cache_path.is_file():
        cached = cache_path.read_bytes()
        _validate_mrms_container(cached)
        return cached

    open_bytes = opener or _stdlib_open
    payload: bytes | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            opened = open_bytes(url)
            if not isinstance(opened, (bytes, bytearray, memoryview)):
                raise TypeError(
                    "MRMS opener must return bytes, bytearray, or memoryview; "
                    f"got {type(opened).__name__}"
                )
            payload = bytes(opened)
            if not payload:
                raise ValueError("MRMS opener returned an empty payload")
            break
        except Exception as exc:
            status = _http_status(exc)
            retryable = status == 429 or (status is not None and 500 <= status <= 599)
            if not retryable:
                raise
            if attempt == max_attempts:
                raise MRMSFetchError(
                    f"MRMS request {url!r} failed with HTTP {status} after {max_attempts} attempts"
                ) from exc
            sleep(backoff_s * 2 ** (attempt - 1))

    # The loop either assigns bytes or raises.  Keeping the assertion close to
    # the state transition makes accidental future fall-through fail loudly.
    assert payload is not None
    _validate_mrms_container(payload)
    _publish_atomically(payload, cache_path)
    return payload


def decode_mrms(compressed_bytes: bytes) -> xr.DataArray:
    """Decompress and decode a gzipped MRMS GRIB2 granule.

    ``gzip.decompress`` is used rather than a shell utility so callers can pass
    cache bytes directly and the decode remains platform-independent.
    """

    try:
        grib2_bytes = gzip.decompress(compressed_bytes)
    except (gzip.BadGzipFile, EOFError, OSError, zlib.error) as exc:
        raise MRMSDecodeError("MRMS granule is not a valid gzip stream") from exc
    return decode_mrms_grib2(grib2_bytes)


def decode_mrms_grib2(grib2_bytes: bytes) -> xr.DataArray:
    """Decode raw GRIB2 bytes through the eccodes seam, one message only.

    Reads exactly one GRIB message's grid definition and values via
    eccodes' low-level API rather than cfgrib's xarray-Dataset-building
    layer.  ``codes_get_values`` gives the field as one vectorized call;
    latitude/longitude are then reconstructed analytically from the grid
    definition's first/last-point and Ni/Nj keys, which is only valid
    because ``gridType`` is checked to be ``regular_ll`` first -- the
    point-by-point alternative (:func:`eccodes.codes_grib_get_data`, the
    call pygrib's ``.latlons()`` wraps) was tried first and is correct but
    ~150x slower at MRMS's 7000x3500 native resolution (one Python dict per
    grid point, 24.5M of them). Verified against both real granules from the
    2026-08-25 Tier B pilot: this decode's values are bit-identical to the
    point-cloud alternative's and match cfgrib's own float32-downcast
    values to within float32 precision (cfgrib's xarray backend silently
    narrows eccodes' native float64 output; this decode keeps it). This
    decode's analytically-reconstructed coordinates differ from the
    point-cloud alternative's (and from cfgrib's, which match the
    point-cloud method exactly) by up to ~1e-6 degrees -- near GRIB2's own
    encoding precision floor, ~9 orders of magnitude below this product's
    0.01 degree spacing, and too small to change which cells a crop
    selects. It is *not* too small to matter everywhere: the "shifted"
    Tier B geometry's exact overlap-average reference (``shifted_edges``,
    ``data/products/common.py``) is a continuous function of the crop's
    exact coordinate values, and is measurably sensitive to this
    difference -- the resulting reference field's ``value_discreteness``
    feature shifted by up to ~0.13 on the pilot's small (100x100-cell)
    crops. "reconstruction" geometry's block-average is index-based, not
    coordinate-value-based, and was unaffected. Full write-up:
    docs/VERIFICATION_MAP.md. A declared-size mismatch or a non-regular
    lat/lon grid fails loud rather than silently misreading the field --
    MRMS is documented as a CONUS regular lat/lon grid and this module has
    no honest way to interpret anything else.
    """

    if not isinstance(grib2_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("grib2_bytes must be bytes-like")
    payload = bytes(grib2_bytes)

    gid = None
    try:
        gid = eccodes.codes_new_from_message(payload)
        if gid is None:
            raise MRMSDecodeError("eccodes found no GRIB message in the granule")

        message_size = eccodes.codes_get_message_size(gid)
        if message_size != len(payload):
            raise MRMSDecodeError(
                "MRMS granule is not exactly one complete GRIB message: "
                f"header declares {message_size} bytes, got {len(payload)}"
            )

        grid_type = eccodes.codes_get(gid, "gridType")
        if grid_type != "regular_ll":
            raise MRMSDecodeError(
                f"MRMS QPE must be a regular latitude/longitude grid; got {grid_type!r}"
            )
        # The reshape(nj, ni) below assumes row-major point order and the
        # linspace reconstruction assumes plain west-to-east row scanning;
        # both are the GRIB2 default (scan flags 0) and MRMS always uses
        # it, but a message that set either flag would silently scramble
        # the field rather than fail loud without this check.
        if eccodes.codes_get(gid, "jPointsAreConsecutive") != 0:
            raise MRMSDecodeError("MRMS QPE must scan row-major (jPointsAreConsecutive=0)")
        if eccodes.codes_get(gid, "alternativeRowScanning") != 0:
            raise MRMSDecodeError("MRMS QPE must not use alternative row scanning")

        ni = eccodes.codes_get(gid, "Ni")
        nj = eccodes.codes_get(gid, "Nj")
        lat_first = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
        lat_last = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
        lon_first = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
        lon_last = eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees")
        missing_value = eccodes.codes_get(gid, "missingValue")
        raw_values = eccodes.codes_get_values(gid)
    except MRMSDecodeError:
        raise
    except Exception as exc:
        raise MRMSDecodeError(f"eccodes could not decode MRMS GRIB2: {exc}") from exc
    finally:
        if gid is not None:
            eccodes.codes_release(gid)

    if raw_values.size != ni * nj:
        raise MRMSDecodeError(
            f"MRMS grid declares Ni={ni} x Nj={nj} but decoded {raw_values.size} values"
        )

    field = xr.DataArray(
        np.asarray(raw_values, dtype=np.float64).reshape(nj, ni),
        dims=("lat", "lon"),
        coords={
            "lat": np.linspace(lat_first, lat_last, nj),
            "lon": np.linspace(lon_first, lon_last, ni),
        },
        attrs={"missingValue": missing_value},
    )
    return normalize_mrms_dataarray(field)


def normalize_mrms_dataarray(decoded: xr.DataArray) -> xr.DataArray:
    """Normalize decoded MRMS data to an ascending ``lat``/``lon`` array.

    MRMS QPE is nonnegative by definition.  Its documented negative
    no-coverage/missing sentinels are therefore unambiguously invalid and are
    converted to NaN in addition to any fill value advertised in variable
    attributes.  Longitude conversion from GRIB's common 0..360 convention to
    -180..180 and coordinate sorting change only storage order, not cell
    identity, and make downstream window selection deterministic.
    """

    field = decoded.squeeze(drop=True)
    attrs = dict(field.attrs)
    lat_name = _find_coordinate(field, ("lat", "latitude"), "latitude")
    lon_name = _find_coordinate(field, ("lon", "longitude"), "longitude")
    latitude = field.coords[lat_name]
    longitude = field.coords[lon_name]
    if latitude.ndim != 1 or longitude.ndim != 1:
        raise MRMSDecodeError(
            "MRMS latitude and longitude coordinates must both be one-dimensional"
        )

    lat_dim = latitude.dims[0]
    lon_dim = longitude.dims[0]
    if lat_dim == lon_dim or set(field.dims) != {lat_dim, lon_dim}:
        raise MRMSDecodeError(
            "MRMS QPE must be a two-dimensional rectilinear latitude/longitude field; "
            f"got dims {field.dims}"
        )

    rename: dict[str, str] = {}
    if lat_name != "lat":
        rename[lat_name] = "lat"
    if lon_name != "lon":
        rename[lon_name] = "lon"
    field = field.rename(rename)

    # Auxiliary latitude/longitude coordinates sometimes sit on generic y/x
    # dimensions.  Promote them to dimensions so every consumer gets the same
    # ``(lat, lon)`` interface regardless of the decoder's source naming.
    lat_dim = field.coords["lat"].dims[0]
    lon_dim = field.coords["lon"].dims[0]
    swaps: dict[str, str] = {}
    if lat_dim != "lat":
        swaps[lat_dim] = "lat"
    if lon_dim != "lon":
        swaps[lon_dim] = "lon"
    if swaps:
        field = field.swap_dims(swaps)

    field = field.transpose("lat", "lon")
    wrapped_lon = ((field["lon"].astype(np.float64) + 180.0) % 360.0) - 180.0
    field = field.assign_coords(lon=wrapped_lon).sortby("lon").sortby("lat")

    invalid = ~np.isfinite(field) | (field < 0.0)
    for attr_name in ("_FillValue", "missing_value", "missingValue", "GRIB_missingValue"):
        raw = attrs.get(attr_name)
        if raw is None:
            continue
        try:
            sentinels = np.asarray(raw, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        for sentinel in sentinels[np.isfinite(sentinels)]:
            invalid = invalid | (field == float(sentinel))

    field = field.where(~invalid)
    field = field.reset_coords(drop=True)
    field.name = MRMS_PRODUCT
    field.attrs = {
        **attrs,
        "semantics": "extensive",
        "product": MRMS_PRODUCT,
        # Overrides whatever the GRIB attrs claimed (see MRMS_UNITS) --
        # real archive-scale granules cannot be trusted to report a resolvable
        # units string.
        "units": MRMS_UNITS,
    }
    field.coords["lat"].attrs.update({"standard_name": "latitude", "units": "degrees_north"})
    field.coords["lon"].attrs.update({"standard_name": "longitude", "units": "degrees_east"})
    return field


def _coerce_timestamp(value: datetime | str) -> datetime:
    if isinstance(value, str):
        candidate = value.strip()
        if candidate.endswith("Z"):
            candidate = f"{candidate[:-1]}+00:00"
        try:
            value = datetime.fromisoformat(candidate)
        except ValueError as exc:
            raise ValueError(f"timestamp must be ISO-8601, got {value!r}") from exc
    if not isinstance(value, datetime):
        raise TypeError("timestamp must be a datetime or ISO-8601 string")
    if value.tzinfo is not None:
        value = value.astimezone(UTC).replace(tzinfo=None)
    return value


def _stdlib_open(url: str) -> bytes:
    # This is the only production network seam.  Tests inject an opener and
    # never call it, making accidental live HTTP easy to detect in review.
    with urllib.request.urlopen(url, timeout=60.0) as response:
        return response.read()


def _http_status(exc: Exception) -> int | None:
    """Extract an HTTP status from urllib and deliberately tiny test doubles."""

    for name in ("code", "status", "status_code"):
        raw = getattr(exc, name, None)
        if raw is None:
            continue
        try:
            return int(raw)
        except (TypeError, ValueError):
            continue
    return None


def _validate_mrms_container(payload: bytes) -> None:
    """Reject successful HTTP error bodies before they can poison the cache.

    Public object stores can return a branded XML/HTML error document with a
    successful status through an intermediary.  A gzip header alone is not
    sufficient because an error document may itself be compressed, so this
    lightweight fetch-boundary check verifies both the gzip checksum and the
    GRIB2 envelope.  Product metadata remains the decoder's responsibility.
    """

    try:
        grib2 = gzip.decompress(payload)
    except (gzip.BadGzipFile, EOFError, OSError, zlib.error) as exc:
        raise MRMSDecodeError("MRMS response is not a valid gzip/GRIB2 container") from exc
    if (
        len(grib2) < 20
        or grib2[:4] != b"GRIB"
        or grib2[7] != 2
        or grib2[-4:] != b"7777"
        or int.from_bytes(grib2[8:16], byteorder="big") != len(grib2)
    ):
        raise MRMSDecodeError("MRMS response is not a valid gzip/GRIB2 container")


def _publish_atomically(payload: bytes, destination: Path) -> None:
    descriptor, temp_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.stem}.",
        suffix=".tmp",
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)


def _find_coordinate(
    field: xr.DataArray,
    aliases: tuple[str, ...],
    description: str,
) -> str:
    by_casefold = {name.casefold(): name for name in field.coords}
    for alias in aliases:
        if alias in by_casefold:
            return by_casefold[alias]
    raise MRMSDecodeError(
        f"MRMS QPE has no {description} coordinate; available: {list(field.coords)}"
    )


__all__ = [
    "DEFAULT_BACKOFF_SECONDS",
    "DEFAULT_MAX_ATTEMPTS",
    "MRMSDecodeError",
    "MRMSFetchError",
    "MRMS_PRODUCT",
    "MRMS_UNITS",
    "MRMS_URL_TEMPLATE",
    "build_mrms_url",
    "cache_path_for_url",
    "decode_mrms",
    "decode_mrms_grib2",
    "fetch_mrms",
    "normalize_mrms_dataarray",
]
