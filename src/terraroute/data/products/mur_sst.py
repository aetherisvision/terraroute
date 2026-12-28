"""Regional NASA Harmony subsetting and decoding for JPL MUR SST v4.1 (0.01 deg).

Wave 1 uses ``MUR-JPL-L4-GLOB-v4.1`` as the smooth-intensive coastal/frontal
sea surface temperature (SST) estate (``quantity_class="smooth_intensive"``,
units ``K``). Full daily global MUR SST granules are ``17999 x 36000`` at
``0.01 deg`` (~2.5 GB/day uncompressed), so this module **strictly refuses**
global or oversized bounding boxes and enforces regional NASA Harmony OGC API
Coverages subsetting before any network call.

Key invariants:
- **Regional subsetting cap:** enforces maximum latitude span
  (:data:`MAX_LAT_SPAN_DEG`), longitude span (:data:`MAX_LON_SPAN_DEG`), area
  (:data:`MAX_SUBSET_AREA_DEG2`), and estimated native cell count
  (:data:`MAX_ESTIMATED_CELLS`) so full global 2.5 GB/day requests fail closed
  with :class:`RegionalSubsetError`.
- **Antimeridian wrap support:** normalizes ``[-180, 180]``, ``[0, 360]``, and
  explicit antimeridian-crossing bounds (``lon_min > lon_max`` in ``[-180, 180]``
  or ``lon_min < 180 < lon_max`` in ``[0, 360]``) into one or two ``[-180, 180]``
  Harmony subset segments and stitches decoded segments onto a continuous
  monotonic longitude axis.
- **Explicit land/ice masking:** applies the GHRSST MUR ``mask`` flag
  (``mask == 1`` open ocean valid; land ``2``, open lake ``5``, sea ice ``9``,
  and lake ice ``13`` masked to ``NaN``) plus optional ``sea_ice_fraction > 0``
  masking, preserving ``smooth_intensive`` semantics and Kelvin (``K``) units.
- **Wave-1 holdout gate:** every fetch checks :class:`Wave1HoldoutGuard`
  (product scope, spatial block separation ``>= 400 km``, and temporal gap
  ``>= 7 days``) before touching cache, credentials, CMR, or Harmony.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import tempfile
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import h5py
import numpy as np
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field, model_validator

from terraroute.data.contract import QuantityClass
from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.imerg import EARTHDATA_TOKEN_ENV, EarthdataAuthRequired
from terraroute.study.holdout_wave1 import (
    Wave1HoldoutGuard,
    Wave1HoldoutManifest,
    Wave1Product,
    proposed_wave1_manifest,
    validate_wave1_product,
)

Opener = Callable[[str], bytes]

PRODUCT: Wave1Product = "mur_sst"
PRODUCT_ID = "MUR-JPL-L4-GLOB-v4.1"
COLLECTION_ID = "C1996881146-POCLOUD"
"""NASA PO.DAAC cloud CMR collection concept ID for JPL MUR SST v4.1."""

NATIVE_RESOLUTION_DEG = 0.01
DEFAULT_VARIABLE = "analysed_sst"
MASK_VARIABLE = "mask"
SEA_ICE_VARIABLE = "sea_ice_fraction"
DEFAULT_VARIABLES: tuple[str, ...] = (DEFAULT_VARIABLE, MASK_VARIABLE)

UNITS = "K"
QUANTITY_CLASS: QuantityClass = "smooth_intensive"

# GHRSST MUR SST v4.1 mask flag values (bitfield encoded in NetCDF int8/int16).
MASK_OPEN_OCEAN = 1
MASK_LAND = 2
MASK_OPEN_LAKE = 5
MASK_SEA_ICE = 9
MASK_LAKE_ICE = 13

# Physical Kelvin sanity bounds for open-ocean SST (seawater freezes near 271.3 K).
VALID_SST_MIN_K = 268.0
VALID_SST_MAX_K = 320.0

# Regional subsetting caps: Wave-1 blocks are 1.5 x 1.5 deg (~22,500 cells);
# capping subsets at <= 10 deg per axis and <= 36 deg^2 (~360k cells, ~3 MB)
# strictly refuses basin-wide and full global (~2.5 GB/day) pulls.
MAX_LAT_SPAN_DEG = 10.0
MAX_LON_SPAN_DEG = 10.0
MAX_SUBSET_AREA_DEG2 = 36.0
MAX_ESTIMATED_CELLS = 400_000
GLOBAL_DAILY_SIZE_GB_EST = 2.5

TERRAROUTE_INGEST_TOKEN_ENV = "TERRAROUTE_EARTHDATA_TOKEN"
"""Optional fallback Earthdata bearer token env var for Vertex Spot ``terraroute-ingest``."""

CMR_SEARCH_URL = (
    "https://cmr.earthdata.nasa.gov/search/granules.json"
    "?collection_concept_id={collection}&temporal={day}T00:00:00Z,{day}T23:59:59Z"
)
HARMONY_SUBSET_URL_TEMPLATE = (
    "https://harmony.earthdata.nasa.gov/{collection}/ogc-api-coverages/1.0.0/"
    "collections/{variables}/coverage/rangeset"
    "?granuleId={granule}&subset=lat({lat_min:g}:{lat_max:g})"
    "&subset=lon({lon_min:g}:{lon_max:g})&format=application/x-netcdf4"
)

_KELVIN_UNITS = frozenset({"k", "kelvin", "degk", "deg_k", "degrees_k"})
_SUBSET_AXIS_RE = re.compile(r"^(lat|lon)\(([-+0-9.eE]+):([-+0-9.eE]+)\)$")
_EPS = 1e-9


class RegionalSubsetError(ValueError):
    """A requested MUR SST subset exceeds regional limits or asks for a global scene."""


class MurSstDecodeError(ValueError):
    """A byte payload is not a decodable JPL MUR SST v4.1 regional NetCDF4/HDF5 subset."""


class HarmonySubsetError(RuntimeError):
    """CMR or NASA Harmony answered with an unexpected granule feed or subset payload."""


class RegionalBounds(BaseModel):
    """Regional bounding box that supports standard and antimeridian-wrapping longitudes.

    Accepted longitude conventions:
    - Standard ``[-180, 180]`` non-wrapping: ``-180 <= lon_min < lon_max <= 180``.
    - Explicit antimeridian wrap in ``[-180, 180]``: ``lon_min > lon_max`` with
      both in ``[-180, 180]`` (e.g., ``lon_min=179.0, lon_max=-179.0``).
    - ``[0, 360]`` convention: ``0 <= lon_min < lon_max <= 360`` (including
      antimeridian crossings such as ``lon_min=179.0, lon_max=181.0``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    region: str = Field(min_length=1)
    lat_min: float = Field(ge=-90.0, le=90.0)
    lat_max: float = Field(ge=-90.0, le=90.0)
    lon_min: float = Field(ge=-180.0, le=360.0)
    lon_max: float = Field(ge=-180.0, le=360.0)

    @model_validator(mode="after")
    def _validate_finite_and_lat(self) -> RegionalBounds:
        for name in ("lat_min", "lat_max", "lon_min", "lon_max"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.lat_min >= self.lat_max:
            raise ValueError("lat_min must be strictly smaller than lat_max")
        if self.lon_min == self.lon_max:
            raise ValueError("lon_min and lon_max must define a non-zero longitude span")
        if self.lon_min > self.lon_max and (self.lon_min > 180.0 or self.lon_max > 180.0):
            raise ValueError(
                "reversed longitude bounds with values > 180 are invalid; use either "
                "[-180, 180] wrap (e.g. 179..-179) or ascending [0, 360] (e.g. 179..181)"
            )
        return self


@dataclass(frozen=True)
class NormalizedRegionalBounds:
    """Validated regional bounds normalized for Harmony subsetting and GeoGrid stitching."""

    region: str
    lat_min: float
    lat_max: float
    lon_min_continuous: float
    lon_max_continuous: float
    crosses_antimeridian: bool
    segments: tuple[SpatialWindow, ...]

    @property
    def lat_span_deg(self) -> float:
        return self.lat_max - self.lat_min

    @property
    def lon_span_deg(self) -> float:
        return self.lon_max_continuous - self.lon_min_continuous

    @property
    def area_deg2(self) -> float:
        return self.lat_span_deg * self.lon_span_deg

    @property
    def estimated_cells(self) -> int:
        ny = max(1, math.ceil(self.lat_span_deg / NATIVE_RESOLUTION_DEG))
        nx = max(1, math.ceil(self.lon_span_deg / NATIVE_RESOLUTION_DEG))
        return ny * nx


@dataclass(frozen=True)
class MurSstFetchResult:
    """Decoded regional MUR SST field together with immutable Harmony provenance."""

    field: xr.DataArray
    urls: tuple[str, ...]
    bounds: NormalizedRegionalBounds
    day: date
    cached: bool
    granule_id: str | None = None

    @property
    def identity(self) -> str:
        """Canonical immutable fetch identity (exact Harmony URL or joined antimeridian URLs)."""
        return ";".join(self.urls)


def normalize_subset_bounds(
    bounds: SpatialWindow | RegionalBounds | NormalizedRegionalBounds,
    *,
    max_lat_span_deg: float = MAX_LAT_SPAN_DEG,
    max_lon_span_deg: float = MAX_LON_SPAN_DEG,
    max_area_deg2: float = MAX_SUBSET_AREA_DEG2,
    max_cells: int = MAX_ESTIMATED_CELLS,
) -> NormalizedRegionalBounds:
    """Normalize standard or antimeridian-crossing bounds and enforce regional subset caps.

    Strictly refuses global (``180 x 360 deg``, ~2.5 GB/day) or oversized regional
    bounding boxes with :class:`RegionalSubsetError`.
    """
    if isinstance(bounds, NormalizedRegionalBounds):
        raw = RegionalBounds(
            region=bounds.region,
            lat_min=bounds.lat_min,
            lat_max=bounds.lat_max,
            lon_min=bounds.lon_min_continuous,
            lon_max=bounds.lon_max_continuous,
        )
    elif isinstance(bounds, SpatialWindow):
        raw = RegionalBounds(
            region=bounds.region,
            lat_min=bounds.lat_min,
            lat_max=bounds.lat_max,
            lon_min=bounds.lon_min,
            lon_max=bounds.lon_max,
        )
    elif isinstance(bounds, RegionalBounds):
        raw = bounds
    else:
        raise TypeError(
            "bounds must be a SpatialWindow, RegionalBounds, or NormalizedRegionalBounds"
        )

    lat_min = float(raw.lat_min)
    lat_max = float(raw.lat_max)
    lon_min = float(raw.lon_min)
    lon_max = float(raw.lon_max)

    crosses_antimeridian = False
    segments: tuple[SpatialWindow, ...]

    if lon_max > 180.0:
        # [0, 360] longitude convention (or [-180, 360] with east edge > 180).
        if lon_min >= 180.0:
            # Entirely in the western hemisphere; fold cleanly into [-180, 180].
            lon_min_c = lon_min - 360.0
            lon_max_c = lon_max - 360.0
            segments = (
                SpatialWindow(
                    region=raw.region,
                    lat_min=lat_min,
                    lat_max=lat_max,
                    lon_min=lon_min_c,
                    lon_max=lon_max_c,
                ),
            )
        else:
            # Crosses the 180-degree antimeridian: [lon_min, 180] U [-180, lon_max - 360].
            lon_span = lon_max - lon_min
            if lon_span >= 360.0 - _EPS:
                raise RegionalSubsetError(
                    f"MUR SST subset {raw.region!r} spans {lon_span:.2f} deg longitude; "
                    f"full global ~{GLOBAL_DAILY_SIZE_GB_EST:.1f} GB/day requests are prohibited"
                )
            lon_min_c = lon_min
            lon_max_c = lon_max
            west_hemi_max = lon_max - 360.0
            if west_hemi_max <= -180.0 + _EPS:
                segments = (
                    SpatialWindow(
                        region=raw.region,
                        lat_min=lat_min,
                        lat_max=lat_max,
                        lon_min=lon_min_c,
                        lon_max=180.0,
                    ),
                )
            else:
                crosses_antimeridian = True
                segments = (
                    SpatialWindow(
                        region=f"{raw.region}-east-hemi",
                        lat_min=lat_min,
                        lat_max=lat_max,
                        lon_min=lon_min_c,
                        lon_max=180.0,
                    ),
                    SpatialWindow(
                        region=f"{raw.region}-west-hemi",
                        lat_min=lat_min,
                        lat_max=lat_max,
                        lon_min=-180.0,
                        lon_max=west_hemi_max,
                    ),
                )
    elif lon_min < lon_max:
        # Standard non-wrapping [-180, 180] window.
        lon_min_c = lon_min
        lon_max_c = lon_max
        segments = (
            SpatialWindow(
                region=raw.region,
                lat_min=lat_min,
                lat_max=lat_max,
                lon_min=lon_min_c,
                lon_max=lon_max_c,
            ),
        )
    else:
        # Explicit antimeridian wrap in [-180, 180]: lon_min > lon_max.
        if abs(lon_min - 180.0) <= _EPS:
            lon_min_c = -180.0
            lon_max_c = lon_max
            segments = (
                SpatialWindow(
                    region=raw.region,
                    lat_min=lat_min,
                    lat_max=lat_max,
                    lon_min=-180.0,
                    lon_max=lon_max,
                ),
            )
        elif abs(lon_max + 180.0) <= _EPS:
            lon_min_c = lon_min
            lon_max_c = 180.0
            segments = (
                SpatialWindow(
                    region=raw.region,
                    lat_min=lat_min,
                    lat_max=lat_max,
                    lon_min=lon_min,
                    lon_max=180.0,
                ),
            )
        else:
            lon_min_c = lon_min
            lon_max_c = lon_max + 360.0
            crosses_antimeridian = True
            segments = (
                SpatialWindow(
                    region=f"{raw.region}-east-hemi",
                    lat_min=lat_min,
                    lat_max=lat_max,
                    lon_min=lon_min,
                    lon_max=180.0,
                ),
                SpatialWindow(
                    region=f"{raw.region}-west-hemi",
                    lat_min=lat_min,
                    lat_max=lat_max,
                    lon_min=-180.0,
                    lon_max=lon_max,
                ),
            )

    normalized = NormalizedRegionalBounds(
        region=raw.region,
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min_continuous=lon_min_c,
        lon_max_continuous=lon_max_c,
        crosses_antimeridian=crosses_antimeridian,
        segments=segments,
    )
    _enforce_regional_cap(
        normalized,
        max_lat_span_deg=max_lat_span_deg,
        max_lon_span_deg=max_lon_span_deg,
        max_area_deg2=max_area_deg2,
        max_cells=max_cells,
    )
    return normalized


def _enforce_regional_cap(
    bounds: NormalizedRegionalBounds,
    *,
    max_lat_span_deg: float,
    max_lon_span_deg: float,
    max_area_deg2: float,
    max_cells: int,
) -> None:
    if bounds.lat_span_deg > max_lat_span_deg + _EPS:
        raise RegionalSubsetError(
            f"MUR SST subset {bounds.region!r} latitude span {bounds.lat_span_deg:.3f} deg "
            f"exceeds regional cap {max_lat_span_deg:.1f} deg "
            f"(full global ~{GLOBAL_DAILY_SIZE_GB_EST:.1f} GB/day requests are refused)"
        )
    if bounds.lon_span_deg > max_lon_span_deg + _EPS:
        raise RegionalSubsetError(
            f"MUR SST subset {bounds.region!r} longitude span {bounds.lon_span_deg:.3f} deg "
            f"exceeds regional cap {max_lon_span_deg:.1f} deg "
            f"(full global ~{GLOBAL_DAILY_SIZE_GB_EST:.1f} GB/day requests are refused)"
        )
    if bounds.area_deg2 > max_area_deg2 + _EPS:
        raise RegionalSubsetError(
            f"MUR SST subset {bounds.region!r} bounding-box area {bounds.area_deg2:.3f} deg^2 "
            f"exceeds regional cap {max_area_deg2:.1f} deg^2 "
            f"(full global ~{GLOBAL_DAILY_SIZE_GB_EST:.1f} GB/day requests are refused)"
        )
    if bounds.estimated_cells > max_cells:
        raise RegionalSubsetError(
            f"MUR SST subset {bounds.region!r} estimates {bounds.estimated_cells:,} native "
            f"0.01-deg cells, exceeding regional cap {max_cells:,}"
        )


def wave1_mur_sst_development_windows(
    manifest: Wave1HoldoutManifest | None = None,
) -> dict[str, SpatialWindow]:
    """Return the Wave-1 E0 development coastal windows registered for ``mur_sst``."""
    active = manifest if manifest is not None else proposed_wave1_manifest()
    allowed = {
        name for name, products in active.region_products.items() if PRODUCT in products
    }
    return {
        window.region: window
        for window in active.development_regions
        if window.region in allowed
    }


def check_wave1_guard(
    guard: Wave1HoldoutGuard,
    bounds: SpatialWindow | RegionalBounds | NormalizedRegionalBounds,
    when: date | datetime,
    *,
    end: datetime | None = None,
) -> NormalizedRegionalBounds:
    """Enforce regional subsetting caps and :class:`Wave1HoldoutGuard` fail-closed.

    Checks product admission, every normalized spatial segment (preserving the
    parent region name so held-out region names cannot be masked by split
    suffixes), and the UTC temporal interval before any cache or network access.
    """
    validate_wave1_product(PRODUCT)
    guard.check_product(PRODUCT)
    normalized = normalize_subset_bounds(bounds)

    for seg in normalized.segments:
        probe = SpatialWindow(
            region=normalized.region,
            lat_min=seg.lat_min,
            lat_max=seg.lat_max,
            lon_min=seg.lon_min,
            lon_max=seg.lon_max,
        )
        guard.check_window(probe, product=PRODUCT)

    if isinstance(when, datetime):
        guard.check_time(PRODUCT, when, end)
    elif isinstance(when, date):
        guard.check_time(
            PRODUCT,
            datetime.combine(when, time.min, tzinfo=UTC),
            datetime.combine(when, time.max, tzinfo=UTC),
        )
    else:
        raise TypeError(f"when must be a date or datetime, got {type(when).__name__}")
    return normalized


def cmr_search_url(day: date) -> str:
    """Return the NASA CMR granule-search URL for one daily MUR SST v4.1 granule."""
    return CMR_SEARCH_URL.format(collection=COLLECTION_ID, day=day.isoformat())


def harmony_subset_url(
    granule_id: str,
    window: SpatialWindow,
    *,
    variables: Sequence[str] = DEFAULT_VARIABLES,
) -> str:
    """Build one validated regional NASA Harmony OGC API Coverages subset URL.

    For antimeridian-crossing windows, call :func:`harmony_subset_urls`, which
    splits the request cleanly into two ``[-180, 180]`` Harmony subset URLs.
    """
    if not isinstance(granule_id, str) or not granule_id.strip():
        raise ValueError("granule_id must be a non-empty CMR granule concept ID")
    normalized = normalize_subset_bounds(window)
    if normalized.crosses_antimeridian:
        raise ValueError(
            f"window {window.region!r} crosses the antimeridian; call harmony_subset_urls() "
            "to obtain the two [-180, 180] Harmony subset requests"
        )
    seg = normalized.segments[0]
    var_list = _normalize_variables(variables)
    url = HARMONY_SUBSET_URL_TEMPLATE.format(
        collection=COLLECTION_ID,
        variables=",".join(var_list),
        granule=granule_id.strip(),
        lat_min=seg.lat_min,
        lat_max=seg.lat_max,
        lon_min=seg.lon_min,
        lon_max=seg.lon_max,
    )
    validate_harmony_mur_url(url)
    return url


def harmony_subset_urls(
    granule_id: str,
    bounds: SpatialWindow | RegionalBounds | NormalizedRegionalBounds,
    *,
    variables: Sequence[str] = DEFAULT_VARIABLES,
) -> tuple[str, ...]:
    """Build one (normal) or two (antimeridian-wrapping) validated Harmony subset URLs."""
    normalized = normalize_subset_bounds(bounds)
    return tuple(
        harmony_subset_url(granule_id, seg, variables=variables)
        for seg in normalized.segments
    )


def validate_harmony_mur_url(url: str) -> None:
    """Validate that a Harmony URL targets MUR SST v4.1 and carries a bounded regional subset.

    Refuses non-HTTPS URLs, non-Harmony hosts, embedded credentials, missing
    ``subset=lat(...)`` / ``subset=lon(...)`` query parameters (which would
    download the full ~2.5 GB/day global file), or bounds exceeding the regional cap.
    """
    if not isinstance(url, str) or not url:
        raise ValueError("Harmony URL must be a non-empty string")
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or hostname != "harmony.earthdata.nasa.gov":
        raise ValueError("MUR SST subset URL must use HTTPS on harmony.earthdata.nasa.gov")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("MUR SST subset URL must not embed credentials")
    if parsed.fragment:
        raise ValueError("MUR SST subset URL must not contain a fragment")
    if COLLECTION_ID not in parsed.path or "/ogc-api-coverages/" not in parsed.path:
        raise ValueError(
            f"MUR SST Harmony URL path must target collection {COLLECTION_ID!r} "
            "via /ogc-api-coverages/"
        )

    query = parse_qs(parsed.query, strict_parsing=False)
    granules = query.get("granuleId", [])
    if len(granules) != 1 or not granules[0].strip():
        raise ValueError("MUR SST Harmony URL must specify a single granuleId")

    subsets = query.get("subset", [])
    parsed_axes: dict[str, tuple[float, float]] = {}
    for entry in subsets:
        match = _SUBSET_AXIS_RE.fullmatch(entry.strip())
        if match is None:
            continue
        axis, low_s, high_s = match.groups()
        parsed_axes[axis] = (float(low_s), float(high_s))

    if "lat" not in parsed_axes or "lon" not in parsed_axes:
        raise RegionalSubsetError(
            "MUR SST Harmony URL is missing explicit subset=lat(...) and subset=lon(...) "
            f"bounds; full global ~{GLOBAL_DAILY_SIZE_GB_EST:.1f} GB/day requests are refused"
        )
    lat_min, lat_max = parsed_axes["lat"]
    lon_min, lon_max = parsed_axes["lon"]
    normalize_subset_bounds(
        RegionalBounds(
            region="url-subset",
            lat_min=lat_min,
            lat_max=lat_max,
            lon_min=lon_min,
            lon_max=lon_max,
        )
    )


def _normalize_variables(variables: Sequence[str]) -> tuple[str, ...]:
    cleaned = tuple(v.strip() for v in variables if isinstance(v, str) and v.strip())
    if not cleaned:
        raise ValueError("variables must contain at least one MUR SST variable name")
    if DEFAULT_VARIABLE not in cleaned:
        raise ValueError(f"variables must include {DEFAULT_VARIABLE!r}")
    if MASK_VARIABLE not in cleaned:
        raise ValueError(
            f"variables must include {MASK_VARIABLE!r} so explicit land/ice masking can be applied"
        )
    return tuple(dict.fromkeys(cleaned))


def _anonymous_opener(url: str, *, timeout_s: float = 60.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310
        return response.read()


def _bearer_opener(token: str, *, timeout_s: float) -> Opener:
    def opener(url: str) -> bytes:
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
            return response.read()

    return opener


def _resolve_earthdata_token() -> str:
    for env_var in (EARTHDATA_TOKEN_ENV, TERRAROUTE_INGEST_TOKEN_ENV):
        token = os.environ.get(env_var, "").strip()
        if token:
            return token
    raise EarthdataAuthRequired(EARTHDATA_TOKEN_ENV)


def cmr_granule_id(day: date, *, opener: Opener | None = None) -> str:
    """Resolve the single ``MUR-JPL-L4-GLOB-v4.1`` CMR granule concept ID for ``day``."""
    payload = (opener or _anonymous_opener)(cmr_search_url(day))
    try:
        entries = json.loads(payload)["feed"]["entry"]
        ids = [str(entry["id"]) for entry in entries]
    except (ValueError, KeyError, TypeError) as error:
        raise HarmonySubsetError("the response is not a valid CMR granule feed") from error
    if not ids:
        raise HarmonySubsetError(
            f"CMR lists no {PRODUCT_ID} ({COLLECTION_ID}) granule on {day.isoformat()}"
        )
    if len(ids) != 1:
        raise HarmonySubsetError(
            f"CMR lists {len(ids)} {PRODUCT_ID} granules on {day.isoformat()}; expected one"
        )
    return ids[0]


def _segment_cache_path(
    day: date,
    segment: SpatialWindow,
    variables: tuple[str, ...],
    cache_dir: str | Path,
) -> Path:
    key = "|".join(
        (
            "harmony-mur-sst",
            COLLECTION_ID,
            ",".join(variables),
            day.isoformat(),
            f"{segment.lat_min:.6f}:{segment.lat_max:.6f}",
            f"{segment.lon_min:.6f}:{segment.lon_max:.6f}",
        )
    )
    return Path(cache_dir) / hashlib.sha256(key.encode("utf-8")).hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def decode_mur_sst(
    payload: bytes | bytearray | memoryview,
    *,
    variable: str = DEFAULT_VARIABLE,
    mask_variable: str = MASK_VARIABLE,
    sea_ice_variable: str = SEA_ICE_VARIABLE,
    max_sea_ice_fraction: float = 0.0,
) -> xr.DataArray:
    """Decode one MUR SST v4.1 NetCDF4/HDF5 regional subset into Kelvin ``DataArray(lat, lon)``.

    Applies CF ``_FillValue``/``missing_value`` masking prior to ``scale_factor``
    and ``add_offset`` unpacking, verifies Kelvin units, and applies the
    explicit GHRSST land/ice/lake mask (``mask == 1`` open ocean valid; land,
    lake, sea-ice, and lake-ice cells become ``NaN``). If ``sea_ice_fraction``
    is present, cells with finite ``sea_ice_fraction > max_sea_ice_fraction``
    are also masked to ``NaN``.
    """
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")
    if not variable or not variable.strip("/"):
        raise ValueError("variable must be a non-empty HDF5 dataset name")
    if max_sea_ice_fraction < 0.0 or max_sea_ice_fraction > 1.0:
        raise ValueError("max_sea_ice_fraction must lie in [0, 1]")

    try:
        with h5py.File(io.BytesIO(bytes(payload)), "r") as handle:
            sst_ds = _find_required_dataset(handle, variable)
            mask_ds = _find_required_dataset(handle, mask_variable)
            ice_ds = _find_optional_dataset(handle, sea_ice_variable)
            lat_ds = _find_coordinate_dataset(handle, sst_ds, ("lat", "latitude"))
            lon_ds = _find_coordinate_dataset(handle, sst_ds, ("lon", "longitude"))

            lat = _read_1d_coord(lat_ds, "lat")
            lon = _read_1d_coord(lon_ds, "lon")

            raw_sst = _orient_2d(_read_2d_array(sst_ds), len(lat), len(lon), sst_ds)
            raw_mask_float = _orient_2d(_read_2d_array(mask_ds), len(lat), len(lon), mask_ds)

            sst_missing = ~np.isfinite(raw_sst)
            for sentinel in _missing_sentinels(sst_ds):
                sst_missing |= raw_sst == sentinel

            scale = _numeric_attr(sst_ds, "scale_factor", default=1.0)
            offset = _numeric_attr(sst_ds, "add_offset", default=0.0)
            sst = raw_sst * scale + offset
            sst[sst_missing | ~np.isfinite(sst)] = np.nan

            raw_units = _text_attr(sst_ds, ("units", "Units"), default="")
            if not raw_units or raw_units.strip().casefold() not in _KELVIN_UNITS:
                raise MurSstDecodeError(
                    f"MUR SST variable {sst_ds.name!r} must carry Kelvin ('K'/'kelvin') units, "
                    f"got {raw_units!r}"
                )

            mask_missing = ~np.isfinite(raw_mask_float)
            for sentinel in _missing_sentinels(mask_ds):
                mask_missing |= raw_mask_float == sentinel
            mask_int = np.where(mask_missing, 0, np.rint(raw_mask_float)).astype(np.int16)

            open_ocean = (~mask_missing) & (mask_int == MASK_OPEN_OCEAN)
            if ice_ds is not None:
                raw_ice = _orient_2d(_read_2d_array(ice_ds), len(lat), len(lon), ice_ds)
                ice_missing = ~np.isfinite(raw_ice)
                for sentinel in _missing_sentinels(ice_ds):
                    ice_missing |= raw_ice == sentinel
                ice_scale = _numeric_attr(ice_ds, "scale_factor", default=1.0)
                ice_offset = _numeric_attr(ice_ds, "add_offset", default=0.0)
                ice_vals = np.where(ice_missing, np.nan, raw_ice * ice_scale + ice_offset)
                open_ocean &= np.isnan(ice_vals) | (ice_vals <= max_sea_ice_fraction)

            # Enforce explicit land/ice/lake masking onto SST values.
            sst_masked = np.where(open_ocean & np.isfinite(sst), sst, np.nan)
            ocean_valid = np.isfinite(sst_masked)

            if ocean_valid.any():
                min_k = float(np.nanmin(sst_masked))
                max_k = float(np.nanmax(sst_masked))
                if min_k < VALID_SST_MIN_K or max_k > VALID_SST_MAX_K:
                    raise MurSstDecodeError(
                        f"decoded MUR SST range [{min_k:.2f}, {max_k:.2f}] K falls outside "
                        f"physical Kelvin bounds [{VALID_SST_MIN_K:.1f}, {VALID_SST_MAX_K:.1f}] K"
                    )

            source_path = sst_ds.name
            var_name = source_path.rsplit("/", maxsplit=1)[-1]
            long_name = _text_attr(
                sst_ds,
                ("long_name", "LongName"),
                default="analysed sea surface temperature",
            )
    except MurSstDecodeError:
        raise
    except OSError as exc:
        raise MurSstDecodeError(
            f"payload is not a readable HDF5/netCDF4 MUR SST subset: {exc}"
        ) from exc

    da = xr.DataArray(
        sst_masked,
        dims=("lat", "lon"),
        coords={
            "lat": ("lat", lat, {"standard_name": "latitude", "units": "degrees_north"}),
            "lon": ("lon", lon, {"standard_name": "longitude", "units": "degrees_east"}),
            "ocean_mask": (("lat", "lon"), ocean_valid),
            "raw_mask": (("lat", "lon"), mask_int),
        },
        name=var_name,
        attrs={
            "units": UNITS,
            "long_name": long_name,
            "quantity_class": QUANTITY_CLASS,
            "semantics": QUANTITY_CLASS,
            "product": PRODUCT_ID,
            "collection_id": COLLECTION_ID,
            "native_resolution_deg": NATIVE_RESOLUTION_DEG,
            "source_hdf5_path": source_path,
            "mask_rule": "mask == 1 (open ocean valid); land/ice/lake masked to NaN",
            "open_ocean_fraction": float(ocean_valid.mean()),
            "land_fraction": float((mask_int == MASK_LAND).mean()),
            "ice_fraction": float(
                ((mask_int == MASK_SEA_ICE) | (mask_int == MASK_LAKE_ICE)).mean()
            ),
            "lake_fraction": float((mask_int == MASK_OPEN_LAKE).mean()),
        },
    )

    if np.any(np.diff(lat) < 0):
        da = da.sortby("lat")
    if np.any(np.diff(lon) < 0):
        da = da.sortby("lon")
    if np.any(np.diff(da["lat"].values) <= 0) or np.any(np.diff(da["lon"].values) <= 0):
        raise MurSstDecodeError("MUR SST lat/lon coordinates contain duplicate values")
    return da


def stitch_antimeridian_subsets(
    east_hemisphere: xr.DataArray,
    west_hemisphere: xr.DataArray,
) -> xr.DataArray:
    """Stitch two decoded ``[-180, 180]`` subsets across the 180-degree antimeridian.

    ``east_hemisphere`` covers ``[lon_min, 180]`` (positive eastern longitudes) and
    ``west_hemisphere`` covers ``[-180, lon_max]`` (negative western longitudes).
    The western segment's longitudes are shifted by ``+360`` degrees so the
    combined grid is strictly increasing across ``180.0`` (e.g. ``179.0..181.0``),
    ready for :class:`~terraroute.study.operators.geographic.GeoGrid`.
    """
    east = east_hemisphere.sortby("lat").sortby("lon")
    west = west_hemisphere.sortby("lat").sortby("lon")

    if east.sizes["lat"] != west.sizes["lat"] or not np.allclose(
        east["lat"].values, west["lat"].values, rtol=0.0, atol=1e-6
    ):
        raise MurSstDecodeError(
            "antimeridian MUR SST segments have mismatched latitude coordinates"
        )
    if float(east["lon"].values[0]) < 0.0:
        raise MurSstDecodeError("east_hemisphere segment must have non-negative longitudes")
    if float(west["lon"].values[-1]) > 0.0:
        raise MurSstDecodeError("west_hemisphere segment must have non-positive longitudes")

    west_shifted = west.assign_coords(lon=("lon", west["lon"].values + 360.0))
    # Drop an exact duplicate 180.0 meridian if Harmony returned both +180.0 and -180.0.
    if abs(float(west_shifted["lon"].values[0]) - float(east["lon"].values[-1])) <= 1e-7:
        west_shifted = west_shifted.isel(lon=slice(1, None))

    combined = xr.concat([east, west_shifted], dim="lon", combine_attrs="override")
    lon_vals = combined["lon"].values
    if np.any(np.diff(lon_vals) <= 0):
        raise MurSstDecodeError("stitched antimeridian longitude axis is not strictly increasing")

    ocean_valid = np.isfinite(combined.values)
    raw_mask = np.asarray(combined["raw_mask"].values, dtype=np.int16)
    combined.attrs.update(
        {
            "units": UNITS,
            "quantity_class": QUANTITY_CLASS,
            "semantics": QUANTITY_CLASS,
            "product": PRODUCT_ID,
            "collection_id": COLLECTION_ID,
            "crosses_antimeridian": True,
            "open_ocean_fraction": float(ocean_valid.mean()),
            "land_fraction": float((raw_mask == MASK_LAND).mean()),
            "ice_fraction": float(
                ((raw_mask == MASK_SEA_ICE) | (raw_mask == MASK_LAKE_ICE)).mean()
            ),
            "lake_fraction": float((raw_mask == MASK_OPEN_LAKE).mean()),
        }
    )
    return combined


def fetch_mur_sst_subset(
    guard: Wave1HoldoutGuard,
    bounds: SpatialWindow | RegionalBounds | NormalizedRegionalBounds,
    day: date,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    cmr_opener: Opener | None = None,
    variables: Sequence[str] = DEFAULT_VARIABLES,
    timeout_s: float = 600.0,
) -> MurSstFetchResult:
    """Fetch (or load from cache) a regional MUR SST v4.1 Harmony subset behind the guard.

    Execution order is fail-closed:
    1. Normalize regional bounds and enforce regional degree-span / area / cell caps.
    2. Enforce :class:`Wave1HoldoutGuard` (product, every spatial segment, and UTC day).
    3. Serve from local content cache when present (requires neither token nor network).
    4. Require NASA Earthdata bearer token (``OG_SOURCE_NASA_EARTHDATA_TOKEN`` or
       ``TERRAROUTE_EARTHDATA_TOKEN``).
    5. Resolve single daily CMR granule, build validated regional Harmony URL(s),
       fetch and decode with explicit land/ice masking BEFORE caching, and stitch
       antimeridian segments onto a continuous longitude grid if needed.
    """
    var_tuple = _normalize_variables(variables)
    normalized = check_wave1_guard(guard, bounds, day)

    cache_paths = [
        _segment_cache_path(day, seg, var_tuple, cache_dir) for seg in normalized.segments
    ]
    url_paths = [path.with_suffix(".url") for path in cache_paths]

    if all(p.is_file() and u.is_file() for p, u in zip(cache_paths, url_paths, strict=True)):
        cached_urls = tuple(u.read_text(encoding="utf-8").strip() for u in url_paths)
        for url in cached_urls:
            validate_harmony_mur_url(url)
        decoded_parts = [decode_mur_sst(p.read_bytes()) for p in cache_paths]
        field = (
            stitch_antimeridian_subsets(decoded_parts[0], decoded_parts[1])
            if len(decoded_parts) == 2
            else decoded_parts[0]
        )
        return MurSstFetchResult(
            field=field,
            urls=cached_urls,
            bounds=normalized,
            day=day,
            cached=True,
            granule_id=None,
        )

    token = _resolve_earthdata_token()
    granule_id = cmr_granule_id(day, opener=cmr_opener)
    urls = harmony_subset_urls(granule_id, normalized, variables=var_tuple)
    effective_opener = opener or _bearer_opener(token, timeout_s=timeout_s)

    payloads: list[bytes] = []
    decoded_parts = []
    for url in urls:
        validate_harmony_mur_url(url)
        raw = bytes(effective_opener(url))
        try:
            decoded = decode_mur_sst(raw)
        except (MurSstDecodeError, ValueError, OSError) as error:
            raise HarmonySubsetError(
                f"Harmony response is not a decodable MUR SST subset ({len(raw)} bytes): {error}"
            ) from error
        payloads.append(raw)
        decoded_parts.append(decoded)

    field = (
        stitch_antimeridian_subsets(decoded_parts[0], decoded_parts[1])
        if len(decoded_parts) == 2
        else decoded_parts[0]
    )

    for path, url_path, raw, url in zip(cache_paths, url_paths, payloads, urls, strict=True):
        _atomic_write(path, raw)
        _atomic_write(url_path, url.encode("utf-8"))

    return MurSstFetchResult(
        field=field,
        urls=urls,
        bounds=normalized,
        day=day,
        cached=False,
        granule_id=granule_id,
    )


def _find_optional_dataset(handle: h5py.File, variable: str) -> h5py.Dataset | None:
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
        return None
    if len(matches) > 1:
        raise MurSstDecodeError(
            f"MUR SST variable {variable!r} is ambiguous: {[m.name for m in matches]}"
        )
    return matches[0]


def _find_required_dataset(handle: h5py.File, variable: str) -> h5py.Dataset:
    found = _find_optional_dataset(handle, variable)
    if found is None:
        raise MurSstDecodeError(f"missing required MUR SST variable {variable!r}")
    return found


def _find_coordinate_dataset(
    handle: h5py.File,
    data_set: h5py.Dataset,
    candidates: tuple[str, ...],
) -> h5py.Dataset:
    folded = {c.casefold() for c in candidates}
    for group in (data_set.parent, handle):
        for key, item in group.items():
            if isinstance(item, h5py.Dataset) and key.casefold() in folded:
                return item
    raise MurSstDecodeError(
        f"missing {candidates[0]!r} coordinate beside MUR SST variable {data_set.name!r}"
    )


def _read_1d_coord(data_set: h5py.Dataset, name: str) -> np.ndarray:
    values = np.asarray(data_set[...], dtype=np.float64).squeeze()
    if values.ndim != 1 or values.size < 2:
        raise MurSstDecodeError(
            f"MUR SST coordinate {name!r} must be 1-D with at least two values"
        )
    if not np.isfinite(values).all():
        raise MurSstDecodeError(f"MUR SST coordinate {name!r} contains non-finite values")
    return values


def _read_2d_array(data_set: h5py.Dataset) -> np.ndarray:
    values = np.asarray(data_set[...], dtype=np.float64)
    while values.ndim > 2:
        singleton_axes = [axis for axis, size in enumerate(values.shape) if size == 1]
        if not singleton_axes:
            raise MurSstDecodeError(
                f"MUR SST variable {data_set.name!r} has non-singleton extra axes: {data_set.shape}"
            )
        values = np.squeeze(values, axis=singleton_axes[0])
    if values.ndim != 2:
        raise MurSstDecodeError(
            f"MUR SST variable {data_set.name!r} must be 2-D after squeezing singleton axes"
        )
    return values


def _orient_2d(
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
        dims = _dimension_names(data_set)
        if not dims or dims[-2:] == ("lat", "lon"):
            return np.array(values, copy=True)
        if dims[-2:] == ("lon", "lat"):
            return np.array(values.T, copy=True)
        raise MurSstDecodeError(
            f"MUR SST variable {data_set.name!r} has ambiguous square shape {values.shape}"
        )
    raise MurSstDecodeError(
        f"MUR SST variable {data_set.name!r} shape {values.shape} does not match "
        f"(lat={n_lat}, lon={n_lon})"
    )


def _dimension_names(data_set: h5py.Dataset) -> tuple[str, ...]:
    aliases = {"latitude": "lat", "longitude": "lon"}
    for key in ("DimensionNames", "dimension_names", "dimensions"):
        if key not in data_set.attrs:
            continue
        raw = data_set.attrs[key]
        text = _as_text(raw)
        parts = [aliases.get(p.casefold(), p.casefold()) for p in text.replace(",", " ").split()]
        spatial = tuple(p for p in parts if p not in {"time", "t"})
        if len(spatial) >= 2:
            return spatial
    scales: list[str] = []
    for axis in data_set.dims:
        attached = list(axis.values())
        if not attached:
            return ()
        label = attached[0].name.rsplit("/", maxsplit=1)[-1].casefold()
        scales.append(aliases.get(label, label))
    spatial = tuple(p for p in scales if p not in {"time", "t"})
    return spatial if len(spatial) >= 2 else ()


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
        raise MurSstDecodeError(f"attribute {name!r} on {data_set.name!r} must be scalar")
    value = float(raw[0])
    if not math.isfinite(value):
        raise MurSstDecodeError(f"attribute {name!r} on {data_set.name!r} must be finite")
    return value


def _text_attr(data_set: h5py.Dataset, names: tuple[str, ...], *, default: str) -> str:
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


__all__ = [
    "CMR_SEARCH_URL",
    "COLLECTION_ID",
    "DEFAULT_VARIABLE",
    "DEFAULT_VARIABLES",
    "EARTHDATA_TOKEN_ENV",
    "GLOBAL_DAILY_SIZE_GB_EST",
    "HARMONY_SUBSET_URL_TEMPLATE",
    "MASK_LAKE_ICE",
    "MASK_LAND",
    "MASK_OPEN_LAKE",
    "MASK_OPEN_OCEAN",
    "MASK_SEA_ICE",
    "MASK_VARIABLE",
    "MAX_ESTIMATED_CELLS",
    "MAX_LAT_SPAN_DEG",
    "MAX_LON_SPAN_DEG",
    "MAX_SUBSET_AREA_DEG2",
    "NATIVE_RESOLUTION_DEG",
    "PRODUCT",
    "PRODUCT_ID",
    "QUANTITY_CLASS",
    "SEA_ICE_VARIABLE",
    "TERRAROUTE_INGEST_TOKEN_ENV",
    "UNITS",
    "VALID_SST_MAX_K",
    "VALID_SST_MIN_K",
    "EarthdataAuthRequired",
    "HarmonySubsetError",
    "MurSstDecodeError",
    "MurSstFetchResult",
    "NormalizedRegionalBounds",
    "RegionalBounds",
    "RegionalSubsetError",
    "check_wave1_guard",
    "cmr_granule_id",
    "cmr_search_url",
    "decode_mur_sst",
    "fetch_mur_sst_subset",
    "harmony_subset_url",
    "harmony_subset_urls",
    "normalize_subset_bounds",
    "stitch_antimeridian_subsets",
    "validate_harmony_mur_url",
    "wave1_mur_sst_development_windows",
]
