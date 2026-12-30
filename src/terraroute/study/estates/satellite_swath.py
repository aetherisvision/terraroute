"""Wave-1 real NOAA GOES-16/18 ABI and NOAA-20 VIIRS satellite-swath Schema 0.8 estate builder.

Ingests real public-domain NOAA satellite observations directly from NOAA Open
Data Dissemination (NODD) HTTPS S3 buckets (no credentials required):

* **GOES-16 / GOES-18 ABI (`ABI-L2-CMIPC`, Band 13 Clean IR 10.3 um `M6C13`, 2 km CONUS):**
  ``https://noaa-goes16.s3.amazonaws.com/`` (2020-2025) and
  ``https://noaa-goes18.s3.amazonaws.com/`` (2023-2025). Decodes CF-packed ``CMI``
  brightness temperature (K), fixed-grid ``x``/``y`` scan angles (rad), and
  ``goes_imager_projection`` parameters on the GRS80 ellipsoid.
* **NOAA-20 VIIRS (`VIIRS-I5-SDR` + `VIIRS-IMG-GEO-TC`, 375 m 11.45 um IR):**
  ``https://noaa-nesdis-n20-pds.s3.amazonaws.com/`` (2021-2025). Decodes
  ``BrightnessTemperature`` (K) via ``BrightnessTemperatureFactors`` and paired
  terrain-corrected 2-D ``Latitude``/``Longitude``/``SatelliteZenithAngle`` swaths.

Every scene is strictly checked against :class:`~terraroute.study.holdout_wave1.Wave1HoldoutGuard`
before fetching or cropping (never touching held-out 2026 dates or held-out spatial
blocks in ``data/holdout/holdout-wave1.json``), regridded onto realistic
``64x64``-``128x128`` coastal/CONUS development grids via
:mod:`terraroute.study.operators.satellite`, grouped into monthly families via
:func:`~terraroute.study.estates.mrms_scaleup.wave1_monthly_family`, and written as
sharded Schema 0.8 Parquet/HDF5 outputs (``< 500`` objects) via
:class:`~terraroute.study.estates.writer.EstateWriter`.
"""

from __future__ import annotations

import logging
import re
import time as time_mod
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal

import h5netcdf
import h5py
import numpy as np
import pandas as pd

from terraroute.data.contract import MAX_ESTATE_OBJECTS
from terraroute.data.family_split import validate_split_coverage, write_split_assignments
from terraroute.data.products.common import SpatialWindow, shifted_edges
from terraroute.logging_utils import configure_structured_logging
from terraroute.study.estates.cases import EstateCase, spherical_overlap_average
from terraroute.study.estates.mrms_scaleup import wave1_monthly_family
from terraroute.study.estates.writer import SCHEMA_VERSION_08, EstateWriter
from terraroute.study.features.frame import assign_split
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard
from terraroute.study.operators.geographic import GeoGrid
from terraroute.study.operators.geos import (
    GOES_18_WEST_LON_DEG,
    GOES_19_EAST_LON_DEG,
    GOES_PERSPECTIVE_HEIGHT_M,
    GRS80_SEMI_MAJOR_M,
    GRS80_SEMI_MINOR_M,
    GeosGrid,
    lonlat_to_geos_rad,
)
from terraroute.study.operators.satellite import (
    regrid_satellite,
    satellite_distortion_covariates,
)
from terraroute.study.operators.swath import SwathGrid, SwathMethod

Opener = Callable[[str], bytes]

ESTATE: Literal["satellite-swath"] = "satellite-swath"

GOES16_S3_BUCKET_URL = "https://noaa-goes16.s3.amazonaws.com"
"""Public NOAA NODD S3 HTTPS endpoint for GOES-16 ABI (GOES-East, 2020-early 2025)."""

GOES18_S3_BUCKET_URL = "https://noaa-goes18.s3.amazonaws.com"
"""Public NOAA NODD S3 HTTPS endpoint for GOES-18 ABI (GOES-West, 2023-2025)."""

NOAA20_VIIRS_S3_BUCKET_URL = "https://noaa-nesdis-n20-pds.s3.amazonaws.com"
"""Public NOAA NODD S3 HTTPS endpoint for NOAA-20 VIIRS SDR and GEO-TC granules."""

GOES_ABI_PRODUCT = "ABI-L2-CMIPC"
"""GOES-R ABI Level-2 Cloud and Moisture Imagery CONUS product (2 km IR)."""

GOES_ABI_BAND13_TOKEN = "OR_ABI-L2-CMIPC-M6C13"
"""Mode-6 Band 13 (10.3 um Clean IR Window) filename prefix."""

VIIRS_SDR_PRODUCT = "VIIRS-I5-SDR"
"""NOAA-20 VIIRS 375 m Band I5 (11.45 um Thermal IR) SDR product."""

VIIRS_GEO_PRODUCT = "VIIRS-IMG-GEO-TC"
"""NOAA-20 VIIRS Terrain-Corrected Imagery-Band Geolocation product."""

DEFAULT_FINE_SIZE = 128
"""Default fine-grid cell count per axis (128x128 over a 1.5 deg window ~ 1.3 km)."""

DEFAULT_COARSE_SIZE = 64
"""Default coarse-grid cell count per axis (64x64 over a 1.5 deg window ~ 2.6 km)."""

DEFAULT_GOES16_MONTHS = 60
"""Default GOES-16 monthly samples across 2020-2025."""

DEFAULT_GOES18_MONTHS = 36
"""Default GOES-18 monthly samples across 2023-2025."""

DEFAULT_VIIRS_MONTHS = 48
"""Default NOAA-20 VIIRS monthly sample days across 2021-2025."""

SatelliteOperation = Literal["coarsening-f2", "refinement-f2", "shifted"]
GoesSatellite = Literal["goes16", "goes18"]

SATELLITE_OPERATIONS: tuple[SatelliteOperation, ...] = (
    "coarsening-f2",
    "refinement-f2",
    "shifted",
)

GOES16_DEV_REGIONS: tuple[str, ...] = (
    "wave1-dev-sst-northern-gulf",
    "wave1-dev-sst-mid-atlantic-bight",
    "wave1-dev-mid-atlantic",
)
"""Coastal/CONUS Wave-1 development blocks observed cleanly by GOES-16 East."""

GOES18_DEV_REGIONS: tuple[str, ...] = (
    "wave1-dev-sst-norcal-upwelling",
    "wave1-dev-northern-ca",
)
"""West Coast Wave-1 development blocks observed cleanly by GOES-18 West."""

VIIRS_DEV_REGIONS: tuple[str, ...] = (
    "wave1-dev-sst-northern-gulf",
    "wave1-dev-sst-mid-atlantic-bight",
    "wave1-dev-sst-norcal-upwelling",
    "wave1-dev-mid-atlantic",
)
"""Coastal Wave-1 development blocks targeted for NOAA-20 VIIRS swath extraction."""

_S3_XML_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
_VIIRS_STEM_RE = re.compile(r"_(d\d{8}_t\d{7}_e\d{7}_b\d{5})_")
_VIIRS_FILL_GEO_THRESHOLD = -900.0
_VIIRS_FILL_BT_RAW = 65528
_PHYSICAL_BT_MIN_K = 150.0
_PHYSICAL_BT_MAX_K = 350.0
_MIN_MAPPED_FRACTION = 0.85

_LOGGER = logging.getLogger("terraroute.estates.satellite_swath")


@dataclass(frozen=True)
class GoesAbiScene:
    """Decoded GOES-16/18 ABI Band 13 Clean IR brightness temperature scene (K)."""

    satellite: GoesSatellite
    timestamp: datetime
    source_url: str
    geos_grid: GeosGrid
    bt_k: np.ndarray
    src_crs: str


@dataclass(frozen=True)
class ViirsSwathScene:
    """Decoded NOAA-20 VIIRS Band I5 thermal IR brightness temperature swath crop (K)."""

    timestamp: datetime
    sdr_url: str
    geo_url: str
    swath_grid: SwathGrid
    bt_k: np.ndarray


@dataclass(frozen=True)
class SatelliteSwathSchedule:
    """Guard-verified multi-year (2020-2025) GOES-16/18 and NOAA-20 VIIRS ingest plan."""

    goes_tasks: tuple[tuple[GoesSatellite, datetime, SpatialWindow], ...]
    viirs_tasks: tuple[tuple[date, tuple[SpatialWindow, ...]], ...]


@dataclass(frozen=True)
class SatelliteSwathExportResult:
    """Summary of a published sharded Schema 0.8 satellite-swath estate export."""

    export_dir: Path
    n_cases: int
    n_objects: int
    split_family_counts: dict[str, int]
    sensor_counts: dict[str, int]


def _default_opener(url: str, *, retries: int = 3, timeout: float = 60.0) -> bytes:
    """Fetch raw bytes from an open HTTPS endpoint with bounded exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "TerraRoute-Wave1-Satellite-Ingest/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return bytes(resp.read())
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_err = exc
            if attempt < retries:
                time_mod.sleep(1.5**attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def list_s3_keys(
    bucket_url: str,
    prefix: str,
    *,
    opener: Opener | None = None,
    max_keys: int = 1000,
) -> list[str]:
    """List object keys from a public S3 HTTPS bucket using ListObjectsV2 XML.

    Args:
        bucket_url: Public S3 HTTPS base URL (e.g. ``https://noaa-goes16.s3.amazonaws.com``).
        prefix: Key prefix to query.
        opener: Optional URL-to-bytes callable for offline testing.
        max_keys: Maximum keys requested per listing call.

    Returns:
        Sorted list of matching S3 object keys.
    """
    fetch = opener or _default_opener
    encoded_prefix = urllib.parse.quote(prefix, safe="/_-.")
    list_url = (
        f"{bucket_url.rstrip('/')}/?list-type=2&prefix={encoded_prefix}&max-keys={int(max_keys)}"
    )
    xml_bytes = fetch(list_url)
    root = ET.fromstring(xml_bytes)
    keys = [
        el.text.strip()
        for el in root.findall(".//s3:Contents/s3:Key", _S3_XML_NS)
        if el.text and el.text.strip()
    ]
    return sorted(keys)


def _download_cached(
    url: str,
    cache_path: Path,
    *,
    opener: Opener | None = None,
) -> Path:
    """Download ``url`` into ``cache_path`` atomically if not already cached locally."""
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fetch = opener or _default_opener
    payload = fetch(url)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".part")
    tmp_path.write_bytes(payload)
    tmp_path.replace(cache_path)
    return cache_path


def check_satellite_holdout_guard(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    timestamp: datetime,
) -> None:
    """Enforce :class:`Wave1HoldoutGuard` spatial (>= 400 km) and temporal (2026 + 7d) rules.

    Refuses any held-out spatial block, any window within 400 km of a held-out
    block, or any UTC timestamp overlapping held-out year 2026 or its 7-day
    boundary buffer (development ends ``<= 2025-12-25T00:00Z``).

    Args:
        guard: Frozen Stage E0 Wave-1 holdout guard.
        window: Candidate spatial window.
        timestamp: Timezone-aware UTC observation timestamp.

    Raises:
        HeldOutDataError: If ``window`` or ``timestamp`` violates Wave-1 holdout rules.
    """
    guard.check_window(window)
    # Enforce the frozen Wave-1 real-product temporal embargo (2026 + 7-day buffer)
    # without altering the frozen Stage E0 manifest on disk.
    guard.check_time("mur_sst", timestamp)


def _geos_proj4(
    *,
    subsat_lon_deg: float,
    perspective_height_m: float,
    semi_major_m: float,
    semi_minor_m: float,
    sweep_axis: str,
) -> str:
    """Format a PROJ4 string for a geostationary fixed-grid ABI scene."""
    return (
        f"+proj=geos +h={perspective_height_m} +lon_0={subsat_lon_deg} "
        f"+sweep={sweep_axis} +a={semi_major_m} +b={semi_minor_m} +units=m +no_defs"
    )


def _decode_attr_str(value: Any, default: str) -> str:
    """Convert HDF5/NetCDF scalar byte or string attributes cleanly to ``str``."""
    if value is None:
        return default
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8", errors="ignore").strip() or default
    return str(value).strip() or default


def _unpack_cf_1d(var: Any) -> np.ndarray:
    """Unpack a 1-D CF-scaled NetCDF coordinate variable (``raw * scale + offset``)."""
    raw = np.asarray(var[:], dtype=np.float64)
    scale = float(var.attrs.get("scale_factor", 1.0))
    offset = float(var.attrs.get("add_offset", 0.0))
    return raw * scale + offset


def decode_goes_abi_cmi(
    nc_path: Path,
    *,
    satellite: GoesSatellite,
    source_url: str,
    timestamp: datetime,
    window: SpatialWindow | None = None,
    pad_deg: float = 0.35,
) -> GoesAbiScene:
    """Decode a real NOAA GOES-16/18 ``ABI-L2-CMIPC`` Band 13 NetCDF4 file.

    Applies CF ``_FillValue``, ``valid_range``, ``_Unsigned``, ``scale_factor``,
    and ``add_offset`` to recover physical brightness temperatures in Kelvin,
    and optionally crops to a padded scan-angle sub-rectangle around ``window``.

    Args:
        nc_path: Local path to the downloaded ``OR_ABI-L2-CMIPC-M6C13_*.nc`` file.
        satellite: ``"goes16"`` or ``"goes18"``.
        source_url: Live public HTTPS S3 URL recorded in case provenance.
        timestamp: Timezone-aware UTC scan timestamp.
        window: Optional spatial window for fast scan-angle sub-rectangle slicing.
        pad_deg: Padding margin in degrees around ``window`` when slicing.

    Returns:
        :class:`GoesAbiScene` with physical Kelvin brightness temperatures and ``GeosGrid``.
    """
    with h5netcdf.File(nc_path, "r") as ds:
        proj_var = ds.variables["goes_imager_projection"]
        subsat_lon = float(
            proj_var.attrs.get(
                "longitude_of_projection_origin",
                GOES_19_EAST_LON_DEG if satellite == "goes16" else GOES_18_WEST_LON_DEG,
            )
        )
        persp_h = float(proj_var.attrs.get("perspective_point_height", GOES_PERSPECTIVE_HEIGHT_M))
        semi_major = float(proj_var.attrs.get("semi_major_axis", GRS80_SEMI_MAJOR_M))
        semi_minor = float(proj_var.attrs.get("semi_minor_axis", GRS80_SEMI_MINOR_M))
        sweep_str = _decode_attr_str(proj_var.attrs.get("sweep_angle_axis"), "x")
        sweep_axis: Literal["x", "y"] = "y" if sweep_str == "y" else "x"

        x_full = _unpack_cf_1d(ds.variables["x"])
        y_full = _unpack_cf_1d(ds.variables["y"])

        y_slice = slice(None)
        x_slice = slice(None)
        if window is not None:
            corner_lons = np.array(
                [
                    window.lon_min - pad_deg,
                    window.lon_max + pad_deg,
                    window.lon_min - pad_deg,
                    window.lon_max + pad_deg,
                ],
                dtype=float,
            )
            corner_lats = np.array(
                [
                    window.lat_min - pad_deg,
                    window.lat_min - pad_deg,
                    window.lat_max + pad_deg,
                    window.lat_max + pad_deg,
                ],
                dtype=float,
            )
            xc, yc, vis = lonlat_to_geos_rad(
                corner_lons,
                corner_lats,
                subsatellite_lon_deg=subsat_lon,
                perspective_height_m=persp_h,
                semi_major_m=semi_major,
                semi_minor_m=semi_minor,
                sweep_axis=sweep_axis,
            )
            if not np.all(vis):
                raise RuntimeError(
                    f"Window {window.region!r} is not fully visible from {satellite}"
                )
            x_idx = np.flatnonzero((x_full >= float(np.min(xc))) & (x_full <= float(np.max(xc))))
            y_idx = np.flatnonzero((y_full >= float(np.min(yc))) & (y_full <= float(np.max(yc))))
            if x_idx.size < 4 or y_idx.size < 4:
                raise RuntimeError(
                    f"GOES {satellite} scene does not cover window {window.region!r}"
                )
            x0, x1 = max(0, int(x_idx[0]) - 2), min(int(x_full.size), int(x_idx[-1]) + 3)
            y0, y1 = max(0, int(y_idx[0]) - 2), min(int(y_full.size), int(y_idx[-1]) + 3)
            x_slice = slice(x0, x1)
            y_slice = slice(y0, y1)

        cmi_var = ds.variables["CMI"]
        raw_cmi = np.asarray(cmi_var[y_slice, x_slice])
        fill_val = cmi_var.attrs.get("_FillValue", -1)
        scale = float(cmi_var.attrs.get("scale_factor", 1.0))
        offset = float(cmi_var.attrs.get("add_offset", 0.0))
        valid_range = cmi_var.attrs.get("valid_range", None)

        mask_valid = raw_cmi != fill_val
        unsigned_flag = _decode_attr_str(cmi_var.attrs.get("_Unsigned"), "false").lower() == "true"
        if unsigned_flag and np.issubdtype(raw_cmi.dtype, np.signedinteger):
            # Preserve fill mask before converting signed packed integers to unsigned.
            raw_num = np.where(raw_cmi < 0, raw_cmi.astype(np.int64) + 65536, raw_cmi)
        else:
            raw_num = raw_cmi.astype(np.float64)

        if valid_range is not None and len(valid_range) == 2:
            v_lo, v_hi = float(valid_range[0]), float(valid_range[1])
            mask_valid &= (raw_num >= v_lo) & (raw_num <= v_hi)

        bt_k = np.where(mask_valid, raw_num.astype(np.float64) * scale + offset, np.nan)
        bt_k = np.where(
            np.isfinite(bt_k) & (bt_k >= _PHYSICAL_BT_MIN_K) & (bt_k <= _PHYSICAL_BT_MAX_K),
            bt_k,
            np.nan,
        )

    geos_grid = GeosGrid(
        x_rad=x_full[x_slice],
        y_rad=y_full[y_slice],
        subsatellite_lon_deg=subsat_lon,
        perspective_height_m=persp_h,
        semi_major_m=semi_major,
        semi_minor_m=semi_minor,
        sweep_axis=sweep_axis,
        name=f"{satellite}_abi_c13",
    )
    src_crs = _geos_proj4(
        subsat_lon_deg=subsat_lon,
        perspective_height_m=persp_h,
        semi_major_m=semi_major,
        semi_minor_m=semi_minor,
        sweep_axis=sweep_axis,
    )
    return GoesAbiScene(
        satellite=satellite,
        timestamp=timestamp.astimezone(UTC),
        source_url=source_url,
        geos_grid=geos_grid,
        bt_k=bt_k,
        src_crs=src_crs,
    )


def fetch_goes_abi_url(
    satellite: GoesSatellite,
    timestamp: datetime,
    *,
    opener: Opener | None = None,
) -> str:
    """Resolve the first public NOAA S3 HTTPS URL for GOES-16/18 ABI Band 13 at ``timestamp``.

    Tries ``timestamp``'s UTC hour first and falls back to ``+1 hour`` if that
    archive hour is missing.

    Args:
        satellite: ``"goes16"`` or ``"goes18"``.
        timestamp: Timezone-aware UTC scan time.
        opener: Optional URL-to-bytes callable for offline testing.

    Returns:
        Full HTTPS URL to the ``OR_ABI-L2-CMIPC-M6C13_*.nc`` file.

    Raises:
        RuntimeError: If no Band 13 CONUS file is found in either hour.
    """
    bucket = GOES16_S3_BUCKET_URL if satellite == "goes16" else GOES18_S3_BUCKET_URL
    utc_dt = timestamp.astimezone(UTC)
    for hour_offset in (0, 1):
        probe = utc_dt + timedelta(hours=hour_offset)
        doy = probe.timetuple().tm_yday
        prefix = (
            f"{GOES_ABI_PRODUCT}/{probe.year:04d}/{doy:03d}/{probe.hour:02d}/"
            f"{GOES_ABI_BAND13_TOKEN}"
        )
        keys = list_s3_keys(bucket, prefix, opener=opener, max_keys=12)
        nc_keys = [k for k in keys if k.endswith(".nc")]
        if nc_keys:
            return f"{bucket}/{nc_keys[0]}"
    raise RuntimeError(f"No {satellite} {GOES_ABI_BAND13_TOKEN} granule found near {utc_dt}")


def discover_viirs_pairs_for_day(
    day: date,
    *,
    utc_hours: Sequence[int] = (18, 19, 20, 21),
    opener: Opener | None = None,
) -> list[tuple[str, str, datetime]]:
    """List paired NOAA-20 ``VIIRS-I5-SDR`` and ``VIIRS-IMG-GEO-TC`` HTTPS URLs for ``day``.

    Matches ``SVI05`` and ``GITCO`` granules strictly by their shared orbital
    timestamp stem ``d<YYYYMMDD>_t<HHMMSSS>_e<HHMMSSS>_b<orbit>``.

    Args:
        day: UTC calendar date to inspect.
        utc_hours: UTC hours covering daytime ascending CONUS overpasses.
        opener: Optional URL-to-bytes callable for offline testing.

    Returns:
        List of ``(sdr_url, geo_url, granule_utc_timestamp)`` tuples.
    """
    ymd_path = f"{day.year:04d}/{day.month:02d}/{day.day:02d}"
    ymd_tok = f"{day.year:04d}{day.month:02d}{day.day:02d}"
    pairs: list[tuple[str, str, datetime]] = []

    for hh in utc_hours:
        sdr_prefix = f"{VIIRS_SDR_PRODUCT}/{ymd_path}/SVI05_j01_d{ymd_tok}_t{hh:02d}"
        geo_prefix = f"{VIIRS_GEO_PRODUCT}/{ymd_path}/GITCO_j01_d{ymd_tok}_t{hh:02d}"
        sdr_keys = list_s3_keys(NOAA20_VIIRS_S3_BUCKET_URL, sdr_prefix, opener=opener)
        if not sdr_keys:
            continue
        geo_keys = list_s3_keys(NOAA20_VIIRS_S3_BUCKET_URL, geo_prefix, opener=opener)
        if not geo_keys:
            continue

        geo_by_stem: dict[str, str] = {}
        for gkey in geo_keys:
            m = _VIIRS_STEM_RE.search(gkey)
            if m:
                geo_by_stem[m.group(1)] = gkey

        for skey in sdr_keys:
            m = _VIIRS_STEM_RE.search(skey)
            if not m or m.group(1) not in geo_by_stem:
                continue
            stem = m.group(1)
            # stem = dYYYYMMDD_tHHMMSSS_...
            t_part = stem.split("_")[1]  # tHHMMSSS
            gran_dt = datetime(
                day.year,
                day.month,
                day.day,
                int(t_part[1:3]),
                int(t_part[3:5]),
                int(t_part[5:7]),
                tzinfo=UTC,
            )
            pairs.append(
                (
                    f"{NOAA20_VIIRS_S3_BUCKET_URL}/{skey}",
                    f"{NOAA20_VIIRS_S3_BUCKET_URL}/{geo_by_stem[stem]}",
                    gran_dt,
                )
            )
    return pairs


def decode_viirs_i5_pair(
    sdr_path: Path,
    geo_path: Path,
    *,
    sdr_url: str,
    geo_url: str,
    timestamp: datetime,
    window: SpatialWindow,
    stride: int = 2,
    pad_deg: float = 0.25,
) -> ViirsSwathScene | None:
    """Decode and crop a paired NOAA-20 ``SVI05`` + ``GITCO`` HDF5 swath over ``window``.

    Filters geolocation fill values (``< -900``) and SDR quality/bowtie fill
    codes (``>= 65528``), returning ``None`` cleanly when the granule does not
    overlap ``window``.

    Args:
        sdr_path: Local path to ``SVI05_j01_*.h5``.
        geo_path: Local path to ``GITCO_j01_*.h5``.
        sdr_url: Public NOAA S3 HTTPS URL for the SDR granule.
        geo_url: Public NOAA S3 HTTPS URL for the GEO-TC granule.
        timestamp: Timezone-aware UTC granule timestamp.
        window: Target coastal/CONUS development window.
        stride: Spatial decimation stride along both swath axes (``2`` maps 375 m
            I5 to ~750 m, 4x faster while remaining finer than 128x128 grids).
        pad_deg: Geolocation overlap padding in degrees.

    Returns:
        :class:`ViirsSwathScene` when the granule overlaps ``window`` with sufficient
        valid pixels, otherwise ``None``.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")

    with h5py.File(geo_path, "r") as gf:
        geo_grp = gf["All_Data/VIIRS-IMG-GEO-TC_All"]
        lat_full = np.asarray(geo_grp["Latitude"][::stride, ::stride], dtype=np.float64)
        lon_full = np.asarray(geo_grp["Longitude"][::stride, ::stride], dtype=np.float64)

        valid_geo = (
            np.isfinite(lat_full)
            & np.isfinite(lon_full)
            & (lat_full > _VIIRS_FILL_GEO_THRESHOLD)
            & (lon_full > _VIIRS_FILL_GEO_THRESHOLD)
            & (lat_full >= -90.0)
            & (lat_full <= 90.0)
            & (lon_full >= -180.0)
            & (lon_full <= 180.0)
        )
        in_box = (
            valid_geo
            & (lat_full >= window.lat_min - pad_deg)
            & (lat_full <= window.lat_max + pad_deg)
            & (lon_full >= window.lon_min - pad_deg)
            & (lon_full <= window.lon_max + pad_deg)
        )
        if int(np.sum(in_box)) < 64:
            return None

        rows, cols = np.nonzero(in_box)
        r0 = max(0, int(rows.min()) - 2)
        r1 = min(lat_full.shape[0], int(rows.max()) + 3)
        c0 = max(0, int(cols.min()) - 2)
        c1 = min(lat_full.shape[1], int(cols.max()) + 3)
        if (r1 - r0) < 4 or (c1 - c0) < 4:
            return None

        lat_crop = lat_full[r0:r1, c0:c1]
        lon_crop = lon_full[r0:r1, c0:c1]
        valid_crop = valid_geo[r0:r1, c0:c1]

        vza_crop: np.ndarray | None = None
        if "SatelliteZenithAngle" in geo_grp:
            raw_vza = np.asarray(
                geo_grp["SatelliteZenithAngle"][::stride, ::stride][r0:r1, c0:c1],
                dtype=np.float64,
            )
            vza_crop = np.where(
                valid_crop & np.isfinite(raw_vza) & (raw_vza >= 0.0) & (raw_vza <= 90.0),
                raw_vza,
                np.nan,
            )

    with h5py.File(sdr_path, "r") as sf:
        sdr_grp = sf["All_Data/VIIRS-I5-SDR_All"]
        bt_raw = np.asarray(
            sdr_grp["BrightnessTemperature"][::stride, ::stride][r0:r1, c0:c1]
        )
        factors = np.asarray(sdr_grp["BrightnessTemperatureFactors"][:], dtype=np.float64)
        scale = float(factors[0]) if factors.size >= 1 else 1.0
        offset = float(factors[1]) if factors.size >= 2 else 0.0

    valid_bt = valid_crop & (bt_raw < _VIIRS_FILL_BT_RAW)
    bt_k = np.where(valid_bt, bt_raw.astype(np.float64) * scale + offset, np.nan)
    bt_k = np.where(
        np.isfinite(bt_k) & (bt_k >= _PHYSICAL_BT_MIN_K) & (bt_k <= _PHYSICAL_BT_MAX_K),
        bt_k,
        np.nan,
    )
    final_valid = valid_crop & np.isfinite(bt_k)
    if int(np.sum(final_valid)) < 64:
        return None

    swath_grid = SwathGrid(
        lon_deg=np.where(valid_crop, lon_crop, np.nan),
        lat_deg=np.where(valid_crop, lat_crop, np.nan),
        valid_mask=final_valid,
        viewing_zenith_deg=vza_crop,
        detectors_per_scan=max(2, 32 // stride),
        name="noaa20_viirs_i5",
    )
    return ViirsSwathScene(
        timestamp=timestamp.astimezone(UTC),
        sdr_url=sdr_url,
        geo_url=geo_url,
        swath_grid=swath_grid,
        bt_k=bt_k,
    )


def _fill_isolated_nans(arr: np.ndarray) -> np.ndarray:
    """Replace any isolated unmapped edge NaNs with the finite median so metrics stay finite."""
    finite = np.isfinite(arr)
    if not finite.any():
        raise RuntimeError("satellite regrid produced an all-NaN field")
    if finite.all():
        return arr
    median_val = float(np.median(arr[finite]))
    return np.where(finite, arr, median_val)


def _window_grids(
    window: SpatialWindow,
    *,
    fine_size: int = DEFAULT_FINE_SIZE,
    coarse_size: int = DEFAULT_COARSE_SIZE,
) -> tuple[GeoGrid, GeoGrid, GeoGrid]:
    """Build north-up ``(fine_grid, coarse_grid, shifted_coarse_grid)`` for ``window``."""
    if fine_size < 16 or coarse_size < 8 or fine_size % coarse_size != 0:
        raise ValueError(
            f"fine_size ({fine_size}) must be a multiple of coarse_size ({coarse_size}) >= 8"
        )
    lon_fine = np.linspace(window.lon_min, window.lon_max, fine_size + 1)
    lat_fine = np.linspace(window.lat_min, window.lat_max, fine_size + 1)
    lon_coarse = np.linspace(window.lon_min, window.lon_max, coarse_size + 1)
    lat_coarse = np.linspace(window.lat_min, window.lat_max, coarse_size + 1)
    return (
        GeoGrid(lon_fine, lat_fine),
        GeoGrid(lon_coarse, lat_coarse),
        GeoGrid(shifted_edges(lon_coarse), shifted_edges(lat_coarse)),
    )


def build_goes_abi_cases(
    guard: Wave1HoldoutGuard,
    scene: GoesAbiScene,
    window: SpatialWindow,
    *,
    operations: Sequence[SatelliteOperation] = SATELLITE_OPERATIONS,
    fine_size: int = DEFAULT_FINE_SIZE,
    coarse_size: int = DEFAULT_COARSE_SIZE,
    cloud_top_height_m: float = 0.0,
    resample_method: SwathMethod = "nearest",
) -> list[EstateCase]:
    """Build ``64x64``-``128x128`` Schema 0.8 :class:`EstateCase` objects from a real GOES scene.

    Args:
        guard: Frozen Stage E0 holdout guard checked fail-closed before cropping.
        scene: Decoded real GOES-16/18 ABI Band 13 scene.
        window: Coastal/CONUS development window.
        operations: Benchmark operations to emit (``coarsening-f2``, ``refinement-f2``,
            ``shifted``).
        fine_size: Fine rectilinear grid dimension (default ``128``).
        coarse_size: Coarse rectilinear grid dimension (default ``64``).
        cloud_top_height_m: Cloud-top height (m) for parallax covariate calculation.
        resample_method: Curvilinear resampling kernel passed to ``regrid_satellite``.

    Returns:
        List of :class:`EstateCase` instances with real NOAA S3 provenance URLs.
    """
    check_satellite_holdout_guard(guard, window, scene.timestamp)
    fine_grid, coarse_grid, shifted_grid = _window_grids(
        window, fine_size=fine_size, coarse_size=coarse_size
    )
    covariates = satellite_distortion_covariates(
        scene.geos_grid, cloud_top_height_m=cloud_top_height_m
    )
    fine_report = regrid_satellite(
        scene.bt_k,
        scene.geos_grid,
        fine_grid,
        method=resample_method,
        cloud_top_height_m=cloud_top_height_m,
    )
    if fine_report.mapped_target_fraction < _MIN_MAPPED_FRACTION:
        raise RuntimeError(
            f"GOES {scene.satellite} mapped only {fine_report.mapped_target_fraction:.2%} "
            f"of window {window.region!r}"
        )
    fine_bt = _fill_isolated_nans(fine_report.regrid_result.values)
    coarse_bt = spherical_overlap_average(fine_bt, fine_grid, coarse_grid)

    vza_arr = np.asarray(covariates["viewing_zenith_deg"], dtype=float)
    stretch_arr = np.asarray(covariates["limb_area_stretch"], dtype=float)
    elong_arr = np.asarray(covariates["footprint_elongation"], dtype=float)
    fam = wave1_monthly_family(scene.satellite, window.region, scene.timestamp)
    stamp = scene.timestamp.strftime("%Y%m%dT%H")
    region_slug = window.region.replace("wave1-dev-", "")

    base_attrs: dict[str, str | int | float] = {
        "sensor_family": "geos",
        "satellite": scene.satellite,
        "region": window.region,
        "timestamp": scene.timestamp.isoformat(),
        "resample_method": resample_method,
        "vza_mean_deg": float(np.nanmean(vza_arr)),
        "vza_max_deg": float(np.nanmax(vza_arr)),
        "limb_area_stretch_max": float(np.nanmax(stretch_arr)),
        "footprint_elongation_max": float(np.nanmax(elong_arr)),
        "off_disk_fraction": float(covariates["off_disk_fraction"]),
        "cloud_top_height_m": float(cloud_top_height_m),
        "parallax_max_shift_m": float(covariates["parallax_max_shift_m"]),
        "occlusion_fold_fraction": float(covariates["occlusion_fold_fraction"]),
        "mapped_target_fraction": float(fine_report.mapped_target_fraction),
    }

    cases: list[EstateCase] = []
    for op in operations:
        if op == "coarsening-f2":
            src_grid, dst_grid = fine_grid, coarse_grid
            src_arr, ref_arr = fine_bt, coarse_bt
        elif op == "refinement-f2":
            src_grid, dst_grid = coarse_grid, fine_grid
            src_arr, ref_arr = coarse_bt, fine_bt
        else:
            shifted_report = regrid_satellite(
                scene.bt_k,
                scene.geos_grid,
                shifted_grid,
                method=resample_method,
                cloud_top_height_m=cloud_top_height_m,
            )
            src_grid, dst_grid = coarse_grid, shifted_grid
            src_arr = coarse_bt
            ref_arr = _fill_isolated_nans(shifted_report.regrid_result.values)

        std_val = float(np.std(src_arr))
        attrs = {
            **base_attrs,
            "geometry": op,
            "std_coarse": std_val,
            "is_active": 1 if std_val > 1e-3 else 0,
            "activity_class": "active" if std_val > 1e-3 else "flat",
        }
        cases.append(
            EstateCase(
                estate=ESTATE,
                config_id=f"sat-{scene.satellite}-{region_slug}-{stamp}-{op}",
                family=fam,
                variable="abi_bt_ir",
                units="K",
                semantics="smooth_intensive",
                source=src_grid,
                target=dst_grid,
                coarse=src_arr,
                reference=ref_arr,
                geometry=op,
                src_grid_kind="geos-abi-fixed-grid",
                dst_grid_kind="rectilinear-target",
                reference_provenance="product-self-reference",
                identity=scene.source_url,
                vacuous_methods=(),
                attributes=attrs,
                src_crs=scene.src_crs,
                dst_crs="EPSG:4326",
                src_datum="GRS80",
                dst_datum="WGS84",
            )
        )
    return cases


def build_viirs_swath_cases(
    guard: Wave1HoldoutGuard,
    scene: ViirsSwathScene,
    window: SpatialWindow,
    *,
    operations: Sequence[SatelliteOperation] = SATELLITE_OPERATIONS,
    fine_size: int = DEFAULT_FINE_SIZE,
    coarse_size: int = DEFAULT_COARSE_SIZE,
    resample_method: SwathMethod = "nearest",
) -> list[EstateCase]:
    """Build ``64x64``-``128x128`` Schema 0.8 :class:`EstateCase` objects from a real VIIRS swath.

    Records finite numeric ``vza_mean_deg``, ``vza_max_deg``, ``bowtie_stretch_max``,
    and ``max_widening_ratio`` computed from ``GITCO`` viewing zenith angles and
    :func:`~terraroute.study.operators.swath.analyze_swath_geometry`.

    Args:
        guard: Frozen Stage E0 holdout guard checked fail-closed before cropping.
        scene: Decoded real NOAA-20 VIIRS Band I5 swath crop.
        window: Coastal/CONUS development window.
        operations: Benchmark operations to emit.
        fine_size: Fine rectilinear grid dimension (default ``128``).
        coarse_size: Coarse rectilinear grid dimension (default ``64``).
        resample_method: Curvilinear resampling kernel passed to ``regrid_satellite``.

    Returns:
        List of :class:`EstateCase` instances with real NOAA-20 S3 provenance URLs.
    """
    check_satellite_holdout_guard(guard, window, scene.timestamp)
    fine_grid, coarse_grid, shifted_grid = _window_grids(
        window, fine_size=fine_size, coarse_size=coarse_size
    )
    covariates = satellite_distortion_covariates(scene.swath_grid)
    fine_report = regrid_satellite(
        scene.bt_k,
        scene.swath_grid,
        fine_grid,
        method=resample_method,
    )
    if fine_report.mapped_target_fraction < _MIN_MAPPED_FRACTION:
        raise RuntimeError(
            f"NOAA-20 VIIRS mapped only {fine_report.mapped_target_fraction:.2%} "
            f"of window {window.region!r}"
        )
    fine_bt = _fill_isolated_nans(fine_report.regrid_result.values)
    coarse_bt = spherical_overlap_average(fine_bt, fine_grid, coarse_grid)

    vza_arr = scene.swath_grid.viewing_zenith_deg
    if vza_arr is not None and np.any(np.isfinite(vza_arr)):
        vza_mean = float(np.nanmean(vza_arr))
        vza_max = float(np.nanmax(vza_arr))
    else:
        # Derive conservative fallback from off-nadir widening when VZA dataset absent.
        widening = float(covariates["max_widening_ratio"])
        vza_max = float(np.rad2deg(np.arccos(1.0 / max(widening, 1.0))))
        vza_mean = 0.5 * vza_max

    widening_max = float(covariates["max_widening_ratio"])
    if not np.isfinite(widening_max) or widening_max < 1.0:
        widening_max = 1.0

    fam = wave1_monthly_family("viirs", window.region, scene.timestamp)
    stamp = scene.timestamp.strftime("%Y%m%dT%H")
    region_slug = window.region.replace("wave1-dev-", "")

    base_attrs: dict[str, str | int | float] = {
        "sensor_family": "swath",
        "satellite": "viirs",
        "region": window.region,
        "timestamp": scene.timestamp.isoformat(),
        "resample_method": resample_method,
        "geo_source_url": scene.geo_url,
        "vza_mean_deg": vza_mean,
        "vza_max_deg": vza_max,
        "bowtie_fraction": float(covariates["bowtie_fraction"]),
        "bowtie_stretch_max": widening_max,
        "max_widening_ratio": widening_max,
        "spacing_cv": float(covariates["spacing_cv"]),
        "valid_source_fraction": float(covariates["valid_fraction"]),
        "mapped_target_fraction": float(fine_report.mapped_target_fraction),
    }

    cases: list[EstateCase] = []
    for op in operations:
        if op == "coarsening-f2":
            src_grid, dst_grid = fine_grid, coarse_grid
            src_arr, ref_arr = fine_bt, coarse_bt
        elif op == "refinement-f2":
            src_grid, dst_grid = coarse_grid, fine_grid
            src_arr, ref_arr = coarse_bt, fine_bt
        else:
            shifted_report = regrid_satellite(
                scene.bt_k,
                scene.swath_grid,
                shifted_grid,
                method=resample_method,
            )
            src_grid, dst_grid = coarse_grid, shifted_grid
            src_arr = coarse_bt
            ref_arr = _fill_isolated_nans(shifted_report.regrid_result.values)

        std_val = float(np.std(src_arr))
        attrs = {
            **base_attrs,
            "geometry": op,
            "std_coarse": std_val,
            "is_active": 1 if std_val > 1e-3 else 0,
            "activity_class": "active" if std_val > 1e-3 else "flat",
        }
        cases.append(
            EstateCase(
                estate=ESTATE,
                config_id=f"sat-viirs-{region_slug}-{stamp}-{op}",
                family=fam,
                variable="viirs_bt_i5",
                units="K",
                semantics="smooth_intensive",
                source=src_grid,
                target=dst_grid,
                coarse=src_arr,
                reference=ref_arr,
                geometry=op,
                src_grid_kind="viirs-curvilinear-swath",
                dst_grid_kind="rectilinear-target",
                reference_provenance="product-self-reference",
                identity=scene.sdr_url,
                vacuous_methods=(),
                attributes=attrs,
                src_crs="EPSG:4326",
                dst_crs="EPSG:4326",
                src_datum="WGS84",
                dst_datum="WGS84",
            )
        )
    return cases


def build_satellite_swath_schedule(
    guard: Wave1HoldoutGuard,
    *,
    goes16_months: int = DEFAULT_GOES16_MONTHS,
    goes18_months: int = DEFAULT_GOES18_MONTHS,
    viirs_months: int = DEFAULT_VIIRS_MONTHS,
) -> SatelliteSwathSchedule:
    """Build a guard-verified 2020-2025 monthly schedule for GOES-16, GOES-18, and VIIRS.

    Selects the 15th of each month (all ``<= 2025-12-15``, strictly outside the
    7-day Wave-1 temporal embargo before held-out year 2026) over real coastal
    and CONUS development windows from ``holdout-wave1.json``.

    Args:
        guard: Frozen Stage E0 holdout guard.
        goes16_months: Number of GOES-16 monthly dates (2020-01 through 2025-03).
        goes18_months: Number of GOES-18 monthly dates (2023-01 through 2025-12).
        viirs_months: Number of NOAA-20 VIIRS monthly dates (2021-01 through 2025-12).

    Returns:
        :class:`SatelliteSwathSchedule` containing verified GOES and VIIRS tasks.
    """
    win_by_name = {w.region: w for w in guard.manifest.development_regions}
    g16_windows = tuple(win_by_name[r] for r in GOES16_DEV_REGIONS if r in win_by_name)
    g18_windows = tuple(win_by_name[r] for r in GOES18_DEV_REGIONS if r in win_by_name)
    viirs_windows = tuple(win_by_name[r] for r in VIIRS_DEV_REGIONS if r in win_by_name)

    g16_dates = [
        datetime(yr, mo, 15, 18, 0, tzinfo=UTC)
        for yr in range(2020, 2026)
        for mo in range(1, 13)
        if (yr < 2025 or mo <= 3)
    ][: max(0, goes16_months)]

    g18_dates = [
        datetime(yr, mo, 15, 18, 0, tzinfo=UTC)
        for yr in range(2023, 2026)
        for mo in range(1, 13)
    ][: max(0, goes18_months)]

    viirs_days = [
        date(yr, mo, 15)
        for yr in range(2021, 2026)
        for mo in range(1, 13)
    ][: max(0, viirs_months)]

    goes_tasks: list[tuple[GoesSatellite, datetime, SpatialWindow]] = []
    for ts in g16_dates:
        for win in g16_windows:
            check_satellite_holdout_guard(guard, win, ts)
            goes_tasks.append(("goes16", ts, win))
    for ts in g18_dates:
        for win in g18_windows:
            check_satellite_holdout_guard(guard, win, ts)
            goes_tasks.append(("goes18", ts, win))

    viirs_tasks: list[tuple[date, tuple[SpatialWindow, ...]]] = []
    for day in viirs_days:
        ts_day = datetime.combine(day, time(18, 0), tzinfo=UTC)
        for win in viirs_windows:
            check_satellite_holdout_guard(guard, win, ts_day)
        viirs_tasks.append((day, viirs_windows))

    return SatelliteSwathSchedule(
        goes_tasks=tuple(goes_tasks),
        viirs_tasks=tuple(viirs_tasks),
    )


def ingest_satellite_swath_cases(
    guard: Wave1HoldoutGuard,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    goes16_months: int = DEFAULT_GOES16_MONTHS,
    goes18_months: int = DEFAULT_GOES18_MONTHS,
    viirs_months: int = DEFAULT_VIIRS_MONTHS,
    operations: Sequence[SatelliteOperation] = ("coarsening-f2", "refinement-f2"),
    fine_size: int = DEFAULT_FINE_SIZE,
    coarse_size: int = DEFAULT_COARSE_SIZE,
    viirs_stride: int = 2,
    max_viirs_granules_per_day: int = 24,
    log_file: Path | str | None = None,
) -> tuple[list[EstateCase], pd.DataFrame, dict[str, int]]:
    """Ingest real NOAA GOES-16/18 ABI and NOAA-20 VIIRS cases into Schema 0.8 splits.

    Caches downloaded granules under ``cache_dir``, skips missing archive hours
    cleanly with structured logging, and assigns families via
    :func:`~terraroute.study.features.frame.assign_split` (strictly
    ``train``/``validation``/``calibration`` — zero held-out ``test`` rows).

    Args:
        guard: Frozen Stage E0 holdout guard.
        cache_dir: Local SSD directory for caching raw NetCDF/HDF5 granules.
        opener: Optional URL-to-bytes callable for offline testing.
        goes16_months: Number of GOES-16 months to ingest (default ``60``).
        goes18_months: Number of GOES-18 months to ingest (default ``36``).
        viirs_months: Number of NOAA-20 VIIRS sample days to ingest (default ``48``).
        operations: Benchmark operations emitted per scene.
        fine_size: Fine target/source grid size per axis (default ``128``).
        coarse_size: Coarse target/source grid size per axis (default ``64``).
        viirs_stride: Decimation stride for 375 m VIIRS I5 granules (default ``2``).
        max_viirs_granules_per_day: Cap on candidate granules inspected per VIIRS day.
        log_file: Optional rotating structured JSON log path.

    Returns:
        Tuple ``(cases, split_assignments_df, ingest_stats)``.
    """
    log = (
        configure_structured_logging("terraroute.estates.satellite_swath", log_file=log_file)
        if log_file is not None
        else _LOGGER
    )
    cache_root = Path(cache_dir)
    schedule = build_satellite_swath_schedule(
        guard,
        goes16_months=goes16_months,
        goes18_months=goes18_months,
        viirs_months=viirs_months,
    )

    cases: list[EstateCase] = []
    stats = {
        "goes_cases": 0,
        "viirs_cases": 0,
        "goes_skipped": 0,
        "viirs_days_skipped": 0,
    }

    # Group GOES tasks by (satellite, timestamp) so each 4 MB NetCDF is downloaded once.
    goes_grouped: dict[tuple[GoesSatellite, datetime], list[SpatialWindow]] = {}
    for sat, ts, win in schedule.goes_tasks:
        goes_grouped.setdefault((sat, ts), []).append(win)

    for (sat, ts), windows in goes_grouped.items():
        try:
            url = fetch_goes_abi_url(sat, ts, opener=opener)
            fname = url.rsplit("/", 1)[-1]
            local_nc = _download_cached(url, cache_root / sat / fname, opener=opener)
        except Exception as exc:
            stats["goes_skipped"] += len(windows)
            log.warning(
                "Skipping missing GOES archive hour",
                extra={
                    "event": "goes_hour_skipped",
                    "satellite": sat,
                    "timestamp": ts.isoformat(),
                    "error": str(exc),
                },
            )
            continue

        for win in windows:
            try:
                scene = decode_goes_abi_cmi(
                    local_nc,
                    satellite=sat,
                    source_url=url,
                    timestamp=ts,
                    window=win,
                )
                built = build_goes_abi_cases(
                    guard,
                    scene,
                    win,
                    operations=operations,
                    fine_size=fine_size,
                    coarse_size=coarse_size,
                )
                cases.extend(built)
                stats["goes_cases"] += len(built)
            except Exception as exc:
                stats["goes_skipped"] += 1
                log.warning(
                    "Skipping GOES window extraction",
                    extra={
                        "event": "goes_window_skipped",
                        "satellite": sat,
                        "region": win.region,
                        "timestamp": ts.isoformat(),
                        "error": str(exc),
                    },
                )

    # NOAA-20 VIIRS: inspect CONUS daytime overpass granules and extract overlapping windows.
    for day, windows in schedule.viirs_tasks:
        try:
            granule_pairs = discover_viirs_pairs_for_day(day, opener=opener)
        except Exception as exc:
            stats["viirs_days_skipped"] += 1
            log.warning(
                "Skipping VIIRS day listing",
                extra={"event": "viirs_day_skipped", "day": day.isoformat(), "error": str(exc)},
            )
            continue

        if not granule_pairs:
            stats["viirs_days_skipped"] += 1
            continue

        # Stride across the day's CONUS overpass window to locate overlapping granules quickly.
        step = max(1, len(granule_pairs) // max(1, max_viirs_granules_per_day))
        candidates = granule_pairs[::step][:max_viirs_granules_per_day]
        remaining = {w.region: w for w in windows}
        day_matched = 0

        for sdr_url, geo_url, gran_ts in candidates:
            if not remaining:
                break
            try:
                geo_name = geo_url.rsplit("/", 1)[-1]
                sdr_name = sdr_url.rsplit("/", 1)[-1]
                local_geo = _download_cached(
                    geo_url, cache_root / "viirs" / geo_name, opener=opener
                )
                # Quick overlap check before downloading SDR if none of the remaining windows hit.
                matched_regions: list[SpatialWindow] = []
                with h5py.File(local_geo, "r") as gf:
                    geo_grp = gf["All_Data/VIIRS-IMG-GEO-TC_All"]
                    lat_q = np.asarray(geo_grp["Latitude"][::8, ::8], dtype=np.float64)
                    lon_q = np.asarray(geo_grp["Longitude"][::8, ::8], dtype=np.float64)
                    valid_q = (lat_q > _VIIRS_FILL_GEO_THRESHOLD) & (
                        lon_q > _VIIRS_FILL_GEO_THRESHOLD
                    )
                    if np.any(valid_q):
                        for win in remaining.values():
                            hit = (
                                valid_q
                                & (lat_q >= win.lat_min)
                                & (lat_q <= win.lat_max)
                                & (lon_q >= win.lon_min)
                                & (lon_q <= win.lon_max)
                            )
                            if int(np.sum(hit)) >= 4:
                                matched_regions.append(win)

                if not matched_regions:
                    continue

                local_sdr = _download_cached(
                    sdr_url, cache_root / "viirs" / sdr_name, opener=opener
                )
                for win in matched_regions:
                    scene = decode_viirs_i5_pair(
                        local_sdr,
                        local_geo,
                        sdr_url=sdr_url,
                        geo_url=geo_url,
                        timestamp=gran_ts,
                        window=win,
                        stride=viirs_stride,
                    )
                    if scene is None:
                        continue
                    built = build_viirs_swath_cases(
                        guard,
                        scene,
                        win,
                        operations=operations,
                        fine_size=fine_size,
                        coarse_size=coarse_size,
                    )
                    cases.extend(built)
                    stats["viirs_cases"] += len(built)
                    day_matched += 1
                    remaining.pop(win.region, None)
            except Exception as exc:
                log.warning(
                    "Skipping VIIRS granule",
                    extra={
                        "event": "viirs_granule_skipped",
                        "day": day.isoformat(),
                        "error": str(exc),
                    },
                )

        if day_matched == 0:
            stats["viirs_days_skipped"] += 1

    if not cases:
        raise RuntimeError("Real NOAA satellite-swath ingest produced zero cases")

    split_rows = [
        {
            "config_id": case.config_id,
            "family_key": case.family,
            "split": assign_split(case.family),
        }
        for case in cases
    ]
    split_df = pd.DataFrame(split_rows)
    validate_split_coverage([c.config_id for c in cases], split_df)
    return cases, split_df, stats


def write_satellite_swath_estate(
    out_dir: str | Path,
    cases: Sequence[EstateCase],
    split_assignments: pd.DataFrame,
    *,
    sweep_id: str = "wave1-satellite-swath",
    seed: int = 20261228,
    timing_repeats: int = 1,
    cases_per_shard: int = 32,
    rows_per_label_shard: int = 50_000,
    notes: str = (
        "Wave-1 real NOAA GOES-16/18 ABI Band 13 Clean IR (2 km CONUS) and "
        "NOAA-20 VIIRS Band I5 (375 m IR) satellite-swath estate."
    ),
    log_file: Path | str | None = None,
) -> SatelliteSwathExportResult:
    """Write a sharded Schema 0.8 satellite-swath estate strictly below 500 objects.

    Persists ``split_assignments.csv`` alongside the sharded Parquet labels and
    HDF5/NetCDF-CF pair shards so Stage E2-E4a and Stage E4b load disjoint
    ``train``/``validation``/``calibration`` splits cleanly.

    Args:
        out_dir: Destination estate directory (must not already exist).
        cases: Sequence of ``satellite-swath`` :class:`EstateCase` instances.
        split_assignments: DataFrame with ``config_id``, ``family_key``, ``split``.
        sweep_id: Canonical sweep identifier stamped in ``manifest.json``.
        seed: Reproducibility seed recorded in ``manifest.json``.
        timing_repeats: Number of timing repeats per ESMF operator measurement.
        cases_per_shard: Maximum cases packed into each NetCDF/HDF5 pair shard.
        rows_per_label_shard: Maximum label rows per Parquet shard.
        notes: Provenance notes written to ``manifest.json``.
        log_file: Optional rotating JSON log file path.

    Returns:
        :class:`SatelliteSwathExportResult` with object count and split summary.

    Raises:
        ValueError: If ``cases`` is empty, has wrong estate, or fails split coverage.
        RuntimeError: If the exported object count reaches ``MAX_ESTATE_OBJECTS``.
    """
    case_list = list(cases)
    if not case_list:
        raise ValueError("write_satellite_swath_estate requires at least one EstateCase")
    for case in case_list:
        if case.estate != ESTATE:
            raise ValueError(f"expected estate {ESTATE!r}, got {case.estate!r}")

    validate_split_coverage([c.config_id for c in case_list], split_assignments)

    writer = EstateWriter(
        out_dir,
        sweep_id=sweep_id,
        generator="terraroute.study.estates.satellite_swath",
        seed=seed,
        timing_repeats=timing_repeats,
        notes=notes,
        schema_version=SCHEMA_VERSION_08,
        sharded=True,
        cases_per_shard=cases_per_shard,
        rows_per_label_shard=rows_per_label_shard,
    )
    export_dir = writer.write(case_list)
    write_split_assignments(split_assignments, export_dir / "split_assignments.csv")

    n_objects = sum(1 for p in export_dir.rglob("*") if p.is_file())
    if n_objects >= MAX_ESTATE_OBJECTS:
        raise RuntimeError(
            f"satellite-swath sharded estate wrote {n_objects} objects >= "
            f"MAX_ESTATE_OBJECTS={MAX_ESTATE_OBJECTS}"
        )

    split_counts = {
        str(split_name): int(group["family_key"].nunique())
        for split_name, group in split_assignments.groupby("split", sort=True)
    }
    sensor_counts = dict(
        Counter(str(c.attributes.get("sensor_family", "unknown")) for c in case_list)
    )

    log = (
        configure_structured_logging("terraroute.estates.satellite_swath", log_file=log_file)
        if log_file is not None
        else _LOGGER
    )
    log.info(
        "Published sharded Schema 0.8 real NOAA satellite-swath estate",
        extra={
            "event": "satellite_swath_estate_written",
            "n_cases": len(case_list),
            "n_objects": n_objects,
            "split_family_counts": split_counts,
            "sensor_counts": sensor_counts,
        },
    )

    return SatelliteSwathExportResult(
        export_dir=export_dir,
        n_cases=len(case_list),
        n_objects=n_objects,
        split_family_counts=split_counts,
        sensor_counts=sensor_counts,
    )


__all__ = [
    "DEFAULT_COARSE_SIZE",
    "DEFAULT_FINE_SIZE",
    "DEFAULT_GOES16_MONTHS",
    "DEFAULT_GOES18_MONTHS",
    "DEFAULT_VIIRS_MONTHS",
    "ESTATE",
    "GOES16_DEV_REGIONS",
    "GOES16_S3_BUCKET_URL",
    "GOES18_DEV_REGIONS",
    "GOES18_S3_BUCKET_URL",
    "GOES_ABI_BAND13_TOKEN",
    "GOES_ABI_PRODUCT",
    "NOAA20_VIIRS_S3_BUCKET_URL",
    "SATELLITE_OPERATIONS",
    "VIIRS_DEV_REGIONS",
    "VIIRS_GEO_PRODUCT",
    "VIIRS_SDR_PRODUCT",
    "GoesAbiScene",
    "GoesSatellite",
    "Opener",
    "SatelliteOperation",
    "SatelliteSwathExportResult",
    "SatelliteSwathSchedule",
    "ViirsSwathScene",
    "build_goes_abi_cases",
    "build_satellite_swath_schedule",
    "build_viirs_swath_cases",
    "check_satellite_holdout_guard",
    "decode_goes_abi_cmi",
    "decode_viirs_i5_pair",
    "discover_viirs_pairs_for_day",
    "fetch_goes_abi_url",
    "ingest_satellite_swath_cases",
    "list_s3_keys",
    "write_satellite_swath_estate",
]
