"""NOAA HRRR (.idx byte-range) and NCEP Stage IV HRAP ingestion adapters for Wave 1.

Implements three Wave-1 real-product ingestion building blocks completely
decoupled from live HTTP so unit tests run 100% offline and deterministically:

1. **NOAA HRRR `.idx` inventory parser & HTTP byte-range fetch planner/client**:
   Parses operational wgrib2 `.idx` sidecars, locates ``10 m UGRD`` and
   ``10 m VGRD`` (``uvRelativeToGrid = 1``, quantity class ``vector``) plus
   surface ``DSWRF`` (quantity class ``flux_extensive``), coalesces contiguous
   records, and fetches only ~5 MB/hr via HTTP ``Range:`` headers instead of
   the full ~150 MB/hr ``wrfsfcf`` GRIB2 file.
2. **NCEP Stage IV Polar Stereographic HRAP adapter**:
   Fetches and decodes hourly CONUS QPE (``flux_extensive``, ``mm``) on the
   4.7625 km Polar Stereographic HRAP sphere (``R = 6,371,200 m``) while
   enforcing the ``+nadgrids=@null`` datum policy fail-closed via
   :func:`~terraroute.study.operators.projected.validate_datum_policy`.
3. **Stratified multi-year (2020-2025, 200-400 synoptic events) selection and
   all-dry/flat QC stratification (``std(coarse) < eps``)**:
   Selects year-, season-, region-, and diurnal-stratified synoptic events
   strictly behind :class:`~terraroute.study.holdout_wave1.Wave1HoldoutGuard`
   and classifies every field as ``active``, ``all_dry``, or ``flat`` so
   all-dry/flat scenes are tracked separately from active weather events.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import tempfile
import time
import urllib.request
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import eccodes
import numpy as np

from terraroute.data.products.common import SpatialWindow
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, Wave1Product
from terraroute.study.operators.projected import (
    HRAP_SPHERE_RADIUS_M,
    NCEP_SPHERE_RADIUS_M,
    DatumPolicy,
    ProjectedGrid,
    check_proj4_datum_policy,
    validate_datum_policy,
)
from terraroute.study.operators.vector import (
    refuse_unrotated_vector_average,
    rotate_grid_to_earth,
)

HRRR_PRODUCT = "hrrr_wrfsfcf"
HRRR_GRIB2_URL_TEMPLATE = (
    "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"
    "hrrr.{YYYYMMDD}/conus/hrrr.t{HH:02d}z.wrfsfcf{FF:02d}.grib2"
)
HRRR_IDX_URL_TEMPLATE = HRRR_GRIB2_URL_TEMPLATE + ".idx"
HRRR_FULL_FILE_ESTIMATE_BYTES = 150_000_000
HRRR_PROJ4 = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    f"+a={NCEP_SPHERE_RADIUS_M} +b={NCEP_SPHERE_RADIUS_M} +nadgrids=@null +units=m +no_defs"
)
HRRR_DATUM = "NCEP_sphere_6371229"

STAGE4_PRODUCT = "ncep_stage4_01h"
STAGE4_VARIABLE = "APCP_01H"
STAGE4_UNITS = "mm"
STAGE4_SEMANTICS = "flux_extensive"
STAGE4_URL_TEMPLATE = (
    "https://water.noaa.gov/resources/downloads/precip/stageIV/"
    "{YYYY}/{MM:02d}/{DD:02d}/st4_conus.{YYYYMMDD}{HH:02d}.01h.grb2"
)
STAGE4_PROJ4 = (
    "+proj=stere +lat_0=90.0 +lat_ts=60.0 +lon_0=-105.0 "
    f"+a={HRAP_SPHERE_RADIUS_M} +b={HRAP_SPHERE_RADIUS_M} +nadgrids=@null +units=m +no_defs"
)
STAGE4_DATUM = "HRAP_sphere_6371200"

DEFAULT_FLAT_STD_EPS = 1e-6
DEFAULT_WET_THRESHOLD_MM = 0.1
DEFAULT_COALESCE_GAP_BYTES = 65_536
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BACKOFF_SECONDS = 0.25

WAVE1_EVENT_START_YEAR = 2020
WAVE1_EVENT_END_YEAR = 2025
WAVE1_MIN_SYNOPTIC_EVENTS = 200
WAVE1_MAX_SYNOPTIC_EVENTS = 500
WAVE1_DEFAULT_SYNOPTIC_EVENTS = 280
DIURNAL_SLOTS_UTC: tuple[int, ...] = (0, 6, 12, 18)

_SEASON_BY_MONTH: dict[int, str] = {
    12: "DJF",
    1: "DJF",
    2: "DJF",
    3: "MAM",
    4: "MAM",
    5: "MAM",
    6: "JJA",
    7: "JJA",
    8: "JJA",
    9: "SON",
    10: "SON",
    11: "SON",
}
_SYNOPTIC_REGIME_BY_SEASON: dict[str, str] = {
    "DJF": "winter_baroclinic_frontal",
    "MAM": "spring_convective_dryline",
    "JJA": "summer_mesoscale_convective",
    "SON": "autumn_frontal_tropical",
}

Opener = Callable[[str], bytes]
RangeOpener = Callable[[str, str | None], bytes]
Sleeper = Callable[[float], Any]
FieldActivityClass = Literal["active", "all_dry", "flat"]


class HRRRIdxParseError(ValueError):
    """Raised when an HRRR ``.idx`` inventory is malformed or misses required variables."""


class HRRRFetchError(RuntimeError):
    """Raised when a retryable HRRR HTTP fetch fails after all attempts."""


class HRRRDecodeError(ValueError):
    """Raised when HRRR GRIB2 byte-range slices fail validation or decoding."""


class Stage4FetchError(RuntimeError):
    """Raised when a retryable Stage IV HTTP fetch fails after all attempts."""


class Stage4DecodeError(ValueError):
    """Raised when a Stage IV GRIB2 payload fails Polar Stereographic decoding."""


@dataclass(frozen=True)
class HRRRVariableSpec:
    """Target variable specification in a NOAA HRRR ``wrfsfcf`` inventory."""

    variable: str
    level: str
    semantics: Literal["vector", "flux_extensive", "smooth_intensive"]
    units: str
    uv_relative_to_grid: bool = False


DEFAULT_HRRR_TARGETS: tuple[HRRRVariableSpec, ...] = (
    HRRRVariableSpec(
        variable="UGRD",
        level="10 m above ground",
        semantics="vector",
        units="m/s",
        uv_relative_to_grid=True,
    ),
    HRRRVariableSpec(
        variable="VGRD",
        level="10 m above ground",
        semantics="vector",
        units="m/s",
        uv_relative_to_grid=True,
    ),
    HRRRVariableSpec(
        variable="DSWRF",
        level="surface",
        semantics="flux_extensive",
        units="W/m^2",
        uv_relative_to_grid=False,
    ),
)


@dataclass(frozen=True)
class HRRRIdxRecord:
    """One parsed message entry from a NOAA HRRR wgrib2 ``.idx`` file."""

    message_number: str
    byte_start: int
    byte_end: int | None
    reference_time: str
    variable: str
    level: str
    forecast: str
    extra: str = ""
    raw_line: str = ""

    @property
    def byte_length(self) -> int | None:
        if self.byte_end is None:
            return None
        return self.byte_end - self.byte_start + 1

    @property
    def http_range_header(self) -> str:
        if self.byte_end is None:
            return f"bytes={self.byte_start}-"
        return f"bytes={self.byte_start}-{self.byte_end}"


@dataclass(frozen=True)
class ByteRangeRequest:
    """One coalesced HTTP byte-range GET against an HRRR GRIB2 object."""

    url: str
    byte_start: int
    byte_end: int | None
    records: tuple[HRRRIdxRecord, ...]

    @property
    def range_header(self) -> str:
        if self.byte_end is None:
            return f"bytes={self.byte_start}-"
        return f"bytes={self.byte_start}-{self.byte_end}"

    @property
    def estimated_bytes(self) -> int | None:
        if self.byte_end is None:
            return None
        return self.byte_end - self.byte_start + 1


@dataclass(frozen=True)
class HRRRByteRangePlan:
    """Minimal byte-range download plan for one HRRR hourly GRIB2 granule."""

    grib2_url: str
    idx_url: str
    requests: tuple[ByteRangeRequest, ...]
    selected_records: tuple[HRRRIdxRecord, ...]
    total_bytes: int
    coalesced: bool
    estimated_savings_ratio: float


@dataclass(frozen=True)
class HRRRSubsetPayload:
    """Cached raw GRIB2 subset bytes fetched via byte ranges plus its plan."""

    plan: HRRRByteRangePlan
    raw_bytes: bytes
    range_headers: tuple[str, ...]


@dataclass(frozen=True)
class HRRRBundle:
    """Decoded and frame-validated NOAA HRRR 10-m wind + surface DSWRF bundle."""

    grid: ProjectedGrid
    u_grid: np.ndarray
    v_grid: np.ndarray
    u_east: np.ndarray
    v_north: np.ndarray
    dswrf: np.ndarray
    uv_relative_to_grid: bool
    crs: str
    datum: str
    dswrf_semantics: Literal["flux_extensive"] = "flux_extensive"
    dswrf_units: str = "W/m^2"
    wind_semantics: Literal["vector"] = "vector"
    wind_units: str = "m/s"
    timestamp: datetime | None = None
    identity: str = ""


@dataclass(frozen=True)
class Stage4Field:
    """Decoded NCEP Stage IV HRAP Polar Stereographic precipitation field."""

    grid: ProjectedGrid
    values: np.ndarray
    units: str = STAGE4_UNITS
    semantics: Literal["flux_extensive"] = STAGE4_SEMANTICS
    variable: str = STAGE4_VARIABLE
    crs: str = STAGE4_PROJ4
    datum: str = STAGE4_DATUM
    timestamp: datetime | None = None
    identity: str = ""


@dataclass(frozen=True)
class FieldQCReport:
    """Activity and all-dry/flat QC stratification summary for one field."""

    activity_class: FieldActivityClass
    is_active: bool
    is_all_dry: bool
    is_flat: bool
    std_coarse: float
    wet_fraction: float
    valid_fraction: float
    eps: float
    reason: str


@dataclass(frozen=True)
class SynopticEvent:
    """One Wave-1 stratified synoptic sampling event behind ``Wave1HoldoutGuard``."""

    product: Wave1Product
    region: str
    window: SpatialWindow
    timestamp: datetime
    year: int
    season: str
    synoptic_regime: str
    diurnal_slot_utc: int


def _coerce_utc(timestamp: datetime | str) -> datetime:
    if isinstance(timestamp, str):
        cleaned = timestamp.strip()
        if cleaned.endswith("Z"):
            cleaned = f"{cleaned[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError(f"timestamp must be ISO-8601, got {timestamp!r}") from exc
        timestamp = parsed
    if not isinstance(timestamp, datetime):
        raise TypeError("timestamp must be a datetime or ISO-8601 string")
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        return timestamp.replace(tzinfo=UTC)
    return timestamp.astimezone(UTC)


def build_hrrr_urls(
    timestamp: datetime | str,
    *,
    forecast_hour: int = 0,
) -> tuple[str, str]:
    """Return ``(grib2_url, idx_url)`` for one NOAA HRRR CONUS ``wrfsfcf`` hour."""
    if isinstance(forecast_hour, bool) or not isinstance(forecast_hour, int):
        raise ValueError("forecast_hour must be an integer")
    if not (0 <= forecast_hour <= 48):
        raise ValueError(f"forecast_hour must be in [0, 48], got {forecast_hour}")
    instant = _coerce_utc(timestamp)
    params = {
        "YYYYMMDD": instant.strftime("%Y%m%d"),
        "HH": instant.hour,
        "FF": forecast_hour,
    }
    return (
        HRRR_GRIB2_URL_TEMPLATE.format(**params),
        HRRR_IDX_URL_TEMPLATE.format(**params),
    )


def build_stage4_url(timestamp: datetime | str) -> str:
    """Return the canonical NCEP Stage IV hourly CONUS GRIB2 URL for ``timestamp``."""
    instant = _coerce_utc(timestamp)
    return STAGE4_URL_TEMPLATE.format(
        YYYY=instant.strftime("%Y"),
        MM=instant.month,
        DD=instant.day,
        YYYYMMDD=instant.strftime("%Y%m%d"),
        HH=instant.hour,
    )


def parse_hrrr_idx(payload: str | bytes) -> tuple[HRRRIdxRecord, ...]:
    """Parse a NOAA HRRR wgrib2 ``.idx`` inventory into byte-bounded records.

    Handles both single-message entries (``71:42100512:d=...``) and
    sub-messages sharing a GRIB2 message byte offset (``71.1:...``, ``71.2:...``).
    Raises :class:`HRRRIdxParseError` on empty, malformed, or non-monotonic
    inventories.
    """
    if isinstance(payload, (bytes, bytearray, memoryview)):
        try:
            text = bytes(payload).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HRRRIdxParseError("HRRR .idx inventory is not valid UTF-8") from exc
    elif isinstance(payload, str):
        text = payload
    else:
        raise TypeError("payload must be str or bytes-like")

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise HRRRIdxParseError("HRRR .idx inventory is empty")

    parsed_rows: list[tuple[str, int, str, str, str, str, str, str]] = []
    prev_offset = -1
    for line_no, raw in enumerate(lines, start=1):
        parts = raw.split(":")
        if len(parts) < 6:
            raise HRRRIdxParseError(
                f"malformed HRRR .idx line {line_no} (expected >= 6 colon fields): {raw!r}"
            )
        msg_num = parts[0].strip()
        try:
            offset = int(parts[1].strip())
        except ValueError as exc:
            raise HRRRIdxParseError(
                f"invalid byte offset on HRRR .idx line {line_no}: {parts[1]!r}"
            ) from exc
        if offset < 0:
            raise HRRRIdxParseError(f"negative byte offset {offset} on HRRR .idx line {line_no}")
        if offset < prev_offset:
            raise HRRRIdxParseError(
                f"non-monotonic byte offset on HRRR .idx line {line_no}: "
                f"{offset} < {prev_offset}"
            )
        prev_offset = offset
        ref_field = parts[2].strip()
        if not ref_field.startswith("d=") or len(ref_field) < 12:
            raise HRRRIdxParseError(
                f"invalid reference time field on HRRR .idx line {line_no}: {ref_field!r}"
            )
        ref_time = ref_field[2:]
        variable = parts[3].strip()
        level = parts[4].strip()
        forecast = parts[5].strip()
        extra = ":".join(parts[6:]).strip()
        if not msg_num or not variable or not level:
            raise HRRRIdxParseError(f"missing variable or level on HRRR .idx line {line_no}")
        parsed_rows.append((msg_num, offset, ref_time, variable, level, forecast, extra, raw))

    offsets = [row[1] for row in parsed_rows]
    records: list[HRRRIdxRecord] = []
    for idx, (msg_num, offset, ref_time, variable, level, forecast, extra, raw) in enumerate(
        parsed_rows
    ):
        byte_end: int | None = None
        for next_offset in offsets[idx + 1 :]:
            if next_offset > offset:
                byte_end = next_offset - 1
                break
        records.append(
            HRRRIdxRecord(
                message_number=msg_num,
                byte_start=offset,
                byte_end=byte_end,
                reference_time=ref_time,
                variable=variable,
                level=level,
                forecast=forecast,
                extra=extra,
                raw_line=raw,
            )
        )
    return tuple(records)


def plan_hrrr_byte_ranges(
    records: Sequence[HRRRIdxRecord],
    grib2_url: str,
    idx_url: str,
    *,
    targets: Sequence[HRRRVariableSpec] = DEFAULT_HRRR_TARGETS,
    coalesce_gap_bytes: int = DEFAULT_COALESCE_GAP_BYTES,
    full_file_estimate_bytes: int = HRRR_FULL_FILE_ESTIMATE_BYTES,
) -> HRRRByteRangePlan:
    """Plan minimal HTTP byte-range fetches for requested HRRR variables.

    Fails closed with :class:`HRRRIdxParseError` if any requested
    ``(variable, level)`` target is absent from ``records``. Adjacent or
    closely spaced messages (within ``coalesce_gap_bytes``) are merged into
    one HTTP Range request to minimize round-trips without downloading
    unrelated fields.
    """
    if not records:
        raise HRRRIdxParseError("cannot plan HRRR byte ranges from an empty inventory")
    if not targets:
        raise ValueError("targets must be non-empty")
    if coalesce_gap_bytes < 0:
        raise ValueError("coalesce_gap_bytes must be non-negative")
    if full_file_estimate_bytes <= 0:
        raise ValueError("full_file_estimate_bytes must be positive")

    selected: list[HRRRIdxRecord] = []
    missing: list[str] = []
    for target in targets:
        matches = [
            rec
            for rec in records
            if rec.variable == target.variable and rec.level == target.level
        ]
        if not matches:
            missing.append(f"{target.variable}@{target.level}")
            continue
        selected.append(matches[0])

    if missing:
        raise HRRRIdxParseError(
            f"HRRR .idx inventory missing required target variable(s): {', '.join(missing)}"
        )

    # Deduplicate by (byte_start, byte_end) and sort in ascending file order.
    dedup: dict[tuple[int, int | None], HRRRIdxRecord] = {}
    for rec in sorted(selected, key=lambda r: (r.byte_start, r.byte_end or 0)):
        dedup.setdefault((rec.byte_start, rec.byte_end), rec)
    ordered = list(dedup.values())

    requests: list[ByteRangeRequest] = []
    cur_start = ordered[0].byte_start
    cur_end = ordered[0].byte_end
    cur_recs: list[HRRRIdxRecord] = [ordered[0]]
    coalesced = False

    for rec in ordered[1:]:
        can_merge = (
            cur_end is not None
            and rec.byte_start <= cur_end + 1 + coalesce_gap_bytes
        )
        if can_merge:
            coalesced = True
            cur_end = None if rec.byte_end is None else max(cur_end, rec.byte_end)
            cur_recs.append(rec)
        else:
            requests.append(
                ByteRangeRequest(
                    url=grib2_url,
                    byte_start=cur_start,
                    byte_end=cur_end,
                    records=tuple(cur_recs),
                )
            )
            cur_start = rec.byte_start
            cur_end = rec.byte_end
            cur_recs = [rec]

    requests.append(
        ByteRangeRequest(
            url=grib2_url,
            byte_start=cur_start,
            byte_end=cur_end,
            records=tuple(cur_recs),
        )
    )

    total_bytes = sum(req.estimated_bytes or 0 for req in requests)
    savings = max(0.0, 1.0 - (total_bytes / float(full_file_estimate_bytes)))
    return HRRRByteRangePlan(
        grib2_url=grib2_url,
        idx_url=idx_url,
        requests=tuple(requests),
        selected_records=tuple(selected),
        total_bytes=total_bytes,
        coalesced=coalesced,
        estimated_savings_ratio=savings,
    )


def _http_status(exc: Exception) -> int | None:
    for name in ("code", "status", "status_code"):
        raw = getattr(exc, name, None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
    return None


def _stdlib_open(url: str, *, timeout_s: float = 60.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310
        return response.read()


def _stdlib_range_open(url: str, range_header: str | None, *, timeout_s: float = 60.0) -> bytes:
    headers = {"Range": range_header} if range_header else {}
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as response:  # noqa: S310
        return response.read()


def _retry_fetch(
    fn: Callable[[], bytes],
    *,
    label: str,
    error_cls: type[RuntimeError],
    max_attempts: int,
    backoff_s: float,
    sleep: Sleeper,
) -> bytes:
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be an integer >= 1")
    if backoff_s < 0:
        raise ValueError("backoff_s must be non-negative")
    for attempt in range(1, max_attempts + 1):
        try:
            opened = fn()
            if not isinstance(opened, (bytes, bytearray, memoryview)):
                raise TypeError(f"{label} opener must return bytes-like, got {type(opened)}")
            payload = bytes(opened)
            if not payload:
                raise ValueError(f"{label} opener returned an empty payload")
            return payload
        except Exception as exc:
            status = _http_status(exc)
            retryable = status == 429 or (status is not None and 500 <= status <= 599)
            if not retryable:
                raise
            if attempt == max_attempts:
                raise error_cls(
                    f"{label} failed with HTTP {status} after {max_attempts} attempts"
                ) from exc
            sleep(backoff_s * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


def _publish_atomically(payload: bytes, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.stem}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, destination)
    finally:
        tmp_path.unlink(missing_ok=True)


def _validate_grib2_stream(payload: bytes, *, error_cls: type[ValueError], label: str) -> None:
    if len(payload) < 20 or payload[:4] != b"GRIB" or payload[7] != 2:
        raise error_cls(f"{label} payload is not a valid GRIB2 message stream")
    offset = 0
    count = 0
    while offset < len(payload):
        if len(payload) - offset < 16 or payload[offset : offset + 4] != b"GRIB":
            raise error_cls(f"{label} stream has trailing non-GRIB bytes at offset {offset}")
        if payload[offset + 7] != 2:
            raise error_cls(f"{label} stream contains non-GRIB2 edition at offset {offset}")
        msg_len = int.from_bytes(payload[offset + 8 : offset + 16], byteorder="big")
        if msg_len < 20 or offset + msg_len > len(payload):
            raise error_cls(
                f"{label} GRIB2 message at offset {offset} declares invalid length {msg_len}"
            )
        if payload[offset + msg_len - 4 : offset + msg_len] != b"7777":
            raise error_cls(f"{label} GRIB2 message at offset {offset} missing 7777 trailer")
        offset += msg_len
        count += 1
    if count == 0:
        raise error_cls(f"{label} payload contains zero GRIB2 messages")


def _hrrr_subset_cache_key(
    grib2_url: str, targets: Sequence[HRRRVariableSpec], coalesce_gap_bytes: int
) -> str:
    spec_tokens = "|".join(f"{t.variable}@{t.level}" for t in targets)
    raw = f"hrrr-subset|{grib2_url}|{spec_tokens}|gap={coalesce_gap_bytes}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def fetch_hrrr_subset(
    timestamp: datetime | str,
    cache_dir: str | Path,
    *,
    forecast_hour: int = 0,
    targets: Sequence[HRRRVariableSpec] = DEFAULT_HRRR_TARGETS,
    idx_opener: Opener | None = None,
    range_opener: RangeOpener | None = None,
    coalesce_gap_bytes: int = DEFAULT_COALESCE_GAP_BYTES,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_s: float = DEFAULT_BACKOFF_SECONDS,
    sleep: Sleeper = time.sleep,
) -> HRRRSubsetPayload:
    """Fetch only the target HRRR GRIB2 messages via ``.idx`` + HTTP byte ranges.

    Uses SHA-256 cache files keyed by ``(grib2_url, targets, coalesce_gap)``
    so repeated runs never hit the network. Tests inject ``idx_opener`` and
    ``range_opener`` to stay 100% offline.
    """
    grib2_url, idx_url = build_hrrr_urls(timestamp, forecast_hour=forecast_hour)
    cache_root = Path(cache_dir)
    cache_key = _hrrr_subset_cache_key(grib2_url, targets, coalesce_gap_bytes)
    data_path = cache_root / f"{cache_key}.grib2"
    idx_path = cache_root / f"{cache_key}.idx"

    if data_path.is_file() and idx_path.is_file():
        idx_bytes = idx_path.read_bytes()
        raw_bytes = data_path.read_bytes()
        _validate_grib2_stream(raw_bytes, error_cls=HRRRDecodeError, label="HRRR cached")
        records = parse_hrrr_idx(idx_bytes)
        plan = plan_hrrr_byte_ranges(
            records,
            grib2_url,
            idx_url,
            targets=targets,
            coalesce_gap_bytes=coalesce_gap_bytes,
        )
        return HRRRSubsetPayload(
            plan=plan,
            raw_bytes=raw_bytes,
            range_headers=tuple(req.range_header for req in plan.requests),
        )

    open_idx = idx_opener or _stdlib_open
    open_range = range_opener or _stdlib_range_open

    idx_bytes = _retry_fetch(
        lambda: open_idx(idx_url),
        label=f"HRRR .idx {idx_url}",
        error_cls=HRRRFetchError,
        max_attempts=max_attempts,
        backoff_s=backoff_s,
        sleep=sleep,
    )
    records = parse_hrrr_idx(idx_bytes)
    plan = plan_hrrr_byte_ranges(
        records,
        grib2_url,
        idx_url,
        targets=targets,
        coalesce_gap_bytes=coalesce_gap_bytes,
    )

    chunks: list[bytes] = []
    headers: list[str] = []
    for req in plan.requests:
        hdr = req.range_header
        headers.append(hdr)
        chunk = _retry_fetch(
            lambda r=req, h=hdr: open_range(r.url, h),
            label=f"HRRR range {hdr}",
            error_cls=HRRRFetchError,
            max_attempts=max_attempts,
            backoff_s=backoff_s,
            sleep=sleep,
        )
        _validate_grib2_stream(chunk, error_cls=HRRRDecodeError, label=f"HRRR slice {hdr}")
        chunks.append(chunk)

    combined = b"".join(chunks)
    _validate_grib2_stream(combined, error_cls=HRRRDecodeError, label="HRRR combined")
    _publish_atomically(idx_bytes, idx_path)
    _publish_atomically(combined, data_path)
    return HRRRSubsetPayload(plan=plan, raw_bytes=combined, range_headers=tuple(headers))


def _iter_grib2_messages(payload: bytes) -> list[bytes]:
    _validate_grib2_stream(payload, error_cls=HRRRDecodeError, label="GRIB2")
    messages: list[bytes] = []
    offset = 0
    while offset < len(payload):
        msg_len = int.from_bytes(payload[offset + 8 : offset + 16], byteorder="big")
        messages.append(payload[offset : offset + msg_len])
        offset += msg_len
    return messages


def _identify_hrrr_var(gid: int) -> str:
    short = str(eccodes.codes_get(gid, "shortName")).strip().lower()
    if short in ("10u", "u", "ugrd"):
        return "UGRD"
    if short in ("10v", "v", "vgrd"):
        return "VGRD"
    if short in ("dswrf", "sdswrf", "ssrd"):
        return "DSWRF"
    disc = int(eccodes.codes_get(gid, "discipline"))
    cat = int(eccodes.codes_get(gid, "parameterCategory"))
    num = int(eccodes.codes_get(gid, "parameterNumber"))
    if (disc, cat, num) == (0, 2, 2):
        return "UGRD"
    if (disc, cat, num) == (0, 2, 3):
        return "VGRD"
    if (disc, cat, num) in ((0, 4, 7), (0, 4, 192)):
        return "DSWRF"
    raise HRRRDecodeError(
        f"unrecognized HRRR GRIB2 message shortName={short!r} (disc={disc}, cat={cat}, num={num})"
    )


def _normalize_lon_180(lon_deg: float) -> float:
    return ((float(lon_deg) + 180.0) % 360.0) - 180.0


def normalize_hrrr_fields(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    dswrf: np.ndarray,
    grid: ProjectedGrid,
    *,
    uv_relative_to_grid: bool = True,
    rotate_winds_to_earth: bool = True,
    datum_policy: DatumPolicy = "nadgrids_null",
    timestamp: datetime | None = None,
    identity: str = "",
) -> HRRRBundle:
    """Validate HRRR datum/frame policies, rotate 10-m winds, and tag ``DSWRF``.

    Raises :class:`~terraroute.study.operators.projected.DatumMismatchError` if
    the LCC grid violates ``+nadgrids=@null`` and
    :class:`~terraroute.study.operators.vector.UnrotatedVectorError` if
    ``uv_relative_to_grid=True`` with ``rotate_winds_to_earth=False``.
    """
    if grid.projection_family != "lcc":
        raise HRRRDecodeError(
            f"NOAA HRRR requires an LCC ProjectedGrid, got {grid.projection_family!r}"
        )
    check_proj4_datum_policy(
        grid.proj4,
        earth_radius_m=grid.earth_radius_m,
        datum_policy=datum_policy,
    )
    validate_datum_policy(grid.proj4, datum_policy=datum_policy)

    u_arr = np.asarray(u_grid, dtype=np.float64)
    v_arr = np.asarray(v_grid, dtype=np.float64)
    rad_arr = np.asarray(dswrf, dtype=np.float64)
    for name, arr in (("u_grid", u_arr), ("v_grid", v_arr), ("dswrf", rad_arr)):
        if arr.shape != grid.shape:
            raise HRRRDecodeError(
                f"HRRR {name} shape {arr.shape} does not match grid shape {grid.shape}"
            )

    if uv_relative_to_grid:
        refuse_unrotated_vector_average(
            uv_relative_to_grid=True,
            frame="grid_relative",
            rotate=rotate_winds_to_earth,
        )
        u_east, v_north = rotate_grid_to_earth(u_arr, v_arr, grid.meridian_convergence_deg())
    else:
        u_east, v_north = u_arr.copy(), v_arr.copy()

    # Surface downward shortwave flux is physically non-negative (W/m^2).
    near_zero_neg = np.isfinite(rad_arr) & (rad_arr < 0.0) & (rad_arr >= -1e-6)
    clean_dswrf = np.where(near_zero_neg, 0.0, rad_arr)
    clean_dswrf = np.where(np.isfinite(clean_dswrf) & (clean_dswrf >= 0.0), clean_dswrf, np.nan)

    return HRRRBundle(
        grid=grid,
        u_grid=u_arr,
        v_grid=v_arr,
        u_east=u_east,
        v_north=v_north,
        dswrf=clean_dswrf,
        uv_relative_to_grid=bool(uv_relative_to_grid),
        crs=grid.proj4,
        datum=HRRR_DATUM,
        timestamp=timestamp,
        identity=identity,
    )


def decode_hrrr_grib2_messages(
    grib2_bytes: bytes,
    *,
    datum_policy: DatumPolicy = "nadgrids_null",
    rotate_winds_to_earth: bool = True,
    timestamp: datetime | None = None,
    identity: str = "",
) -> HRRRBundle:
    """Decode concatenated HRRR GRIB2 byte-range messages (UGRD, VGRD, DSWRF)."""
    messages = _iter_grib2_messages(bytes(grib2_bytes))
    arrays: dict[str, np.ndarray] = {}
    uv_flags: dict[str, bool] = {}
    grid: ProjectedGrid | None = None

    for raw in messages:
        gid = None
        try:
            gid = eccodes.codes_new_from_message(raw)
            if gid is None:
                raise HRRRDecodeError("eccodes could not parse HRRR GRIB2 message")
            grid_type = str(eccodes.codes_get(gid, "gridType"))
            if grid_type != "lambert":
                raise HRRRDecodeError(f"HRRR GRIB2 must be lambert, got {grid_type!r}")
            var_name = _identify_hrrr_var(gid)
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            dx_m = float(eccodes.codes_get(gid, "DxInMetres"))
            dy_m = float(eccodes.codes_get(gid, "DyInMetres"))
            lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lon1_raw = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            lon1 = _normalize_lon_180(lon1_raw)
            lat_1 = float(eccodes.codes_get(gid, "Latin1InDegrees"))
            lat_2 = float(eccodes.codes_get(gid, "Latin2InDegrees"))
            lat_0 = float(eccodes.codes_get(gid, "LaDInDegrees"))
            lon_0 = _normalize_lon_180(float(eccodes.codes_get(gid, "LoVInDegrees")))
            uv_rel = bool(int(eccodes.codes_get(gid, "uvRelativeToGrid")))
            missing_val = float(eccodes.codes_get(gid, "missingValue"))
            vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
        except HRRRDecodeError:
            raise
        except Exception as exc:
            raise HRRRDecodeError(f"eccodes failed decoding HRRR message: {exc}") from exc
        finally:
            if gid is not None:
                eccodes.codes_release(gid)

        if vals.size != ni * nj:
            raise HRRRDecodeError(f"HRRR {var_name} declares {ni}x{nj} but decoded {vals.size}")
        field = vals.reshape(nj, ni)
        if np.isfinite(missing_val):
            field = np.where(field == missing_val, np.nan, field)

        msg_grid = ProjectedGrid.hrrr_lcc(
            nx=ni,
            ny=nj,
            dx_m=dx_m,
            dy_m=dy_m,
            lon1_deg=lon1,
            lat1_deg=lat1,
            lat_1=lat_1,
            lat_2=lat_2,
            lat_0=lat_0,
            lon_0=lon_0,
            earth_radius_m=NCEP_SPHERE_RADIUS_M,
            datum_policy=datum_policy,
            uv_relative_to_grid=True,
        )
        if grid is None:
            grid = msg_grid
        elif msg_grid.shape != grid.shape:
            raise HRRRDecodeError(
                f"HRRR {var_name} grid shape {msg_grid.shape} disagrees with {grid.shape}"
            )
        arrays[var_name] = field
        uv_flags[var_name] = uv_rel

    missing_vars = [v for v in ("UGRD", "VGRD", "DSWRF") if v not in arrays]
    if missing_vars:
        raise HRRRDecodeError(f"HRRR GRIB2 bundle missing required variable(s): {missing_vars}")
    assert grid is not None
    if not (uv_flags["UGRD"] and uv_flags["VGRD"]):
        raise HRRRDecodeError(
            "HRRR 10-m UGRD/VGRD GRIB2 messages must set uvRelativeToGrid=1"
        )
    return normalize_hrrr_fields(
        arrays["UGRD"],
        arrays["VGRD"],
        arrays["DSWRF"],
        grid,
        uv_relative_to_grid=True,
        rotate_winds_to_earth=rotate_winds_to_earth,
        datum_policy=datum_policy,
        timestamp=timestamp,
        identity=identity,
    )


def _decompress_if_gzip(payload: bytes) -> bytes:
    if payload[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(payload)
        except (gzip.BadGzipFile, EOFError, OSError, zlib.error) as exc:
            raise Stage4DecodeError("Stage IV gzip stream is corrupted") from exc
    return payload


def fetch_stage4(
    timestamp: datetime | str,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    backoff_s: float = DEFAULT_BACKOFF_SECONDS,
    sleep: Sleeper = time.sleep,
) -> bytes:
    """Fetch one hourly NCEP Stage IV CONUS GRIB2 file with SHA-256 atomic cache."""
    url = build_stage4_url(timestamp)
    cache_root = Path(cache_dir)
    cache_path = cache_root / hashlib.sha256(url.encode("utf-8")).hexdigest()
    if cache_path.is_file():
        cached = cache_path.read_bytes()
        _validate_grib2_stream(
            _decompress_if_gzip(cached), error_cls=Stage4DecodeError, label="Stage IV cached"
        )
        return cached

    open_bytes = opener or _stdlib_open
    payload = _retry_fetch(
        lambda: open_bytes(url),
        label=f"Stage IV {url}",
        error_cls=Stage4FetchError,
        max_attempts=max_attempts,
        backoff_s=backoff_s,
        sleep=sleep,
    )
    _validate_grib2_stream(
        _decompress_if_gzip(payload), error_cls=Stage4DecodeError, label="Stage IV"
    )
    _publish_atomically(payload, cache_path)
    return payload


def normalize_stage4_field(
    values: np.ndarray,
    grid: ProjectedGrid,
    *,
    datum_policy: DatumPolicy = "nadgrids_null",
    timestamp: datetime | None = None,
    identity: str = "",
) -> Stage4Field:
    """Validate Stage IV HRAP Polar Stereographic datum policy and precipitation values.

    Enforces ``+nadgrids=@null`` fail-closed via :func:`validate_datum_policy`,
    tags the field ``flux_extensive`` in ``mm``, and converts negative or
    missing sentinels (``< 0`` or ``>= 9999``) to ``NaN``.
    """
    if grid.projection_family != "polar_stereographic":
        raise Stage4DecodeError(
            f"NCEP Stage IV requires a polar_stereographic ProjectedGrid, "
            f"got {grid.projection_family!r}"
        )
    check_proj4_datum_policy(
        grid.proj4,
        earth_radius_m=grid.earth_radius_m,
        datum_policy=datum_policy,
    )
    validate_datum_policy(grid.proj4, datum_policy=datum_policy)

    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != grid.shape:
        raise Stage4DecodeError(
            f"Stage IV values shape {arr.shape} does not match grid shape {grid.shape}"
        )
    invalid = ~np.isfinite(arr) | (arr < 0.0) | (arr >= 9999.0)
    clean = np.where(invalid, np.nan, arr)
    return Stage4Field(
        grid=grid,
        values=clean,
        units=STAGE4_UNITS,
        semantics=STAGE4_SEMANTICS,
        variable=STAGE4_VARIABLE,
        crs=grid.proj4,
        datum=STAGE4_DATUM,
        timestamp=timestamp,
        identity=identity,
    )


def decode_stage4_grib2(
    payload: bytes,
    *,
    datum_policy: DatumPolicy = "nadgrids_null",
    timestamp: datetime | None = None,
    identity: str = "",
) -> Stage4Field:
    """Decode raw or gzipped NCEP Stage IV HRAP Polar Stereographic GRIB2 bytes."""
    grib2 = _decompress_if_gzip(bytes(payload))
    _validate_grib2_stream(grib2, error_cls=Stage4DecodeError, label="Stage IV")
    gid = None
    try:
        gid = eccodes.codes_new_from_message(grib2)
        if gid is None:
            raise Stage4DecodeError("eccodes found no GRIB2 message in Stage IV payload")
        grid_type = str(eccodes.codes_get(gid, "gridType"))
        if grid_type != "polar_stereographic":
            raise Stage4DecodeError(
                f"Stage IV GRIB2 must be polar_stereographic, got {grid_type!r}"
            )
        ni = int(eccodes.codes_get(gid, "Ni"))
        nj = int(eccodes.codes_get(gid, "Nj"))
        dx_m = float(eccodes.codes_get(gid, "DxInMetres"))
        dy_m = float(eccodes.codes_get(gid, "DyInMetres"))
        lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
        lon1_raw = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
        lon1 = _normalize_lon_180(lon1_raw)
        lat_ts = float(eccodes.codes_get(gid, "LaDInDegrees"))
        lon_0 = _normalize_lon_180(float(eccodes.codes_get(gid, "orientationOfTheGridInDegrees")))
        missing_val = float(eccodes.codes_get(gid, "missingValue"))
        vals = np.asarray(eccodes.codes_get_values(gid), dtype=np.float64)
    except Stage4DecodeError:
        raise
    except Exception as exc:
        raise Stage4DecodeError(f"eccodes failed decoding Stage IV GRIB2: {exc}") from exc
    finally:
        if gid is not None:
            eccodes.codes_release(gid)

    if vals.size != ni * nj:
        raise Stage4DecodeError(f"Stage IV declares {ni}x{nj} but decoded {vals.size} values")
    arr = vals.reshape(nj, ni)
    if np.isfinite(missing_val):
        arr = np.where(arr == missing_val, np.nan, arr)

    grid = ProjectedGrid.stage4_polar_stereographic(
        nx=ni,
        ny=nj,
        dx_m=dx_m,
        dy_m=dy_m,
        lon1_deg=lon1,
        lat1_deg=lat1,
        lat_ts=lat_ts,
        lon_0=lon_0,
        earth_radius_m=HRAP_SPHERE_RADIUS_M,
        datum_policy=datum_policy,
    )
    return normalize_stage4_field(
        arr,
        grid,
        datum_policy=datum_policy,
        timestamp=timestamp,
        identity=identity,
    )


def classify_field_activity(
    coarse: np.ndarray,
    *,
    eps: float = DEFAULT_FLAT_STD_EPS,
    wet_threshold: float = DEFAULT_WET_THRESHOLD_MM,
    precipitation: bool = True,
) -> FieldQCReport:
    """Stratify a coarse field into ``active``, ``all_dry``, or ``flat`` (``std(coarse) < eps``).

    All-dry precipitation scenes (every valid cell ``<= wet_threshold``) and
    spatially flat scenes (``std(coarse) < eps``, e.g., nighttime ``DSWRF == 0``
    or uniform temperature) are flagged separately from active synoptic weather
    events so zero-variance degenerate scenes never contaminate error summaries.
    """
    if eps <= 0.0 or not np.isfinite(eps):
        raise ValueError("eps must be positive and finite")
    arr = np.asarray(coarse, dtype=np.float64)
    finite = np.isfinite(arr)
    valid_fraction = float(finite.mean()) if arr.size > 0 else 0.0
    if not finite.any():
        return FieldQCReport(
            activity_class="flat",
            is_active=False,
            is_all_dry=precipitation,
            is_flat=True,
            std_coarse=float("nan"),
            wet_fraction=0.0,
            valid_fraction=0.0,
            eps=eps,
            reason="no finite cells in coarse field",
        )
    valid = arr[finite]
    std_val = float(np.std(valid))
    if precipitation:
        wet_frac = float(np.mean(valid > wet_threshold))
    else:
        wet_frac = float(np.mean(valid > eps))

    if precipitation and wet_frac == 0.0:
        return FieldQCReport(
            activity_class="all_dry",
            is_active=False,
            is_all_dry=True,
            is_flat=std_val < eps,
            std_coarse=std_val,
            wet_fraction=0.0,
            valid_fraction=valid_fraction,
            eps=eps,
            reason=f"all valid cells <= {wet_threshold:g} mm (all-dry scene)",
        )
    if std_val < eps:
        is_zero_flux = bool(np.all(np.abs(valid) <= eps))
        return FieldQCReport(
            activity_class="all_dry" if (not precipitation and is_zero_flux) else "flat",
            is_active=False,
            is_all_dry=bool(is_zero_flux),
            is_flat=True,
            std_coarse=std_val,
            wet_fraction=wet_frac,
            valid_fraction=valid_fraction,
            eps=eps,
            reason=f"std(coarse)={std_val:.3e} < eps={eps:.3e}",
        )
    return FieldQCReport(
        activity_class="active",
        is_active=True,
        is_all_dry=False,
        is_flat=False,
        std_coarse=std_val,
        wet_fraction=wet_frac,
        valid_fraction=valid_fraction,
        eps=eps,
        reason="active weather field",
    )


def classify_vector_activity(
    u_coarse: np.ndarray,
    v_coarse: np.ndarray,
    *,
    eps: float = DEFAULT_FLAT_STD_EPS,
) -> FieldQCReport:
    """Stratify a 2-D vector wind field into ``active`` vs. ``flat``."""
    if eps <= 0.0 or not np.isfinite(eps):
        raise ValueError("eps must be positive and finite")
    u_arr = np.asarray(u_coarse, dtype=np.float64)
    v_arr = np.asarray(v_coarse, dtype=np.float64)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"u_coarse shape {u_arr.shape} != v_coarse shape {v_arr.shape}")
    valid = np.isfinite(u_arr) & np.isfinite(v_arr)
    valid_fraction = float(valid.mean()) if u_arr.size > 0 else 0.0
    if not valid.any():
        return FieldQCReport(
            activity_class="flat",
            is_active=False,
            is_all_dry=False,
            is_flat=True,
            std_coarse=float("nan"),
            wet_fraction=0.0,
            valid_fraction=0.0,
            eps=eps,
            reason="no finite vector cells",
        )
    std_vec = float(np.hypot(np.std(u_arr[valid]), np.std(v_arr[valid])))
    speed_nonzero = float(np.mean(np.hypot(u_arr[valid], v_arr[valid]) > eps))
    if std_vec < eps:
        return FieldQCReport(
            activity_class="flat",
            is_active=False,
            is_all_dry=False,
            is_flat=True,
            std_coarse=std_vec,
            wet_fraction=speed_nonzero,
            valid_fraction=valid_fraction,
            eps=eps,
            reason=f"vector std={std_vec:.3e} < eps={eps:.3e}",
        )
    return FieldQCReport(
        activity_class="active",
        is_active=True,
        is_all_dry=False,
        is_flat=False,
        std_coarse=std_vec,
        wet_fraction=speed_nonzero,
        valid_fraction=valid_fraction,
        eps=eps,
        reason="active vector wind field",
    )


def _season_for_month(month: int) -> str:
    return _SEASON_BY_MONTH[month]


def _default_synoptic_candidates(
    guard: Wave1HoldoutGuard,
    product: Wave1Product,
    start_year: int,
    end_year: int,
) -> list[datetime]:
    """Deterministic multi-year synoptic timestamps (every 3 days x 4 diurnal slots) in UTC."""
    candidates: list[datetime] = []
    cur = datetime(start_year, 1, 1, 0, tzinfo=UTC)
    end_bound = datetime(end_year, 12, 31, 23, tzinfo=UTC)
    while cur <= end_bound:
        for hour in DIURNAL_SLOTS_UTC:
            ts = cur.replace(hour=hour)
            try:
                guard.check_time(product, ts)
            except Exception:
                continue
            candidates.append(ts)
        cur += timedelta(days=3)
    return candidates


def select_wave1_synoptic_events(
    guard: Wave1HoldoutGuard,
    product: Wave1Product,
    *,
    start_year: int = WAVE1_EVENT_START_YEAR,
    end_year: int = WAVE1_EVENT_END_YEAR,
    target_events: int = WAVE1_DEFAULT_SYNOPTIC_EVENTS,
    seed: int = 20261228,
    windows: Sequence[SpatialWindow] | None = None,
    candidate_hours_by_region: Mapping[str, Sequence[datetime]] | None = None,
    enforce_wave1_bounds: bool = True,
) -> tuple[SynopticEvent, ...]:
    """Select stratified 2020-2025 synoptic events behind ``Wave1HoldoutGuard``.

    Stratifies evenly across ``(year, season, region)`` and rotates through
    the four synoptic diurnal slots (00, 06, 12, 18 UTC) while checking every
    window and every timestamp against :class:`Wave1HoldoutGuard`.
    """
    validated_product = guard.check_product(product)
    if end_year < start_year:
        raise ValueError("end_year must be >= start_year")
    if target_events < 1:
        raise ValueError("target_events must be positive")
    if enforce_wave1_bounds and not (
        WAVE1_MIN_SYNOPTIC_EVENTS <= target_events <= WAVE1_MAX_SYNOPTIC_EVENTS
    ):
        raise ValueError(
            f"Wave-1 synoptic event count must lie in "
            f"[{WAVE1_MIN_SYNOPTIC_EVENTS}, {WAVE1_MAX_SYNOPTIC_EVENTS}], got {target_events}"
        )

    if windows is None:
        selected_windows = [
            w
            for w in guard.manifest.development_regions
            if validated_product in guard.manifest.region_products.get(w.region, ())
        ]
    else:
        selected_windows = list(windows)
    if not selected_windows:
        raise ValueError(f"no development windows available for product {validated_product!r}")

    for win in selected_windows:
        guard.check_window(win, product=validated_product)

    default_candidates = (
        _default_synoptic_candidates(guard, validated_product, start_year, end_year)
        if candidate_hours_by_region is None
        else []
    )

    # Bucket admissible candidates by (year, season, region).
    buckets: dict[tuple[int, str, str], list[datetime]] = {}
    win_by_region = {w.region: w for w in selected_windows}
    for win in selected_windows:
        raw_hours = (
            candidate_hours_by_region.get(win.region, ())
            if candidate_hours_by_region is not None
            else default_candidates
        )
        for ts_raw in raw_hours:
            ts = _coerce_utc(ts_raw)
            if not (start_year <= ts.year <= end_year):
                continue
            guard.check_time(validated_product, ts)
            key = (ts.year, _season_for_month(ts.month), win.region)
            buckets.setdefault(key, []).append(ts)

    rng = np.random.default_rng(seed)
    bucket_keys = sorted(buckets)
    if not bucket_keys:
        raise ValueError(
            f"no guard-admissible candidate hours found for {validated_product!r} "
            f"in {start_year}-{end_year}"
        )

    shuffled_buckets: dict[tuple[int, str, str], list[datetime]] = {}
    for key in bucket_keys:
        items = sorted(set(buckets[key]))
        perm = rng.permutation(len(items))
        shuffled_buckets[key] = [items[int(i)] for i in perm]

    chosen: list[SynopticEvent] = []
    cursors = {key: 0 for key in bucket_keys}
    while len(chosen) < target_events:
        progressed = False
        for key in bucket_keys:
            if len(chosen) >= target_events:
                break
            idx = cursors[key]
            pool = shuffled_buckets[key]
            if idx >= len(pool):
                continue
            ts = pool[idx]
            cursors[key] = idx + 1
            year_val, season_val, region_name = key
            guard.check_time(validated_product, ts)
            chosen.append(
                SynopticEvent(
                    product=validated_product,
                    region=region_name,
                    window=win_by_region[region_name],
                    timestamp=ts,
                    year=year_val,
                    season=season_val,
                    synoptic_regime=_SYNOPTIC_REGIME_BY_SEASON[season_val],
                    diurnal_slot_utc=ts.hour,
                )
            )
            progressed = True
        if not progressed:
            break

    chosen.sort(key=lambda e: (e.timestamp, e.region))
    return tuple(chosen)


__all__ = [
    "DEFAULT_COALESCE_GAP_BYTES",
    "DEFAULT_FLAT_STD_EPS",
    "DEFAULT_HRRR_TARGETS",
    "DEFAULT_WET_THRESHOLD_MM",
    "DIURNAL_SLOTS_UTC",
    "HRRR_DATUM",
    "HRRR_FULL_FILE_ESTIMATE_BYTES",
    "HRRR_GRIB2_URL_TEMPLATE",
    "HRRR_IDX_URL_TEMPLATE",
    "HRRR_PRODUCT",
    "HRRR_PROJ4",
    "STAGE4_DATUM",
    "STAGE4_PRODUCT",
    "STAGE4_PROJ4",
    "STAGE4_SEMANTICS",
    "STAGE4_UNITS",
    "STAGE4_URL_TEMPLATE",
    "STAGE4_VARIABLE",
    "WAVE1_DEFAULT_SYNOPTIC_EVENTS",
    "WAVE1_EVENT_END_YEAR",
    "WAVE1_EVENT_START_YEAR",
    "WAVE1_MAX_SYNOPTIC_EVENTS",
    "WAVE1_MIN_SYNOPTIC_EVENTS",
    "ByteRangeRequest",
    "FieldActivityClass",
    "FieldQCReport",
    "HRRRBundle",
    "HRRRByteRangePlan",
    "HRRRDecodeError",
    "HRRRFetchError",
    "HRRRIdxParseError",
    "HRRRIdxRecord",
    "HRRRSubsetPayload",
    "HRRRVariableSpec",
    "Stage4DecodeError",
    "Stage4FetchError",
    "Stage4Field",
    "SynopticEvent",
    "build_hrrr_urls",
    "build_stage4_url",
    "classify_field_activity",
    "classify_vector_activity",
    "decode_hrrr_grib2_messages",
    "decode_stage4_grib2",
    "fetch_hrrr_subset",
    "fetch_stage4",
    "normalize_hrrr_fields",
    "normalize_stage4_field",
    "parse_hrrr_idx",
    "plan_hrrr_byte_ranges",
    "select_wave1_synoptic_events",
]
