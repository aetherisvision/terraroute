"""The MRMS scale-up: wet-hour discovery and cases for the training windows, behind the guard.

Promotes the hour loop of ``notes/worked-examples/explore_plan.py`` (training
data plan, Section 7.1) with the two things the exploration lacked: the
ASOS wet-hour discovery of :mod:`terraroute.data.products.asos`, so no
calendar hour is fetched blind, and :class:`HoldoutGuard` checks before any
window is cropped or any time span is read
(``notes/estates-spec-2026-11-08.md``, Section 5.4).

:data:`SCALEUP_STATIONS` names one ASOS station inside each of the 16
training windows of :mod:`terraroute.data.products.windows`. The
coordinates are the registry's assertion; ``windows.py`` requires a live
check before the estate is built, and the CLI's ``verify-stations`` fetches
one archive day per station for it. The eight held-out windows have their
own map, :data:`HELD_OUT_STATIONS`, which only the confirmatory build reads.
The development guard refuses those windows by name and by overlap regardless.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time
from pathlib import Path

from terraroute.data.products.asos import discover_wet_hours, mrms_hour_for_observation
from terraroute.data.products.common import SpatialWindow, crop_window
from terraroute.data.products.hrrr_stage4 import (
    DEFAULT_FLAT_STD_EPS,
    DEFAULT_WET_THRESHOLD_MM,
    WAVE1_DEFAULT_SYNOPTIC_EVENTS,
    WAVE1_EVENT_END_YEAR,
    WAVE1_EVENT_START_YEAR,
    FieldQCReport,
    SynopticEvent,
    classify_field_activity,
    select_wave1_synoptic_events,
)
from terraroute.data.products.mrms import build_mrms_url, decode_mrms, fetch_mrms
from terraroute.study.estates.cases import WAVE1_GEOMETRIES, EstateCase, Geometry, product_cases
from terraroute.study.holdout import HoldoutGuard
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard

Opener = Callable[[str], bytes]

PRODUCT = "mrms"
MRMS_GEOMETRIES: tuple[Geometry, ...] = (
    Geometry("shifted"),
    Geometry("reconstruction", factor=2),
    Geometry("reconstruction", factor=4),
    Geometry("unnested", factor=4, coarse_cells=3),
)
"""Defaults for a 100 by 100 window: the September pair plus a coarser nesting and a
non-nested ratio, on which nearest and conservative differ."""


@dataclass(frozen=True)
class Station:
    """An ASOS station: its identifier and the coordinates the registry asserts."""

    id: str
    lat_deg: float
    lon_deg: float


SCALEUP_STATIONS: dict[str, Station] = {
    "northern-california": Station("KSAC", 38.51, -121.49),
    "southern-california": Station("KLAX", 33.94, -118.41),
    "great-basin": Station("KSLC", 40.79, -111.98),
    "montana-plains": Station("KBIL", 45.81, -108.54),
    "dakotas": Station("KBIS", 46.77, -100.75),
    "nebraska": Station("KOMA", 41.30, -95.89),
    "kansas": Station("KICT", 37.65, -97.43),
    "west-texas": Station("KLBB", 33.66, -101.82),
    "arkansas": Station("KLIT", 34.73, -92.22),
    "missouri": Station("KSTL", 38.75, -90.37),
    "michigan": Station("KGRR", 42.88, -85.52),
    "ohio-valley": Station("KCVG", 39.05, -84.67),
    "mid-atlantic": Station("KDCA", 38.85, -77.04),
    "appalachia": Station("KCRW", 38.37, -81.59),
    "carolina-coast": Station("KILM", 34.27, -77.90),
    "central-florida": Station("KMCO", 28.43, -81.31),
}
"""One station per training window; to be confirmed live before the estate is built."""

HELD_OUT_STATIONS: dict[str, Station] = {
    "northern-rockies": Station("KMSO", 46.92, -114.09),
    "new-mexico": Station("KABQ", 35.04, -106.62),
    "south-texas": Station("KSAT", 29.53, -98.47),
    "minnesota": Station("KMSP", 44.89, -93.23),
    "tennessee": Station("KBNA", 36.12, -86.69),
    "lower-michigan-thumb": Station("KBAX", 43.78, -82.99),
    "south-florida": Station("KMIA", 25.79, -80.32),
    "interior-maine": Station("KBGR", 44.81, -68.83),
}
"""One station per held-out window, kept apart from the training map so that no
development path can look one up."""

_SEASONS = {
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


def season(month: int) -> str:
    return _SEASONS[month]


def family(product: str, region: str, timestamp: datetime) -> str:
    """The independent unit of Tier B: product, region, season and year (plan 7.1)."""
    return f"{product}-{region}-{season(timestamp.month)}-{timestamp.year}"


def wave1_monthly_family(product: str, region: str, timestamp: datetime) -> str:
    """Wave-1 monthly family key ``<product>-<region>-<YYYY>-<MM>``.

    Groups all events within the same spatial development block and calendar
    month into one independent cluster (preserving synoptic decorrelation across
    months while guaranteeing ``>= 30`` validation and calibration families
    across 2020-2025 estates).
    """
    utc_time = timestamp.astimezone(UTC) if timestamp.tzinfo is not None else timestamp
    return f"{product}-{region}-{utc_time.year}-{utc_time.month:02d}"


def _utc(day: date, *, end: bool = False) -> datetime:
    return datetime.combine(day, time.max if end else time.min, tzinfo=UTC)


def discover(
    guard: HoldoutGuard,
    window: SpatialWindow,
    station: str,
    start: date,
    end: date,
    *,
    opener: Opener | None = None,
    min_precip_in: float = 0.01,
) -> list[datetime]:
    """The MRMS hours in ``[start, end]`` at which ``station`` measured rain.

    The guard sees the window and the whole span before the archive is
    read, and every discovered hour again after the observation time is
    converted to the MRMS file hour, since an observation late on the last
    day of a year rounds into the next one.
    """
    guard.check_window(window)
    guard.check_time(PRODUCT, _utc(start), _utc(end, end=True))
    observations = discover_wet_hours(
        station, start, end, min_precip_in=min_precip_in, opener=opener
    )
    hours = sorted({mrms_hour_for_observation(observed) for observed in observations})
    for hour in hours:
        guard.check_time(PRODUCT, hour)
    return hours


def cases_for_hour(
    guard: HoldoutGuard,
    window: SpatialWindow,
    hour: datetime,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    geometries: Sequence[Geometry] = MRMS_GEOMETRIES,
) -> list[EstateCase]:
    """Fetch (or read from the cache), decode and crop one MRMS hour into estate cases."""
    guard.check_window(window)
    guard.check_time(PRODUCT, hour)
    url = build_mrms_url(hour)
    field = decode_mrms(fetch_mrms(hour, cache_dir, opener=opener))
    cropped = crop_window(field, window)
    return product_cases(
        estate="mrms",
        product=PRODUCT,
        region=window.region,
        timestamp=hour,
        field=cropped,
        units=str(field.attrs["units"]),
        variable=str(field.name),
        identity=url,
        geometries=geometries,
        family=family(PRODUCT, window.region, hour),
    )


# ---------------------------------------------------------------------------
# Wave-1 stratified multi-year (2020-2025) coarsening/refinement + E0 guard
# ---------------------------------------------------------------------------

WAVE1_MRMS_GEOMETRIES: tuple[Geometry, ...] = WAVE1_GEOMETRIES
"""Wave-1 Schema 0.8 geometries: shifted, 2x/4x/8x coarsening, 2x refinement, unnested 4:3."""

WAVE1_MRMS_STATIONS: dict[str, Station] = {
    "wave1-dev-northern-ca": Station("KCIC", 39.80, -121.86),
    "wave1-dev-central-rockies": Station("KAPA", 39.57, -104.85),
    "wave1-dev-southern-plains": Station("KOKC", 35.39, -97.60),
    "wave1-dev-midwest-cornbelt": Station("KIOW", 41.64, -91.55),
    "wave1-dev-great-lakes": Station("KBTL", 42.31, -85.25),
    "wave1-dev-mid-atlantic": Station("KRIC", 37.51, -77.32),
    "wave1-dev-southeast-piedmont": Station("KAHN", 33.95, -83.33),
}
"""One ASOS station strictly inside each Wave-1 land development block."""


@dataclass(frozen=True)
class MRMSWave1Batch:
    """Wave-1 MRMS cases partitioned into active precipitation vs. all-dry/flat QC scenes."""

    active_cases: tuple[EstateCase, ...]
    dry_or_flat_cases: tuple[EstateCase, ...]
    qc_reports: Mapping[str, FieldQCReport]

    @property
    def all_cases(self) -> tuple[EstateCase, ...]:
        return (*self.active_cases, *self.dry_or_flat_cases)


def discover_wave1(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    station: str,
    start: date,
    end: date,
    *,
    opener: Opener | None = None,
    min_precip_in: float = 0.01,
) -> list[datetime]:
    """Discover wet MRMS hours strictly behind :class:`Wave1HoldoutGuard`."""
    guard.check_window(window, product=PRODUCT)
    guard.check_time(PRODUCT, _utc(start), _utc(end, end=True))
    observations = discover_wet_hours(
        station, start, end, min_precip_in=min_precip_in, opener=opener
    )
    hours = sorted({mrms_hour_for_observation(observed) for observed in observations})
    for hour in hours:
        guard.check_time(PRODUCT, hour)
    return hours


def select_wave1_mrms_events(
    guard: Wave1HoldoutGuard,
    *,
    start_year: int = WAVE1_EVENT_START_YEAR,
    end_year: int = WAVE1_EVENT_END_YEAR,
    target_events: int = WAVE1_DEFAULT_SYNOPTIC_EVENTS,
    seed: int = 20261228,
    opener: Opener | None = None,
    stations: Mapping[str, Station] | None = None,
    candidate_hours_by_region: Mapping[str, Sequence[datetime]] | None = None,
    min_precip_in: float = 0.01,
    enforce_wave1_bounds: bool = True,
) -> tuple[SynopticEvent, ...]:
    """Select stratified 2020-2025 MRMS wet events across Wave-1 development blocks.

    When ``opener`` is provided and ``candidate_hours_by_region`` is omitted,
    discovers ASOS wet hours per development block respecting the Wave-1
    7-day temporal gap buffer before 2026-01-01 (ending on 2025-12-24).
    """
    guard.check_product(PRODUCT)
    dev_windows = [
        w
        for w in guard.manifest.development_regions
        if PRODUCT in guard.manifest.region_products.get(w.region, ())
    ]
    station_map = WAVE1_MRMS_STATIONS if stations is None else stations
    if candidate_hours_by_region is None and opener is not None:
        # Honor the 7-day symmetric temporal gap buffer before held-out year 2026.
        span_start = date(start_year, 1, 1)
        span_end = date(min(end_year, 2025), 12, 24) if end_year >= 2025 else date(end_year, 12, 31)
        discovered: dict[str, list[datetime]] = {}
        for win in dev_windows:
            if win.region not in station_map:
                continue
            discovered[win.region] = discover_wave1(
                guard,
                win,
                station_map[win.region].id,
                span_start,
                span_end,
                opener=opener,
                min_precip_in=min_precip_in,
            )
        candidate_hours_by_region = discovered

    return select_wave1_synoptic_events(
        guard,
        PRODUCT,
        start_year=start_year,
        end_year=end_year,
        target_events=target_events,
        seed=seed,
        windows=dev_windows,
        candidate_hours_by_region=candidate_hours_by_region,
        enforce_wave1_bounds=enforce_wave1_bounds,
    )


def cases_for_hour_wave1(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    hour: datetime,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    geometries: Sequence[Geometry] = WAVE1_MRMS_GEOMETRIES,
    flat_std_eps: float = DEFAULT_FLAT_STD_EPS,
    wet_threshold_mm: float = DEFAULT_WET_THRESHOLD_MM,
) -> MRMSWave1Batch:
    """Build Wave-1 Schema 0.8 MRMS cases (coarsening + refinement) behind ``Wave1HoldoutGuard``."""
    guard.check_window(window, product=PRODUCT)
    guard.check_time(PRODUCT, hour)
    url = build_mrms_url(hour)
    field = decode_mrms(fetch_mrms(hour, cache_dir, opener=opener))
    cropped = crop_window(field, window)
    raw_cases = product_cases(
        estate="mrms",
        product=PRODUCT,
        region=window.region,
        timestamp=hour,
        field=cropped,
        units=str(field.attrs["units"]),
        variable=str(field.name),
        identity=url,
        geometries=geometries,
        family=wave1_monthly_family(PRODUCT, window.region, hour),
        semantics="flux_extensive",
    )

    active: list[EstateCase] = []
    dry_or_flat: list[EstateCase] = []
    qc_reports: dict[str, FieldQCReport] = {}
    for case in raw_cases:
        qc = classify_field_activity(
            case.coarse,
            eps=flat_std_eps,
            wet_threshold=wet_threshold_mm,
            precipitation=True,
        )
        updated_attrs = {
            **case.attributes,
            "activity_class": qc.activity_class,
            "is_active": 1 if qc.is_active else 0,
            "is_all_dry": 1 if qc.is_all_dry else 0,
            "is_flat": 1 if qc.is_flat else 0,
            "std_coarse": qc.std_coarse if qc.std_coarse == qc.std_coarse else -1.0,
            "wet_fraction": qc.wet_fraction,
            "qc_flat_eps": qc.eps,
            "qc_reason": qc.reason,
        }
        stamped = replace(case, attributes=updated_attrs)
        qc_reports[stamped.config_id] = qc
        (active if qc.is_active else dry_or_flat).append(stamped)

    return MRMSWave1Batch(
        active_cases=tuple(active),
        dry_or_flat_cases=tuple(dry_or_flat),
        qc_reports=qc_reports,
    )
