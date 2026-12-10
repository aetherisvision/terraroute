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

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path

from terraroute.data.products.asos import discover_wet_hours, mrms_hour_for_observation
from terraroute.data.products.common import SpatialWindow, crop_window
from terraroute.data.products.mrms import build_mrms_url, decode_mrms, fetch_mrms
from terraroute.study.estates.cases import EstateCase, Geometry, product_cases
from terraroute.study.holdout import HoldoutGuard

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
