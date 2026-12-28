"""IMERG daily precipitation through NASA Harmony spatial subsetting, behind the guard.

Promotes ``harmony_subset`` from ``notes/worked-examples/tier_b_current.py``
(training data plan, Section 7.3): one request returns the 1-degree window
cut from the daily granule, about 35 KB against 33 MB for the whole global
file. What the prototype lacked and this module adds
(``notes/estates-spec-2026-11-08.md``, Section 5.5): the guard before any
request, a cache keyed by day and window so a cached subset needs neither
token nor request, the token gate of the whole-file fetcher, injected
openers for offline tests, and a payload check that decodes the subset
with :func:`decode_imerg` before it is cached.

The decoder has run on whole granules and on the tiny fixture. Its first
run on a real Harmony subset is a live step the CLI reports; Harmony's
wait was 72 to 78 seconds per request when measured, so requests should be
sent in parallel batches and never inside a test.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from terraroute.data.products.common import SpatialWindow, crop_window
from terraroute.data.products.imerg import (
    EARTHDATA_TOKEN_ENV,
    EarthdataAuthRequired,
    IMERGDecodeError,
    decode_imerg,
)
from terraroute.study.estates.cases import EstateCase, Geometry, product_cases
from terraroute.study.estates.mrms_scaleup import family
from terraroute.study.holdout import HoldoutGuard

Opener = Callable[[str], bytes]

PRODUCT = "imerg"
COLLECTION_ID = "C2723754864-GES_DISC"
"""GPM_3IMERGDF.07 in CMR, confirmed live for the pilot (data/products/imerg.py)."""
CMR_SEARCH_URL = (
    "https://cmr.earthdata.nasa.gov/search/granules.json"
    "?collection_concept_id={collection}&temporal={day}T00:00:00Z,{day}T23:59:59Z"
)
HARMONY_URL = (
    "https://harmony.earthdata.nasa.gov/{collection}/ogc-api-coverages/1.0.0/"
    "collections/precipitation/coverage/rangeset"
    "?granuleId={granule}&subset=lat({lat_min:g}:{lat_max:g})"
    "&subset=lon({lon_min:g}:{lon_max:g})&format=application/x-netcdf4"
)
IMERG_GEOMETRIES: tuple[Geometry, ...] = (
    Geometry("shifted"),
    Geometry("reconstruction", factor=2),
    Geometry("unnested", factor=5, coarse_cells=3),
)
"""Defaults for a 10 by 10 window: the September pair and a non-nested ratio that fits."""


class HarmonyError(RuntimeError):
    """CMR or Harmony answered with something other than the granule asked for."""


def cmr_search_url(day: date) -> str:
    return CMR_SEARCH_URL.format(collection=COLLECTION_ID, day=day.isoformat())


def harmony_subset_url(granule_id: str, window: SpatialWindow) -> str:
    return HARMONY_URL.format(
        collection=COLLECTION_ID,
        granule=granule_id,
        lat_min=window.lat_min,
        lat_max=window.lat_max,
        lon_min=window.lon_min,
        lon_max=window.lon_max,
    )


def _anonymous_opener(url: str, *, timeout_s: float = 60.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout_s) as response:  # noqa: S310
        return response.read()


def _bearer_opener(token: str, *, timeout_s: float) -> Opener:
    def opener(url: str) -> bytes:
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
            return response.read()

    return opener


def cmr_granule_id(day: date, *, opener: Opener | None = None) -> str:
    """The one GPM_3IMERGDF.07 granule CMR lists for ``day``."""
    payload = (opener or _anonymous_opener)(cmr_search_url(day))
    try:
        entries = json.loads(payload)["feed"]["entry"]
        ids = [str(entry["id"]) for entry in entries]
    except (ValueError, KeyError, TypeError) as error:
        raise HarmonyError("the response is not the CMR granule feed") from error
    if not ids:
        raise HarmonyError(f"CMR lists no granule of {COLLECTION_ID} on {day.isoformat()}")
    if len(ids) != 1:
        raise HarmonyError(f"CMR lists {len(ids)} granules on {day.isoformat()}; expected one")
    return ids[0]


def _cache_path(day: date, window: SpatialWindow, cache_dir: str | Path) -> Path:
    key = "|".join(
        (
            "harmony",
            COLLECTION_ID,
            day.isoformat(),
            window.region,
            f"{window.lat_min!r}:{window.lat_max!r}",
            f"{window.lon_min!r}:{window.lon_max!r}",
        )
    )
    return Path(cache_dir) / hashlib.sha256(key.encode("utf-8")).hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def fetch_imerg_subset(
    guard: HoldoutGuard,
    window: SpatialWindow,
    day: date,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    cmr_opener: Opener | None = None,
    timeout_s: float = 600.0,
) -> tuple[bytes, str]:
    """The window's subset of the day's granule and the Harmony request it came from.

    The guard checks the window and the day first. A cached subset is
    returned with its recorded request and needs neither token nor network;
    otherwise the token gate, the CMR lookup, the Harmony request and the
    decode check run in that order, and only a payload that decodes as
    IMERG is cached.
    """
    guard.check_window(window)
    guard.check_time(
        PRODUCT,
        datetime.combine(day, time.min, tzinfo=UTC),
        datetime.combine(day, time.max, tzinfo=UTC),
    )
    path = _cache_path(day, window, cache_dir)
    record = path.with_suffix(".url")
    if path.is_file() and record.is_file():
        return path.read_bytes(), record.read_text().strip()
    token = os.environ.get(EARTHDATA_TOKEN_ENV, "").strip()
    if not token:
        raise EarthdataAuthRequired()
    granule = cmr_granule_id(day, opener=cmr_opener)
    url = harmony_subset_url(granule, window)
    payload = bytes((opener or _bearer_opener(token, timeout_s=timeout_s))(url))
    try:
        decode_imerg(payload)
    except (IMERGDecodeError, ValueError, OSError) as error:
        raise HarmonyError(
            f"Harmony's answer is not an IMERG granule subset ({len(payload)} bytes); a job "
            "status or login page is not cached"
        ) from error
    _atomic_write(path, payload)
    _atomic_write(record, url.encode("utf-8"))
    return payload, url


def cases_for_day(
    guard: HoldoutGuard,
    window: SpatialWindow,
    day: date,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    cmr_opener: Opener | None = None,
    geometries: Sequence[Geometry] = IMERG_GEOMETRIES,
) -> list[EstateCase]:
    """Fetch (or read from the cache), decode and crop one IMERG day into estate cases."""
    payload, url = fetch_imerg_subset(
        guard, window, day, cache_dir, opener=opener, cmr_opener=cmr_opener
    )
    field = decode_imerg(payload)
    cropped = crop_window(field, window)
    timestamp = datetime.combine(day, time.min, tzinfo=UTC)
    return product_cases(
        estate="imerg",
        product=PRODUCT,
        region=window.region,
        timestamp=timestamp,
        field=cropped,
        units=str(field.attrs["units"]),
        variable=str(field.name),
        identity=url,
        geometries=geometries,
        family=family(PRODUCT, window.region, timestamp),
    )


# ---------------------------------------------------------------------------
# Wave-1 IMERG 2025 archive completeness verification helper
# ---------------------------------------------------------------------------

CMR_YEAR_SEARCH_URL = (
    "https://cmr.earthdata.nasa.gov/search/granules.json"
    "?collection_concept_id={collection}&temporal={year}-01-01T00:00:00Z,"
    "{year}-12-31T23:59:59Z&page_size={page_size}&page_num={page_num}"
)
_GRANULE_DATE_RE = re.compile(r"(\d{4})(\d{2})(\d{2})")


@dataclass(frozen=True)
class ArchiveCompletenessReport:
    """Calendar-year granule coverage report for ``GPM_3IMERGDF.07`` in CMR."""

    collection_id: str
    year: int
    expected_days: int
    observed_days: int
    missing_dates: tuple[date, ...]
    duplicate_dates: tuple[date, ...]
    first_available: date | None
    last_available: date | None
    completeness_fraction: float
    is_complete: bool


def cmr_year_search_url(
    year: int,
    *,
    page_num: int = 1,
    page_size: int = 400,
    collection_id: str = COLLECTION_ID,
) -> str:
    """Return the CMR granule-search URL covering one full UTC calendar year."""
    if isinstance(year, bool) or not isinstance(year, int) or not (1998 <= year <= 2200):
        raise ValueError(f"year must be an integer in [1998, 2200], got {year!r}")
    if page_num < 1 or page_size < 1:
        raise ValueError("page_num and page_size must be positive")
    return CMR_YEAR_SEARCH_URL.format(
        collection=collection_id,
        year=year,
        page_size=page_size,
        page_num=page_num,
    )


def _extract_entry_date(entry: dict[str, object]) -> date:
    raw_start = entry.get("time_start")
    if isinstance(raw_start, str) and raw_start.strip():
        cleaned = raw_start.strip()
        if cleaned.endswith("Z"):
            cleaned = f"{cleaned[:-1]}+00:00"
        try:
            return datetime.fromisoformat(cleaned).astimezone(UTC).date()
        except ValueError:
            pass
    for key in ("producer_granule_id", "title"):
        raw = entry.get(key)
        if isinstance(raw, str):
            match = _GRANULE_DATE_RE.search(raw)
            if match:
                return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    raise HarmonyError(f"CMR granule entry lacks a parseable observation date: {entry!r}")


def check_imerg_archive_completeness(
    year: int = 2025,
    *,
    opener: Opener | None = None,
    collection_id: str = COLLECTION_ID,
    page_size: int = 400,
) -> ArchiveCompletenessReport:
    """Verify whether NASA CMR has published every daily IMERG granule for ``year``.

    Paginates through the CMR JSON feed until a page returns fewer than
    ``page_size`` entries, validates that every calendar day in ``year`` has
    exactly one granule (no gaps, no duplicates), and returns an
    :class:`ArchiveCompletenessReport`. Tests inject ``opener`` for offline
    determinism.
    """
    fetch = opener or _anonymous_opener
    seen_counts: dict[date, int] = {}
    page_num = 1
    while True:
        payload = fetch(
            cmr_year_search_url(
                year, page_num=page_num, page_size=page_size, collection_id=collection_id
            )
        )
        try:
            entries = json.loads(payload)["feed"]["entry"]
            if not isinstance(entries, list):
                raise TypeError("CMR feed.entry is not a list")
        except (ValueError, KeyError, TypeError) as exc:
            raise HarmonyError("the response is not a valid CMR granule feed") from exc

        for entry in entries:
            if not isinstance(entry, dict):
                raise HarmonyError("CMR granule entry must be a JSON object")
            day = _extract_entry_date(entry)
            if day.year == year:
                seen_counts[day] = seen_counts.get(day, 0) + 1

        if len(entries) < page_size:
            break
        page_num += 1

    start_day = date(year, 1, 1)
    end_day = date(year, 12, 31)
    expected: list[date] = []
    cur = start_day
    while cur <= end_day:
        expected.append(cur)
        cur += timedelta(days=1)

    expected_days = len(expected)
    observed = sorted(seen_counts)
    missing = tuple(d for d in expected if d not in seen_counts)
    duplicates = tuple(sorted(d for d, cnt in seen_counts.items() if cnt > 1))
    fraction = len(observed) / float(expected_days)
    return ArchiveCompletenessReport(
        collection_id=collection_id,
        year=year,
        expected_days=expected_days,
        observed_days=len(observed),
        missing_dates=missing,
        duplicate_dates=duplicates,
        first_available=observed[0] if observed else None,
        last_available=observed[-1] if observed else None,
        completeness_fraction=fraction,
        is_complete=(len(observed) == expected_days and not missing and not duplicates),
    )


def check_imerg_2025_completeness(
    *,
    opener: Opener | None = None,
    collection_id: str = COLLECTION_ID,
    page_size: int = 400,
) -> ArchiveCompletenessReport:
    """Verify full-year 2025 ``GPM_3IMERGDF.07`` archive completeness in NASA CMR."""
    return check_imerg_archive_completeness(
        2025,
        opener=opener,
        collection_id=collection_id,
        page_size=page_size,
    )
