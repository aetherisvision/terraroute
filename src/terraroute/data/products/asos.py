"""Discover and independently verify real wet hours via public IEM ASOS data.

The M1 pilot's two events were confirmed wet by hand against the Iowa
Environmental Mesonet's public ASOS archive (docs/ROADMAP.md M1: "public IEM
ASOS hourly precipitation for KOKC/KMSY"). Scaling Tier B to its real event
count means picking many more real, independently-verified wet hours than
can responsibly be hand-checked one at a time -- this module makes that
verification a reusable, offline-testable query instead of an ad hoc one.

The endpoint is public, unauthenticated, and cheap at the volumes this
module needs (a handful of station-months of hourly data, not per-day
queries), and requires no credential. Kept behind an injected
``url -> bytes`` opener like every other network boundary in this package
so tests never reach it.

Discovered timestamps are ASOS *observation* times, not accumulation-hour
labels, and the two do not line up with MRMS's own hourly convention --
see :func:`discover_wet_hours` for the mapping a caller must apply before
treating a discovered timestamp as an MRMS event hour.

Rubric element: Data Cleaning.
"""

from __future__ import annotations

import csv
import io
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

_HALF_HOUR = timedelta(minutes=30)
_ONE_HOUR = timedelta(hours=1)

ASOS_URL_TEMPLATE = (
    "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
    "?station={station}&data=p01i"
    "&year1={y1}&month1={m1}&day1={d1}"
    "&year2={y2}&month2={m2}&day2={d2}"
    "&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3"
)

DEFAULT_MIN_PRECIP_IN = 0.01

NETWORK_ID = "noaa_iem_asos"
LICENSE_CLASS = "public_domain_federal"
ZENODO_REDISTRIBUTABLE = True
PROVENANCE_NOTE = (
    "Public-domain NOAA/NWS ASOS surface observations accessed via anonymous "
    "Iowa Environmental Mesonet archive; Zenodo-redistributable."
)

Opener = Callable[[str], bytes]


class ASOSFetchError(RuntimeError):
    """The ASOS request could not be completed or returned an unusable body."""


class ASOSDecodeError(ValueError):
    """Downloaded bytes are not the expected ``station,valid,p01i`` CSV."""


def build_asos_url(station: str, start: date, end: date) -> str:
    """Return the exact anonymous-HTTPS IEM ASOS hourly-precip query URL.

    ``end`` is inclusive, matching the archive's own day-granularity range
    semantics (the query returns every observation on ``end`` itself, not up
    to its midnight).
    """

    if not station:
        raise ValueError("station must be non-empty")
    if end < start:
        raise ValueError("end must not be before start")
    return ASOS_URL_TEMPLATE.format(
        station=station,
        y1=start.year,
        m1=start.month,
        d1=start.day,
        y2=end.year,
        m2=end.month,
        d2=end.day,
    )


def fetch_asos_hourly_precip(
    station: str,
    start: date,
    end: date,
    *,
    opener: Opener | None = None,
    timeout_s: float = 30.0,
) -> bytes:
    """Fetch raw ``station,valid,p01i`` CSV bytes for one station/date range.

    No cache: this module is for one-time event discovery/verification, not
    a repeated production fetch path, so the added complexity of a
    persistent cache (as in :mod:`mrms`/:mod:`imerg`) is not proportionate.
    """

    url = build_asos_url(station, start, end)
    open_bytes = opener or _stdlib_open
    try:
        payload = open_bytes(url)
    except Exception as exc:
        raise ASOSFetchError(f"ASOS request {url!r} failed: {exc}") from exc
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"ASOS opener must return bytes-like; got {type(payload).__name__}")
    payload = bytes(payload)
    if not payload:
        raise ASOSFetchError(f"ASOS request {url!r} returned an empty payload")
    return payload


def parse_asos_precip(csv_bytes: bytes) -> list[tuple[datetime, float | None]]:
    """Parse ``station,valid,p01i`` CSV into ``(timestamp_utc, inches)`` pairs.

    ``inches`` is ``None`` for a declared-missing (``M``) reading -- absence
    of an observation, not zero precipitation, and must not be silently
    treated as dry. ``T`` (trace, a nonzero but sub-0.01" amount the archive
    cannot resolve further) decodes to ``0.0``: real, measured, just below
    this format's precision floor, and correctly excluded by any threshold
    check at or above 0.01" without needing special-case handling.
    """

    text = csv_bytes.decode("utf-8", errors="strict")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or rows[0] != ["station", "valid", "p01i"]:
        got_header = rows[0] if rows else []
        raise ASOSDecodeError(
            f"ASOS response is not the expected station,valid,p01i CSV; got header {got_header!r}"
        )

    observations: list[tuple[datetime, float | None]] = []
    for row in rows[1:]:
        if len(row) != 3:
            raise ASOSDecodeError(f"ASOS CSV row has {len(row)} fields, expected 3: {row!r}")
        _station, valid, p01i = row
        try:
            timestamp = datetime.strptime(valid, "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        except ValueError as exc:
            raise ASOSDecodeError(f"ASOS CSV 'valid' column is not parseable: {valid!r}") from exc

        if p01i == "M":
            observations.append((timestamp, None))
        elif p01i == "T":
            observations.append((timestamp, 0.0))
        else:
            try:
                observations.append((timestamp, float(p01i)))
            except ValueError as exc:
                raise ASOSDecodeError(f"ASOS CSV 'p01i' column is not parseable: {p01i!r}") from exc
    return observations


def discover_wet_hours(
    station: str,
    start: date,
    end: date,
    *,
    min_precip_in: float = DEFAULT_MIN_PRECIP_IN,
    opener: Opener | None = None,
) -> list[datetime]:
    """Return every real ASOS *observation time* in ``[start, end]`` (UTC)
    reporting trailing-hour precipitation at or above ``min_precip_in`` at
    ``station``.

    This is the discovery half of the M1 pilot's manual verification made
    reusable: a returned timestamp means a real station really measured
    that much rain in the hour *ending* at that timestamp, not an
    assumption about a product's own output. Missing (``M``) readings are
    excluded, not counted as dry -- an unmeasured hour is not evidence
    either way. ``min_precip_in`` below 0.01" is rejected: trace (``T``)
    readings decode to exactly 0.0 (see :func:`parse_asos_precip`), so a
    sub-0.01" threshold would silently exclude real trace-precipitation
    hours it claims to include.

    Routine ASOS stations report on the hour, every hour, indefinitely --
    zero rows over any range spanning a full day is never a genuinely dry
    period, it means ``station`` does not exist or has no archive coverage
    for the requested range (confirmed live: an unknown station ID returns
    HTTP 200 with a header-only, zero-row body, not an error). Silently
    returning an empty list in that case would be indistinguishable from
    "found no rain" and would quietly disqualify a real candidate region.

    Returned timestamps are **observation** times, not MRMS event-hour
    labels, and the two do not coincide: ASOS reports at :52 past the
    hour (representing precipitation over the trailing 60 minutes), while
    MultiSensor_QPE_01H accumulates *ending at* its file hour. A :52
    observation therefore overlaps the *following* MRMS hour by 52
    minutes and the one it falls within by only 8 -- use
    :func:`mrms_hour_for_observation` to convert a discovered timestamp
    into the MRMS hour it actually corresponds to before registering an
    MRMS event from it.
    """

    if min_precip_in < DEFAULT_MIN_PRECIP_IN:
        raise ValueError(
            f"min_precip_in must be >= {DEFAULT_MIN_PRECIP_IN} (the archive's own "
            "trace-precipitation precision floor -- see parse_asos_precip)"
        )
    payload = fetch_asos_hourly_precip(station, start, end, opener=opener)
    observations = parse_asos_precip(payload)
    if not observations:
        raise ASOSFetchError(
            f"no observations for station {station!r} in [{start}, {end}] -- "
            "an unknown station or a range outside its archive coverage, not "
            "a real gap in a routine hourly ASOS record"
        )
    return [
        timestamp
        for timestamp, inches in observations
        if inches is not None and inches >= min_precip_in
    ]


def mrms_hour_for_observation(observation: datetime) -> datetime:
    """Return the MRMS ``MultiSensor_QPE_01H`` file hour an ASOS
    observation time most overlaps.

    MRMS's hourly QPE accumulates ending at its file timestamp: file hour
    ``H`` covers ``(H - 1h, H]``. An ASOS observation at time ``t`` reports
    accumulation over the trailing hour ``(t - 1h, t]``. Rounding ``t`` to
    the nearest hour picks whichever MRMS file hour shares the most of
    that trailing window with it (for ASOS's actual :52 reporting
    convention, this always rounds up -- the following hour shares 52 of
    the 60 minutes, the current one only 8).
    """

    floor_hour = observation.replace(minute=0, second=0, microsecond=0)
    if observation - floor_hour >= _HALF_HOUR:
        return floor_hour + _ONE_HOUR
    return floor_hour


RETRY_STATUSES = frozenset({429, 503})
RETRY_WAITS_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0)


def _stdlib_open(url: str) -> bytes:
    # The only production network seam. Tests inject an opener and never
    # call it, making accidental live HTTP easy to detect in review. The IEM
    # answers a burst of requests with 429, so a throttled or unavailable
    # reply is retried after a pause, the server's Retry-After when it sends one.
    waits = iter(RETRY_WAITS_S)
    while True:
        try:
            with urllib.request.urlopen(url, timeout=30.0) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            wait = next(waits, None) if error.code in RETRY_STATUSES else None
            if wait is None:
                raise
            time.sleep(_retry_delay_s((error.headers or {}).get("Retry-After"), wait))


def _retry_delay_s(retry_after: str | None, fallback: float) -> float:
    """Seconds to wait: a numeric ``Retry-After`` when the server sends one, else ``fallback``."""
    if retry_after is None:
        return fallback
    try:
        return max(0.0, float(retry_after))
    except ValueError:
        return fallback


__all__ = [
    "ASOSDecodeError",
    "ASOSFetchError",
    "ASOS_URL_TEMPLATE",
    "DEFAULT_MIN_PRECIP_IN",
    "LICENSE_CLASS",
    "NETWORK_ID",
    "PROVENANCE_NOTE",
    "RETRY_STATUSES",
    "RETRY_WAITS_S",
    "ZENODO_REDISTRIBUTABLE",
    "build_asos_url",
    "discover_wet_hours",
    "fetch_asos_hourly_precip",
    "mrms_hour_for_observation",
    "parse_asos_precip",
]
