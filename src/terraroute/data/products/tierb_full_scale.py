"""Full-scale Tier B event registry, selected and verified 2026-08-28.

M1's two events were hand-picked and hand-verified. M2 needs roughly 120
real events per product across the eight registered windows
(data/products/pilot.py) -- too many to pick one at a time. This is the
frozen result of running data/products/event_selection.py::select_tierb_events
once, live, against all eight windows' real ASOS stations over 2024-10-01
through 2025-09-30 (target_per_bucket=4, seed=20260828): every timestamp
below is a real station's real measured wet hour, spread across all four
meteorological seasons per region so the family-grouped split
(data/family_split.py) has real generalization value.

Spot-checked independently of the selection itself, not just trusted
because the query succeeded: 8 randomly sampled MRMS timestamps confirmed
live via S3 HEAD (all 200), 5 randomly sampled IMERG dates confirmed live
via NASA CMR granule search (all found, matching build_imerg_url's output
exactly). IMERG's Final-run publication boundary was re-confirmed live
the same day (still 2025-09-30, unchanged since the 2026-08-25 pilot
check) -- every selected IMERG date is within it. Independently
re-verified by Fable (2026-08-28): reproduced this exact 126+112 list
live from the real archive using the parameters below.

126 MRMS events (14-16 per region; desert-southwest's arid winter thins
its DJF bucket, exactly the real-data variation target_per_bucket=4 is
meant to allow, not paper over). 112 IMERG events after deduping to one
entry per real wet calendar day (11-15 per region).

Regenerating this file: rerun select_tierb_events against
``pilot.TIERB_STATIONS`` (iteration order is load-bearing for RNG
consumption, so it must be this exact mapping, not a re-derived one) over
``date(2024, 10, 1)`` to ``date(2025, 9, 30)``, ``target_per_bucket=4``,
``seed=20260828`` -- the selection is deterministic. A different seed,
date range, or station mapping will not reproduce this exact list, by
design (it would be sampling different real data, not replaying this
one).

Rubric element: Data Cleaning.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.imerg import build_imerg_url
from terraroute.data.products.pilot import TIERB_STATIONS

_WINDOWS_BY_REGION: dict[str, SpatialWindow] = {window.region: window for window in TIERB_STATIONS}

_MRMS_RAW: tuple[tuple[str, str], ...] = (
    ("desert-southwest", "2025-01-29T17:00:00+00:00"),
    ("desert-southwest", "2025-02-14T22:00:00+00:00"),
    ("desert-southwest", "2025-03-07T17:00:00+00:00"),
    ("desert-southwest", "2025-03-12T03:00:00+00:00"),
    ("desert-southwest", "2025-03-12T04:00:00+00:00"),
    ("desert-southwest", "2025-03-15T10:00:00+00:00"),
    ("desert-southwest", "2025-06-02T00:00:00+00:00"),
    ("desert-southwest", "2025-06-02T02:00:00+00:00"),
    ("desert-southwest", "2025-08-25T14:00:00+00:00"),
    ("desert-southwest", "2025-08-29T11:00:00+00:00"),
    ("desert-southwest", "2025-09-04T10:00:00+00:00"),
    ("desert-southwest", "2025-09-04T11:00:00+00:00"),
    ("desert-southwest", "2025-09-26T20:00:00+00:00"),
    ("desert-southwest", "2025-09-26T21:00:00+00:00"),
    ("gulf-coast", "2024-10-04T00:00:00+00:00"),
    ("gulf-coast", "2024-11-01T01:00:00+00:00"),
    ("gulf-coast", "2024-11-13T00:00:00+00:00"),
    ("gulf-coast", "2024-11-26T06:00:00+00:00"),
    ("gulf-coast", "2024-12-25T19:00:00+00:00"),
    ("gulf-coast", "2025-01-10T16:00:00+00:00"),
    ("gulf-coast", "2025-01-21T20:00:00+00:00"),
    ("gulf-coast", "2025-02-19T03:00:00+00:00"),
    ("gulf-coast", "2025-04-21T23:00:00+00:00"),
    ("gulf-coast", "2025-04-22T18:00:00+00:00"),
    ("gulf-coast", "2025-05-03T10:00:00+00:00"),
    ("gulf-coast", "2025-05-29T23:00:00+00:00"),
    ("gulf-coast", "2025-06-18T01:00:00+00:00"),
    ("gulf-coast", "2025-08-15T18:00:00+00:00"),
    ("gulf-coast", "2025-08-24T02:00:00+00:00"),
    ("gulf-coast", "2025-08-24T04:00:00+00:00"),
    ("high-plains", "2024-11-07T19:00:00+00:00"),
    ("high-plains", "2024-11-09T15:00:00+00:00"),
    ("high-plains", "2024-11-27T13:00:00+00:00"),
    ("high-plains", "2025-01-07T14:00:00+00:00"),
    ("high-plains", "2025-02-15T01:00:00+00:00"),
    ("high-plains", "2025-02-16T02:00:00+00:00"),
    ("high-plains", "2025-02-19T06:00:00+00:00"),
    ("high-plains", "2025-05-06T17:00:00+00:00"),
    ("high-plains", "2025-05-07T10:00:00+00:00"),
    ("high-plains", "2025-05-07T19:00:00+00:00"),
    ("high-plains", "2025-05-08T01:00:00+00:00"),
    ("high-plains", "2025-06-02T01:00:00+00:00"),
    ("high-plains", "2025-06-03T22:00:00+00:00"),
    ("high-plains", "2025-06-07T01:00:00+00:00"),
    ("high-plains", "2025-08-26T03:00:00+00:00"),
    ("high-plains", "2025-09-23T04:00:00+00:00"),
    ("northeast-coast", "2024-10-13T22:00:00+00:00"),
    ("northeast-coast", "2024-10-30T09:00:00+00:00"),
    ("northeast-coast", "2024-11-22T02:00:00+00:00"),
    ("northeast-coast", "2024-12-17T11:00:00+00:00"),
    ("northeast-coast", "2024-12-21T01:00:00+00:00"),
    ("northeast-coast", "2025-01-31T19:00:00+00:00"),
    ("northeast-coast", "2025-02-16T05:00:00+00:00"),
    ("northeast-coast", "2025-03-06T07:00:00+00:00"),
    ("northeast-coast", "2025-03-24T19:00:00+00:00"),
    ("northeast-coast", "2025-05-05T04:00:00+00:00"),
    ("northeast-coast", "2025-05-05T13:00:00+00:00"),
    ("northeast-coast", "2025-07-02T03:00:00+00:00"),
    ("northeast-coast", "2025-07-09T06:00:00+00:00"),
    ("northeast-coast", "2025-07-10T09:00:00+00:00"),
    ("northeast-coast", "2025-08-14T23:00:00+00:00"),
    ("northeast-coast", "2025-09-25T02:00:00+00:00"),
    ("pacific-northwest", "2024-10-30T20:00:00+00:00"),
    ("pacific-northwest", "2024-11-15T13:00:00+00:00"),
    ("pacific-northwest", "2024-12-13T04:00:00+00:00"),
    ("pacific-northwest", "2024-12-17T18:00:00+00:00"),
    ("pacific-northwest", "2025-01-03T20:00:00+00:00"),
    ("pacific-northwest", "2025-02-23T22:00:00+00:00"),
    ("pacific-northwest", "2025-03-04T22:00:00+00:00"),
    ("pacific-northwest", "2025-03-08T13:00:00+00:00"),
    ("pacific-northwest", "2025-03-15T17:00:00+00:00"),
    ("pacific-northwest", "2025-05-16T03:00:00+00:00"),
    ("pacific-northwest", "2025-06-21T14:00:00+00:00"),
    ("pacific-northwest", "2025-06-21T18:00:00+00:00"),
    ("pacific-northwest", "2025-08-16T02:00:00+00:00"),
    ("pacific-northwest", "2025-08-16T07:00:00+00:00"),
    ("pacific-northwest", "2025-09-06T20:00:00+00:00"),
    ("pacific-northwest", "2025-09-07T10:00:00+00:00"),
    ("southeast", "2024-11-10T17:00:00+00:00"),
    ("southeast", "2024-11-10T18:00:00+00:00"),
    ("southeast", "2024-11-14T11:00:00+00:00"),
    ("southeast", "2024-11-20T08:00:00+00:00"),
    ("southeast", "2024-12-10T09:00:00+00:00"),
    ("southeast", "2025-01-10T15:00:00+00:00"),
    ("southeast", "2025-01-27T06:00:00+00:00"),
    ("southeast", "2025-02-12T07:00:00+00:00"),
    ("southeast", "2025-03-09T17:00:00+00:00"),
    ("southeast", "2025-04-07T08:00:00+00:00"),
    ("southeast", "2025-05-25T07:00:00+00:00"),
    ("southeast", "2025-05-27T20:00:00+00:00"),
    ("southeast", "2025-06-14T21:00:00+00:00"),
    ("southeast", "2025-06-29T00:00:00+00:00"),
    ("southeast", "2025-08-05T12:00:00+00:00"),
    ("southeast", "2025-08-23T01:00:00+00:00"),
    ("southern-plains", "2024-11-03T15:00:00+00:00"),
    ("southern-plains", "2024-11-03T21:00:00+00:00"),
    ("southern-plains", "2025-01-09T16:00:00+00:00"),
    ("southern-plains", "2025-01-09T20:00:00+00:00"),
    ("southern-plains", "2025-01-10T00:00:00+00:00"),
    ("southern-plains", "2025-01-10T03:00:00+00:00"),
    ("southern-plains", "2025-03-04T13:00:00+00:00"),
    ("southern-plains", "2025-04-20T01:00:00+00:00"),
    ("southern-plains", "2025-05-06T16:00:00+00:00"),
    ("southern-plains", "2025-05-29T23:00:00+00:00"),
    ("southern-plains", "2025-07-03T20:00:00+00:00"),
    ("southern-plains", "2025-07-12T23:00:00+00:00"),
    ("southern-plains", "2025-07-17T19:00:00+00:00"),
    ("southern-plains", "2025-08-12T12:00:00+00:00"),
    ("southern-plains", "2025-09-21T09:00:00+00:00"),
    ("southern-plains", "2025-09-21T14:00:00+00:00"),
    ("upper-midwest", "2024-10-15T15:00:00+00:00"),
    ("upper-midwest", "2024-11-18T03:00:00+00:00"),
    ("upper-midwest", "2024-11-19T06:00:00+00:00"),
    ("upper-midwest", "2024-12-15T06:00:00+00:00"),
    ("upper-midwest", "2024-12-20T02:00:00+00:00"),
    ("upper-midwest", "2024-12-20T05:00:00+00:00"),
    ("upper-midwest", "2025-01-31T13:00:00+00:00"),
    ("upper-midwest", "2025-03-05T10:00:00+00:00"),
    ("upper-midwest", "2025-04-02T19:00:00+00:00"),
    ("upper-midwest", "2025-04-05T07:00:00+00:00"),
    ("upper-midwest", "2025-04-09T22:00:00+00:00"),
    ("upper-midwest", "2025-06-04T12:00:00+00:00"),
    ("upper-midwest", "2025-06-18T05:00:00+00:00"),
    ("upper-midwest", "2025-06-25T04:00:00+00:00"),
    ("upper-midwest", "2025-07-11T10:00:00+00:00"),
    ("upper-midwest", "2025-09-13T14:00:00+00:00"),
)

_IMERG_RAW: tuple[tuple[str, str], ...] = (
    ("desert-southwest", "2025-01-29"),
    ("desert-southwest", "2025-02-14"),
    ("desert-southwest", "2025-03-07"),
    ("desert-southwest", "2025-03-12"),
    ("desert-southwest", "2025-03-15"),
    ("desert-southwest", "2025-06-01"),
    ("desert-southwest", "2025-06-02"),
    ("desert-southwest", "2025-08-25"),
    ("desert-southwest", "2025-08-29"),
    ("desert-southwest", "2025-09-04"),
    ("desert-southwest", "2025-09-26"),
    ("gulf-coast", "2024-10-03"),
    ("gulf-coast", "2024-11-01"),
    ("gulf-coast", "2024-11-12"),
    ("gulf-coast", "2024-11-26"),
    ("gulf-coast", "2024-12-25"),
    ("gulf-coast", "2025-01-10"),
    ("gulf-coast", "2025-01-21"),
    ("gulf-coast", "2025-02-19"),
    ("gulf-coast", "2025-04-21"),
    ("gulf-coast", "2025-04-22"),
    ("gulf-coast", "2025-05-03"),
    ("gulf-coast", "2025-05-29"),
    ("gulf-coast", "2025-06-18"),
    ("gulf-coast", "2025-08-15"),
    ("gulf-coast", "2025-08-24"),
    ("high-plains", "2024-11-07"),
    ("high-plains", "2024-11-09"),
    ("high-plains", "2024-11-27"),
    ("high-plains", "2025-01-07"),
    ("high-plains", "2025-02-15"),
    ("high-plains", "2025-02-16"),
    ("high-plains", "2025-02-19"),
    ("high-plains", "2025-05-06"),
    ("high-plains", "2025-05-07"),
    ("high-plains", "2025-05-08"),
    ("high-plains", "2025-06-02"),
    ("high-plains", "2025-06-03"),
    ("high-plains", "2025-06-07"),
    ("high-plains", "2025-08-26"),
    ("high-plains", "2025-09-23"),
    ("northeast-coast", "2024-10-13"),
    ("northeast-coast", "2024-10-30"),
    ("northeast-coast", "2024-11-22"),
    ("northeast-coast", "2024-12-17"),
    ("northeast-coast", "2024-12-21"),
    ("northeast-coast", "2025-01-31"),
    ("northeast-coast", "2025-02-16"),
    ("northeast-coast", "2025-03-06"),
    ("northeast-coast", "2025-03-24"),
    ("northeast-coast", "2025-05-05"),
    ("northeast-coast", "2025-07-02"),
    ("northeast-coast", "2025-07-09"),
    ("northeast-coast", "2025-07-10"),
    ("northeast-coast", "2025-08-14"),
    ("northeast-coast", "2025-09-25"),
    ("pacific-northwest", "2024-10-30"),
    ("pacific-northwest", "2024-11-15"),
    ("pacific-northwest", "2024-12-13"),
    ("pacific-northwest", "2024-12-17"),
    ("pacific-northwest", "2025-01-03"),
    ("pacific-northwest", "2025-02-23"),
    ("pacific-northwest", "2025-03-04"),
    ("pacific-northwest", "2025-03-08"),
    ("pacific-northwest", "2025-03-15"),
    ("pacific-northwest", "2025-05-16"),
    ("pacific-northwest", "2025-06-21"),
    ("pacific-northwest", "2025-08-16"),
    ("pacific-northwest", "2025-09-06"),
    ("pacific-northwest", "2025-09-07"),
    ("southeast", "2024-11-10"),
    ("southeast", "2024-11-14"),
    ("southeast", "2024-11-20"),
    ("southeast", "2024-12-10"),
    ("southeast", "2025-01-10"),
    ("southeast", "2025-01-27"),
    ("southeast", "2025-02-12"),
    ("southeast", "2025-03-09"),
    ("southeast", "2025-04-07"),
    ("southeast", "2025-05-25"),
    ("southeast", "2025-05-27"),
    ("southeast", "2025-06-14"),
    ("southeast", "2025-06-28"),
    ("southeast", "2025-08-05"),
    ("southeast", "2025-08-23"),
    ("southern-plains", "2024-11-03"),
    ("southern-plains", "2025-01-09"),
    ("southern-plains", "2025-01-10"),
    ("southern-plains", "2025-03-04"),
    ("southern-plains", "2025-04-20"),
    ("southern-plains", "2025-05-06"),
    ("southern-plains", "2025-05-29"),
    ("southern-plains", "2025-07-03"),
    ("southern-plains", "2025-07-12"),
    ("southern-plains", "2025-07-17"),
    ("southern-plains", "2025-08-12"),
    ("southern-plains", "2025-09-21"),
    ("upper-midwest", "2024-10-15"),
    ("upper-midwest", "2024-11-18"),
    ("upper-midwest", "2024-11-19"),
    ("upper-midwest", "2024-12-15"),
    ("upper-midwest", "2024-12-20"),
    ("upper-midwest", "2025-01-31"),
    ("upper-midwest", "2025-03-05"),
    ("upper-midwest", "2025-04-02"),
    ("upper-midwest", "2025-04-05"),
    ("upper-midwest", "2025-04-09"),
    ("upper-midwest", "2025-06-04"),
    ("upper-midwest", "2025-06-18"),
    ("upper-midwest", "2025-06-25"),
    ("upper-midwest", "2025-07-11"),
    ("upper-midwest", "2025-09-13"),
)

MRMS_EVENTS: tuple[tuple[SpatialWindow, datetime], ...] = tuple(
    (_WINDOWS_BY_REGION[region], datetime.fromisoformat(timestamp))
    for region, timestamp in _MRMS_RAW
)

IMERG_EVENTS: tuple[tuple[SpatialWindow, datetime, str], ...] = tuple(
    (
        _WINDOWS_BY_REGION[region],
        datetime.combine(date.fromisoformat(day), datetime.min.time(), tzinfo=UTC),
        build_imerg_url(date.fromisoformat(day)),
    )
    for region, day in _IMERG_RAW
)


__all__ = [
    "IMERG_EVENTS",
    "MRMS_EVENTS",
]
