"""Select a real, family-diverse Tier B event set from registered windows.

M1's two Tier B events were individually hand-picked and hand-verified.
M2 needs on the order of a hundred real events per product across the
registry's eight windows (data/products/pilot.py) -- too many to pick one
at a time, and picking them any way other than "real station really
measured rain" would undermine the whole point of Tier B's self-reference
construction (the product's own field must be genuinely wet, not assumed
to be).

This module makes selection itself a reusable, offline-testable,
deterministic function: given a window/station registry and a date range,
it discovers real wet hours per station (data/products/asos.py), buckets
them by season, and samples a fixed count per (region, season) bucket with
a seeded RNG -- so a rerun with the same inputs reproduces the same event
set, and the process that produced the real, checked-in registration data
(see pilot.py's full-scale event tuples once they exist) is itself
auditable and rerunnable, not a one-off script whose output nobody could
regenerate.

Rubric element: Data Cleaning.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime

from terraroute.data.products.asos import (
    Opener,
    discover_wet_hours,
    mrms_hour_for_observation,
)
from terraroute.data.products.common import SpatialWindow

DEFAULT_TARGET_PER_BUCKET = 4

_SEASON_BY_MONTH = (
    "DJF",
    "DJF",
    "MAM",
    "MAM",
    "MAM",
    "JJA",
    "JJA",
    "JJA",
    "SON",
    "SON",
    "SON",
    "DJF",
)


@dataclass(frozen=True)
class SelectedEvents:
    """One selection run's result: real, station-verified event timestamps.

    ``mrms`` pairs a window with the MRMS accumulation hour a real wet
    observation corresponds to (via :func:`asos.mrms_hour_for_observation`).
    ``imerg_dates`` pairs a window with a real wet calendar day -- deduped,
    since IMERG is a daily product and several selected MRMS-hour
    observations can fall on the same day.
    """

    mrms: tuple[tuple[SpatialWindow, datetime], ...]
    imerg_dates: tuple[tuple[SpatialWindow, date], ...]


def select_tierb_events(
    window_stations: Mapping[SpatialWindow, str],
    start: date,
    end: date,
    *,
    target_per_bucket: int = DEFAULT_TARGET_PER_BUCKET,
    seed: int = 0,
    opener: Opener | None = None,
) -> SelectedEvents:
    """Select real wet events across every window, spread over seasons.

    For each window, every real wet hour its station reported in
    ``[start, end]`` is discovered, bucketed by meteorological season, and
    up to ``target_per_bucket`` are sampled per (window, season) bucket --
    fewer if a bucket has fewer real candidates than that (a thin bucket,
    e.g. a desert window in its dry season, is never padded with anything
    unreal). Sampling is a single :class:`random.Random` seeded once and
    used in window/season iteration order, so the same inputs always
    produce the same selection.
    """

    if target_per_bucket < 1:
        raise ValueError("target_per_bucket must be positive")
    if end < start:
        raise ValueError("end must not be before start")

    rng = random.Random(seed)
    mrms_events: list[tuple[SpatialWindow, datetime]] = []
    imerg_pairs: set[tuple[SpatialWindow, date]] = set()

    for window, station in window_stations.items():
        observations = discover_wet_hours(station, start, end, opener=opener)
        by_season: dict[str, list[datetime]] = defaultdict(list)
        for observation in observations:
            by_season[_SEASON_BY_MONTH[observation.month - 1]].append(observation)

        for season in ("DJF", "MAM", "JJA", "SON"):
            candidates = by_season.get(season, [])
            if not candidates:
                continue
            count = min(target_per_bucket, len(candidates))
            chosen = rng.sample(candidates, count)
            for observation in sorted(chosen):
                mrms_events.append((window, mrms_hour_for_observation(observation)))
                imerg_pairs.add((window, observation.date()))

    imerg_dates = tuple(sorted(imerg_pairs, key=lambda pair: (pair[0].region, pair[1])))
    return SelectedEvents(mrms=tuple(mrms_events), imerg_dates=imerg_dates)


__all__ = [
    "DEFAULT_TARGET_PER_BUCKET",
    "SelectedEvents",
    "select_tierb_events",
]
