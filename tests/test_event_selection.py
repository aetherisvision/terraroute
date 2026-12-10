"""Offline tests for real-event selection (data/products/event_selection.py)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.event_selection import (
    SelectedEvents,
    select_tierb_events,
)

REGION_A = SpatialWindow(region="region-a", lat_min=0.0, lat_max=1.0, lon_min=0.0, lon_max=1.0)
REGION_B = SpatialWindow(region="region-b", lat_min=10.0, lat_max=11.0, lon_min=10.0, lon_max=11.0)


def _csv(rows: list[str]) -> bytes:
    return ("station,valid,p01i\n" + "\n".join(rows) + "\n").encode("utf-8")


# region-a: 13 real wet observations across all four seasons (month -> season
# per _SEASON_BY_MONTH: Dec/Jan/Feb=DJF, Mar/Apr/May=MAM, Jun/Jul/Aug=JJA,
# Sep/Oct/Nov=SON). DJF deliberately has 5 -- more than the default
# target_per_bucket=4 -- so sampling has something real to vary over; two of
# those five share a calendar day, to exercise IMERG date dedup.
REGION_A_CSV = _csv(
    [
        "AAA,2024-12-10 08:52,0.10",  # DJF
        "AAA,2025-01-05 07:52,0.30",  # DJF
        "AAA,2025-01-05 11:52,0.05",  # DJF, same day as above
        "AAA,2025-01-20 08:52,0.20",  # DJF
        "AAA,2025-02-10 08:52,0.15",  # DJF
        "AAA,2025-03-10 08:52,0.12",  # MAM
        "AAA,2025-04-15 09:52,0.18",  # MAM
        "AAA,2025-05-20 10:52,0.22",  # MAM
        "AAA,2025-06-10 08:52,0.14",  # JJA
        "AAA,2025-07-11 09:52,0.16",  # JJA
        "AAA,2025-08-12 10:52,0.19",  # JJA
        "AAA,2025-09-01 08:52,0.11",  # SON
        "AAA,2025-09-15 09:52,0.13",  # SON
    ]
)

# region-b: only a single wet hour, in one season (MAM/April) -- a thin
# bucket that must not be padded, and three empty seasons.
REGION_B_CSV = _csv(["BBB,2025-04-01 08:52,0.05"])


def _opener(url: str) -> bytes:
    if "station=AAA" in url:
        return REGION_A_CSV
    if "station=BBB" in url:
        return REGION_B_CSV
    raise AssertionError(f"unexpected station in url: {url}")


WINDOW_STATIONS = {REGION_A: "AAA", REGION_B: "BBB"}
START, END = date(2024, 10, 1), date(2025, 9, 30)


def test_select_tierb_events_returns_both_products():
    result = select_tierb_events(WINDOW_STATIONS, START, END, seed=0, opener=_opener)

    assert isinstance(result, SelectedEvents)
    assert len(result.mrms) > 0
    assert len(result.imerg_dates) > 0


def test_select_tierb_events_is_deterministic_for_a_fixed_seed():
    first = select_tierb_events(WINDOW_STATIONS, START, END, seed=42, opener=_opener)
    second = select_tierb_events(WINDOW_STATIONS, START, END, seed=42, opener=_opener)

    assert first.mrms == second.mrms
    assert first.imerg_dates == second.imerg_dates


def test_select_tierb_events_a_different_seed_can_change_the_selection():
    # region-a's DJF bucket has 5 real candidates against the default
    # target_per_bucket=4, so which 4 get sampled genuinely depends on seed.
    seeds_selections = {
        seed: select_tierb_events(WINDOW_STATIONS, START, END, seed=seed, opener=_opener).mrms
        for seed in range(5)
    }
    assert len(set(seeds_selections.values())) > 1


def test_select_tierb_events_never_pads_a_thin_bucket():
    result = select_tierb_events(
        WINDOW_STATIONS, START, END, seed=0, target_per_bucket=4, opener=_opener
    )

    region_b_events = [w for w, _ in result.mrms if w.region == "region-b"]
    # Only one real observation exists for region-b in the whole range, in
    # one season -- target_per_bucket=4 must not manufacture more.
    assert len(region_b_events) == 1


def test_select_tierb_events_takes_every_candidate_when_fewer_than_target():
    result = select_tierb_events(
        WINDOW_STATIONS, START, END, seed=0, target_per_bucket=100, opener=_opener
    )

    region_a_events = [w for w, _ in result.mrms if w.region == "region-a"]
    # 13 real region-a observations total across all seasons; asking for
    # 100 per bucket must still cap at what's real, not raise or invent any.
    assert len(region_a_events) == 13


def test_select_tierb_events_dedupes_imerg_to_one_entry_per_wet_day():
    result = select_tierb_events(
        WINDOW_STATIONS, START, END, seed=0, target_per_bucket=100, opener=_opener
    )

    region_a_dates = [d for w, d in result.imerg_dates if w.region == "region-a"]
    # 13 observations but only 12 distinct calendar days -- two share
    # 2025-01-05 (different hours). IMERG (a daily product) gets one entry
    # for that day, not two.
    assert region_a_dates.count(date(2025, 1, 5)) == 1
    assert len(region_a_dates) == 12
    assert len(region_a_dates) == len(set(region_a_dates))


def test_select_tierb_events_maps_each_mrms_hour_via_the_asos_convention():
    result = select_tierb_events(
        WINDOW_STATIONS, START, END, seed=0, target_per_bucket=100, opener=_opener
    )

    # The 08:52Z observation must appear as its rounded-up MRMS hour
    # (09:00Z), never as the raw :52 observation time.
    hours = {h for w, h in result.mrms if w.region == "region-b"}
    assert hours == {datetime(2025, 4, 1, 9, 0, tzinfo=UTC)}


def test_select_tierb_events_rejects_a_non_positive_target():
    with pytest.raises(ValueError, match="positive"):
        select_tierb_events(WINDOW_STATIONS, START, END, target_per_bucket=0, opener=_opener)


def test_select_tierb_events_rejects_an_inverted_range():
    with pytest.raises(ValueError, match="end must not be before start"):
        select_tierb_events(WINDOW_STATIONS, END, START, opener=_opener)
