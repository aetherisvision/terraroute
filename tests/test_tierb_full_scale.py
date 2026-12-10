"""Structural tests for the frozen M2 full-scale Tier B event registry.

These check the checked-in data's own internal consistency (no
duplicates, real windows, dates within confirmed availability) -- not a
re-run of the live selection, which lives in
tests/test_event_selection.py against injected fixtures instead of the
real archive.
"""

from __future__ import annotations

from datetime import UTC, date

from terraroute.data.products.imerg import build_imerg_url
from terraroute.data.products.pilot import REGISTERED_WINDOWS
from terraroute.data.products.tierb_full_scale import IMERG_EVENTS, MRMS_EVENTS

# The pilot's own IMERG Final-run latency finding (docs/ROADMAP.md M1),
# re-confirmed live during event selection (2026-08-28): no granule
# published past this date at selection time.
_IMERG_PUBLISHED_THROUGH = date(2025, 9, 30)

_REGISTERED_REGIONS = {window.region for window in REGISTERED_WINDOWS}


def test_mrms_events_are_all_real_registered_windows():
    for window, _ in MRMS_EVENTS:
        assert window in REGISTERED_WINDOWS


def test_imerg_events_are_all_real_registered_windows():
    for window, _, _ in IMERG_EVENTS:
        assert window in REGISTERED_WINDOWS


def test_mrms_events_have_no_duplicate_region_timestamp_pairs():
    pairs = [(window.region, timestamp) for window, timestamp in MRMS_EVENTS]
    assert len(pairs) == len(set(pairs))


def test_imerg_events_have_no_duplicate_region_date_pairs():
    pairs = [(window.region, timestamp.date()) for window, timestamp, _ in IMERG_EVENTS]
    assert len(pairs) == len(set(pairs))


def test_mrms_events_are_timezone_aware_utc():
    for _, timestamp in MRMS_EVENTS:
        assert timestamp.tzinfo is UTC


def test_mrms_events_are_on_the_hour():
    # Every timestamp must already be an MRMS accumulation-hour label
    # (asos.mrms_hour_for_observation's output), not a raw :52 observation.
    for _, timestamp in MRMS_EVENTS:
        assert timestamp.minute == 0
        assert timestamp.second == 0


def test_imerg_events_are_within_confirmed_final_run_availability():
    for _, timestamp, _ in IMERG_EVENTS:
        assert timestamp.date() <= _IMERG_PUBLISHED_THROUGH


def test_imerg_events_carry_a_url_matching_build_imerg_url():
    for _, timestamp, url in IMERG_EVENTS:
        assert url == build_imerg_url(timestamp.date())


def test_every_registered_window_has_at_least_one_event_of_each_product():
    mrms_regions = {window.region for window, _ in MRMS_EVENTS}
    imerg_regions = {window.region for window, _, _ in IMERG_EVENTS}
    assert mrms_regions == _REGISTERED_REGIONS
    assert imerg_regions == _REGISTERED_REGIONS


def test_event_counts_are_in_the_nominal_m2_ballpark():
    # Nominal 240 across two products, rebalanced ~120 each now that GOES
    # is out of Tier B (docs/ROADMAP.md M2 change log, 2026-08-28) -- an
    # explicitly-unvalidated placeholder, not a hard target, so this is a
    # sanity range rather than an exact count.
    assert 100 <= len(MRMS_EVENTS) <= 140
    assert 90 <= len(IMERG_EVENTS) <= 130
