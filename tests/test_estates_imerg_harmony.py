"""IMERG through NASA Harmony subsetting, behind the guard (spec Section 5.5)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.imerg import EARTHDATA_TOKEN_ENV, EarthdataAuthRequired
from terraroute.data.products.windows import proposed_windows
from terraroute.study.estates.cases import Geometry
from terraroute.study.estates.imerg_harmony import (
    COLLECTION_ID,
    IMERG_GEOMETRIES,
    ArchiveCompletenessReport,
    HarmonyError,
    cases_for_day,
    check_imerg_2025_completeness,
    check_imerg_archive_completeness,
    cmr_granule_id,
    cmr_search_url,
    cmr_year_search_url,
    fetch_imerg_subset,
    harmony_subset_url,
)
from terraroute.study.holdout import HeldOutDataError, HoldoutGuard, proposed_manifest

IMERG_FIXTURE = Path(__file__).parent / "fixtures" / "imerg_daily_v07_tiny.nc4"
FIXTURE_WINDOW = SpatialWindow(
    region="fixture-oklahoma", lat_min=34.9, lat_max=35.2, lon_min=-100.2, lon_max=-99.8
)
DAY = date(2025, 5, 6)
GRANULE = "G3350000000-GES_DISC"


def _guard() -> HoldoutGuard:
    return HoldoutGuard(proposed_manifest())


def _never(url: str) -> bytes:
    raise AssertionError(f"no request may be made before the guard: {url}")


def _cmr(*ids: str) -> bytes:
    return json.dumps({"feed": {"entry": [{"id": granule} for granule in ids]}}).encode()


def test_request_urls_name_the_collection_the_day_and_the_window():
    search = cmr_search_url(DAY)
    assert search.startswith("https://cmr.earthdata.nasa.gov/search/granules.json?")
    assert f"collection_concept_id={COLLECTION_ID}" in search
    assert "temporal=2025-05-06T00:00:00Z,2025-05-06T23:59:59Z" in search
    url = harmony_subset_url(GRANULE, FIXTURE_WINDOW)
    assert url.startswith(f"https://harmony.earthdata.nasa.gov/{COLLECTION_ID}/ogc-api-coverages/")
    assert f"granuleId={GRANULE}" in url
    assert "subset=lat(34.9:35.2)" in url and "subset=lon(-100.2:-99.8)" in url
    assert url.endswith("format=application/x-netcdf4")


def test_cmr_granule_id_requires_exactly_one_granule():
    assert cmr_granule_id(DAY, opener=lambda url: _cmr(GRANULE)) == GRANULE
    with pytest.raises(HarmonyError, match="no granule"):
        cmr_granule_id(DAY, opener=lambda url: _cmr())
    with pytest.raises(HarmonyError, match="2 granules"):
        cmr_granule_id(DAY, opener=lambda url: _cmr(GRANULE, "G2-GES_DISC"))
    with pytest.raises(HarmonyError, match="not the CMR"):
        cmr_granule_id(DAY, opener=lambda url: b"<html>login</html>")


def test_fetch_refuses_a_held_out_window_and_year_before_any_request(tmp_path):
    with pytest.raises(HeldOutDataError, match="south-florida"):
        fetch_imerg_subset(
            _guard(),
            proposed_windows()["south-florida"],
            DAY,
            tmp_path,
            opener=_never,
            cmr_opener=_never,
        )
    with pytest.raises(HeldOutDataError, match="2026"):
        fetch_imerg_subset(
            _guard(), FIXTURE_WINDOW, date(2026, 1, 1), tmp_path, opener=_never, cmr_opener=_never
        )


def test_fetch_gates_the_network_on_the_token_after_the_cache_check(tmp_path, monkeypatch):
    monkeypatch.delenv(EARTHDATA_TOKEN_ENV, raising=False)
    payload = IMERG_FIXTURE.read_bytes()
    with pytest.raises(EarthdataAuthRequired):
        fetch_imerg_subset(
            _guard(),
            FIXTURE_WINDOW,
            DAY,
            tmp_path,
            opener=_never,
            cmr_opener=lambda url: _cmr(GRANULE),
        )
    monkeypatch.setenv(EARTHDATA_TOKEN_ENV, "test-token")
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return payload

    first, url = fetch_imerg_subset(
        _guard(), FIXTURE_WINDOW, DAY, tmp_path, opener=opener, cmr_opener=lambda url: _cmr(GRANULE)
    )
    assert first == payload and url == harmony_subset_url(GRANULE, FIXTURE_WINDOW)
    assert calls == [url]
    monkeypatch.delenv(EARTHDATA_TOKEN_ENV, raising=False)
    second, _ = fetch_imerg_subset(
        _guard(), FIXTURE_WINDOW, DAY, tmp_path, opener=_never, cmr_opener=_never
    )
    assert second == payload, "a cached subset needs neither token nor request"


def test_fetch_refuses_a_payload_that_is_not_a_granule(tmp_path, monkeypatch):
    monkeypatch.setenv(EARTHDATA_TOKEN_ENV, "test-token")
    with pytest.raises(HarmonyError, match="not an IMERG"):
        fetch_imerg_subset(
            _guard(),
            FIXTURE_WINDOW,
            DAY,
            tmp_path,
            opener=lambda url: b'{"status": "running"}',
            cmr_opener=lambda url: _cmr(GRANULE),
        )
    assert list(tmp_path.iterdir()) == [], "a refused payload is not cached"


def test_cases_for_day_builds_the_geometries_from_the_subset(tmp_path, monkeypatch):
    monkeypatch.setenv(EARTHDATA_TOKEN_ENV, "test-token")
    payload = IMERG_FIXTURE.read_bytes()
    cases = cases_for_day(
        _guard(),
        FIXTURE_WINDOW,
        DAY,
        tmp_path,
        opener=lambda url: payload,
        cmr_opener=lambda url: _cmr(GRANULE),
        geometries=(Geometry("shifted"),),
    )
    assert [c.geometry for c in cases] == ["shifted"]
    case = cases[0]
    assert case.estate == "imerg" and case.units == "mm/day" and case.variable == "precipitation"
    assert case.family == "imerg-fixture-oklahoma-MAM-2025"
    assert case.config_id == "imerg-fixture-oklahoma-20250506T00-shifted"
    assert case.identity == harmony_subset_url(GRANULE, FIXTURE_WINDOW)
    assert case.attributes["timestamp"] == datetime(2025, 5, 6, tzinfo=UTC).isoformat()
    assert case.target.shape == (3, 4)


def test_default_geometries_fit_a_ten_cell_window():
    assert [g.label for g in IMERG_GEOMETRIES] == ["shifted", "reconstruction-f2", "unnested-5to3"]


def _year_entries(
    year: int,
    *,
    drop_days: set[date] | frozenset[date] = frozenset(),
    dup_days: set[date] | frozenset[date] = frozenset(),
):
    entries = []
    cur = date(year, 1, 1)
    end = date(year, 12, 31)
    while cur <= end:
        if cur not in drop_days:
            entries.append(
                {
                    "id": f"G-{cur.isoformat()}-GES_DISC",
                    "time_start": f"{cur.isoformat()}T00:00:00.000Z",
                }
            )
            if cur in dup_days:
                entries.append(
                    {
                        "id": f"G-{cur.isoformat()}-DUP-GES_DISC",
                        "time_start": f"{cur.isoformat()}T00:00:00.000Z",
                    }
                )
        cur += timedelta(days=1)
    return entries


def test_imerg_2025_archive_completeness_complete_incomplete_duplicates_and_pagination():
    url = cmr_year_search_url(2025, page_num=1, page_size=200)
    assert f"collection_concept_id={COLLECTION_ID}" in url
    assert "temporal=2025-01-01T00:00:00Z,2025-12-31T23:59:59Z" in url
    assert "page_size=200&page_num=1" in url

    # Complete 2025 archive paginated across two pages of 200.
    all_2025 = _year_entries(2025)
    pages = {
        "page_num=1": json.dumps({"feed": {"entry": all_2025[:200]}}).encode(),
        "page_num=2": json.dumps({"feed": {"entry": all_2025[200:]}}).encode(),
    }

    def paged_opener(u: str) -> bytes:
        for token, payload in pages.items():
            if token in u:
                return payload
        raise AssertionError(f"unexpected page request {u}")

    complete = check_imerg_2025_completeness(opener=paged_opener, page_size=200)
    assert isinstance(complete, ArchiveCompletenessReport)
    assert complete.year == 2025
    assert complete.expected_days == 365 and complete.observed_days == 365
    assert complete.missing_dates == () and complete.duplicate_dates == ()
    assert complete.first_available == date(2025, 1, 1)
    assert complete.last_available == date(2025, 12, 31)
    assert complete.completeness_fraction == pytest.approx(1.0)
    assert complete.is_complete is True

    # Incomplete 2025 archive (missing late December due to Final-run latency).
    missing_set = {date(2025, 12, 30), date(2025, 12, 31)}
    incomplete_entries = _year_entries(2025, drop_days=missing_set)
    incomplete = check_imerg_2025_completeness(
        opener=lambda _u: json.dumps({"feed": {"entry": incomplete_entries}}).encode()
    )
    assert incomplete.is_complete is False
    assert incomplete.observed_days == 363
    assert incomplete.missing_dates == (date(2025, 12, 30), date(2025, 12, 31))

    # Duplicate granule day fails completeness check.
    dup_entries = _year_entries(2025, dup_days={date(2025, 6, 15)})
    dup_report = check_imerg_archive_completeness(
        2025,
        opener=lambda _u: json.dumps({"feed": {"entry": dup_entries}}).encode(),
    )
    assert dup_report.is_complete is False
    assert dup_report.duplicate_dates == (date(2025, 6, 15),)

    # Malformed CMR response raises HarmonyError.
    with pytest.raises(HarmonyError, match="CMR"):
        check_imerg_2025_completeness(opener=lambda _u: b"<html>error</html>")
