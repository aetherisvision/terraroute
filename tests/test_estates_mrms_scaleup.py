"""The MRMS scale-up: stations, wet-hour discovery and cases behind the guard (spec 5.4)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.windows import (
    held_out_window_names,
    proposed_windows,
    training_window_names,
)
from terraroute.study.estates.cases import Geometry
from terraroute.study.estates.mrms_scaleup import (
    HELD_OUT_STATIONS,
    MRMS_GEOMETRIES,
    SCALEUP_STATIONS,
    Station,
    cases_for_hour,
    discover,
    family,
    season,
)
from terraroute.study.holdout import HeldOutDataError, HoldoutGuard, proposed_manifest

MRMS_FIXTURE = Path(__file__).parent / "fixtures" / "mrms_qpe_tiny.grib2.gz"
FIXTURE_WINDOW = SpatialWindow(
    region="fixture-plains", lat_min=37.5, lat_max=40.5, lon_min=-105.5, lon_max=-101.5
)
HEADER = "station,valid,p01i\n"


def _guard() -> HoldoutGuard:
    return HoldoutGuard(proposed_manifest())


def _never(url: str) -> bytes:
    raise AssertionError(f"the opener must not be called before the guard: {url}")


def _csv(*rows: str) -> bytes:
    return (HEADER + "".join(f"KICT,{row}\n" for row in rows)).encode("utf-8")


def test_every_training_window_has_a_station_inside_it_and_no_held_out_window_has_one():
    windows = proposed_windows()
    assert set(SCALEUP_STATIONS) == set(training_window_names())
    assert not set(SCALEUP_STATIONS) & set(held_out_window_names())
    for name, station in SCALEUP_STATIONS.items():
        assert isinstance(station, Station)
        window = windows[name]
        assert window.lat_min < station.lat_deg < window.lat_max, name
        assert window.lon_min < station.lon_deg < window.lon_max, name
        assert len(station.id) == 4 and station.id.startswith("K"), name


def test_every_held_out_window_has_its_own_station_inside_it():
    windows = proposed_windows()
    assert list(HELD_OUT_STATIONS) == held_out_window_names()
    assert not set(HELD_OUT_STATIONS) & set(SCALEUP_STATIONS)
    assert {s.id for s in HELD_OUT_STATIONS.values()}.isdisjoint(
        s.id for s in SCALEUP_STATIONS.values()
    )
    assert {name: station.id for name, station in HELD_OUT_STATIONS.items()} == {
        "northern-rockies": "KMSO",
        "new-mexico": "KABQ",
        "south-texas": "KSAT",
        "minnesota": "KMSP",
        "tennessee": "KBNA",
        "lower-michigan-thumb": "KBAX",
        "south-florida": "KMIA",
        "interior-maine": "KBGR",
    }
    for name, station in HELD_OUT_STATIONS.items():
        assert isinstance(station, Station)
        window = windows[name]
        assert window.lat_min < station.lat_deg < window.lat_max, name
        assert window.lon_min < station.lon_deg < window.lon_max, name


def test_season_and_family_follow_the_plan():
    assert [season(m) for m in (12, 1, 2, 3, 5, 6, 8, 9, 11)] == [
        "DJF",
        "DJF",
        "DJF",
        "MAM",
        "MAM",
        "JJA",
        "JJA",
        "SON",
        "SON",
    ]
    assert family("mrms", "kansas", datetime(2025, 5, 6, 16, tzinfo=UTC)) == "mrms-kansas-MAM-2025"


def test_discover_refuses_a_held_out_window_before_any_fetch():
    with pytest.raises(HeldOutDataError, match="tennessee"):
        discover(
            _guard(),
            proposed_windows()["tennessee"],
            "KBNA",
            date(2025, 5, 1),
            date(2025, 5, 31),
            opener=_never,
        )


def test_discover_refuses_a_span_that_reaches_the_held_out_year():
    with pytest.raises(HeldOutDataError, match="2026"):
        discover(
            _guard(),
            proposed_windows()["kansas"],
            "KICT",
            date(2025, 12, 1),
            date(2026, 1, 5),
            opener=_never,
        )


def test_discover_refuses_an_observation_that_rounds_into_the_held_out_year():
    opener = lambda url: _csv("2025-12-31 23:52,0.05")  # noqa: E731
    with pytest.raises(HeldOutDataError, match="2026"):
        discover(
            _guard(),
            proposed_windows()["kansas"],
            "KICT",
            date(2025, 12, 31),
            date(2025, 12, 31),
            opener=opener,
        )


def test_discover_returns_sorted_unique_mrms_hours_of_the_wet_observations():
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return _csv(
            "2025-05-06 15:52,0.12",
            "2025-05-06 16:52,M",
            "2025-05-06 17:52,T",
            "2025-05-06 18:52,0.01",
            "2025-05-06 18:58,0.02",
        )

    hours = discover(
        _guard(),
        proposed_windows()["kansas"],
        "KICT",
        date(2025, 5, 6),
        date(2025, 5, 6),
        opener=opener,
    )
    assert hours == [
        datetime(2025, 5, 6, 16, tzinfo=UTC),
        datetime(2025, 5, 6, 19, tzinfo=UTC),
    ]
    assert len(calls) == 1 and "station=KICT" in calls[0]


def test_cases_for_hour_refuses_a_held_out_window_before_the_fetch(tmp_path):
    with pytest.raises(HeldOutDataError, match="new-mexico"):
        cases_for_hour(
            _guard(),
            proposed_windows()["new-mexico"],
            datetime(2025, 5, 6, 16, tzinfo=UTC),
            tmp_path,
            opener=_never,
        )


def test_cases_for_hour_refuses_a_held_out_hour_before_the_fetch(tmp_path):
    with pytest.raises(HeldOutDataError, match="2026"):
        cases_for_hour(
            _guard(), FIXTURE_WINDOW, datetime(2026, 1, 1, 0, tzinfo=UTC), tmp_path, opener=_never
        )


def test_cases_for_hour_builds_the_geometries_from_the_fetched_field(tmp_path):
    payload = MRMS_FIXTURE.read_bytes()
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return payload

    hour = datetime(2025, 9, 19, 8, tzinfo=UTC)
    geometries = (Geometry("shifted"), Geometry("reconstruction", factor=2))
    cases = cases_for_hour(
        _guard(), FIXTURE_WINDOW, hour, tmp_path, opener=opener, geometries=geometries
    )
    assert len(calls) == 1 and calls[0].endswith(".grib2.gz")
    assert [c.geometry for c in cases] == ["shifted", "reconstruction-f2"]
    assert cases[0].estate == "mrms" and cases[0].units == "mm"
    assert cases[0].family == "mrms-fixture-plains-SON-2025"
    assert cases[0].identity == calls[0]
    assert cases[0].config_id == "mrms-fixture-plains-20250919T08-shifted"
    # The 3 by 4 fixture trims to 2 by 4 for the factor-2 geometry.
    assert cases[0].target.shape == (2, 4) and cases[1].source.shape == (1, 2)
    # A second call is served from the cache without the opener.
    cases_for_hour(_guard(), FIXTURE_WINDOW, hour, tmp_path, opener=_never, geometries=geometries)


def test_default_geometries_separate_nearest_from_conservative():
    labels = [g.label for g in MRMS_GEOMETRIES]
    assert labels == ["shifted", "reconstruction-f2", "reconstruction-f4", "unnested-4to3"]
