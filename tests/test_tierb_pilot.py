"""Offline tests for the Tier B pilot driver (docs/ROADMAP.md M1).

Exercises the complete fetch -> decode -> crop -> event -> write -> validate
path using the existing checked-in tiny fixtures through injected openers.
No live network is reachable from this module; the registered production
windows/timestamps/URLs are never used here because they do not intersect
the tiny fixtures' coordinate domains -- see ``pilot.py``'s injectable
``events``/``opener`` parameters (Fable fix (2)).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from terraroute.data.contract import SweepExportReader
from terraroute.data.products import imerg as imerg_module
from terraroute.data.products import pilot
from terraroute.data.products.common import SpatialWindow

IMERG_FIXTURE = Path(__file__).parent / "fixtures" / "imerg_daily_v07_tiny.nc4"
MRMS_FIXTURE = Path(__file__).parent / "fixtures" / "mrms_qpe_tiny.grib2.gz"

# Windows sized to contain each fixture's full coordinate domain (IMERG:
# lat 34.95-35.15, lon -100.15..-99.85; MRMS: lat 38-40, lon -105..-102) --
# not the production SOUTHERN_PLAINS/GULF_COAST windows, which do not
# intersect either fixture.
IMERG_TEST_WINDOW = SpatialWindow(
    region="test-imerg", lat_min=34.9, lat_max=35.2, lon_min=-100.2, lon_max=-99.8
)
MRMS_TEST_WINDOW = SpatialWindow(
    region="test-mrms", lat_min=37.9, lat_max=40.1, lon_min=-105.1, lon_max=-101.9
)
TEST_TIMESTAMP = datetime(2025, 9, 19, 8, 0, tzinfo=UTC)
TEST_IMERG_URL = "https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGDF.07/2025/09/tiny.nc4"


def test_run_mrms_pilot_writes_a_validating_export_offline(tmp_path: Path) -> None:
    payload = MRMS_FIXTURE.read_bytes()
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return payload

    summary = pilot.run_mrms_pilot(
        tmp_path / "mrms-export",
        tmp_path / "cache",
        events=[(MRMS_TEST_WINDOW, TEST_TIMESTAMP)],
        opener=opener,
    )

    assert len(calls) == 1
    assert summary["schema_version"] == "0.6"
    assert summary["config_count"] == 2  # shifted + reconstruction siblings
    assert summary["label_row_count"] == 6  # 2 configs x 3 methods
    assert summary["export_bytes"] > 0
    assert len(summary["fetches"]) == 1
    fetch = summary["fetches"][0]
    assert fetch["cache_hit"] is False
    assert fetch["payload_bytes"] == len(payload)
    assert set(summary["realized_field_stats"]) == {
        row["config_id"] for row in _label_rows(summary["export_dir"])
    }

    # Round-trips through the same validator terraroute-validate-sweep uses.
    reader = SweepExportReader(summary["export_dir"])
    labels = reader.labels
    assert set(labels["reference_provenance"].unique()) == {"product-self-reference"}
    for config_id, _ in reader.iter_pairs():
        assert config_id in set(labels["config_id"])


def test_run_mrms_pilot_second_run_reuses_the_cache(tmp_path: Path) -> None:
    payload = MRMS_FIXTURE.read_bytes()
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return payload

    cache_dir = tmp_path / "cache"
    pilot.run_mrms_pilot(
        tmp_path / "first",
        cache_dir,
        events=[(MRMS_TEST_WINDOW, TEST_TIMESTAMP)],
        opener=opener,
    )
    assert len(calls) == 1

    summary = pilot.run_mrms_pilot(
        tmp_path / "second",
        cache_dir,
        events=[(MRMS_TEST_WINDOW, TEST_TIMESTAMP)],
        opener=opener,
    )

    assert len(calls) == 1  # opener not called again; cache hit
    assert summary["fetches"][0]["cache_hit"] is True


def test_run_imerg_pilot_writes_a_validating_export_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(imerg_module.EARTHDATA_TOKEN_ENV, "offline-test-token")
    payload = IMERG_FIXTURE.read_bytes()
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return payload

    summary = pilot.run_imerg_pilot(
        tmp_path / "imerg-export",
        tmp_path / "cache",
        events=[(IMERG_TEST_WINDOW, TEST_TIMESTAMP, TEST_IMERG_URL)],
        opener=opener,
    )

    assert len(calls) == 1
    assert summary["schema_version"] == "0.6"
    assert summary["config_count"] == 2
    assert summary["export_bytes"] > 0
    reader = SweepExportReader(summary["export_dir"])
    assert set(reader.labels["reference_provenance"].unique()) == {"product-self-reference"}


def test_run_imerg_pilot_without_earthdata_token_raises_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(imerg_module.EARTHDATA_TOKEN_ENV, raising=False)

    def opener(url: str) -> bytes:
        raise AssertionError("opener must not be called before the token check")

    with pytest.raises(imerg_module.EarthdataAuthRequired):
        pilot.run_imerg_pilot(
            tmp_path / "imerg-export",
            tmp_path / "cache",
            events=[(IMERG_TEST_WINDOW, TEST_TIMESTAMP, TEST_IMERG_URL)],
            opener=opener,
        )


def test_run_tierb_pilot_writes_both_legs_as_two_independent_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(imerg_module.EARTHDATA_TOKEN_ENV, "offline-test-token")
    mrms_payload = MRMS_FIXTURE.read_bytes()
    imerg_payload = IMERG_FIXTURE.read_bytes()

    summary = pilot.run_tierb_pilot(
        tmp_path / "pilot",
        tmp_path / "cache",
        mrms_events=[(MRMS_TEST_WINDOW, TEST_TIMESTAMP)],
        imerg_events=[(IMERG_TEST_WINDOW, TEST_TIMESTAMP, TEST_IMERG_URL)],
        mrms_opener=lambda url: mrms_payload,
        imerg_opener=lambda url: imerg_payload,
    )

    assert set(summary) == {"mrms", "imerg"}
    mrms_dir = Path(summary["mrms"]["export_dir"])
    imerg_dir = Path(summary["imerg"]["export_dir"])
    assert mrms_dir != imerg_dir
    assert mrms_dir.parent == imerg_dir.parent == tmp_path / "pilot"

    # Each leg independently satisfies the same validator terraroute-validate-sweep uses.
    for report in (summary["mrms"], summary["imerg"]):
        reader = SweepExportReader(report["export_dir"])
        assert reader.manifest.schema_version == "0.6"


_REGISTERED_STATIONS = {
    "southern-plains": (35.3889, -97.6006),  # KOKC
    "gulf-coast": (29.9933, -90.2511),  # KMSY
    "pacific-northwest": (47.4447, -122.3144),  # KSEA
    "desert-southwest": (33.4343, -112.0116),  # KPHX
    "upper-midwest": (41.9602, -87.9316),  # KORD
    "northeast-coast": (42.3606, -71.0097),  # KBOS
    "high-plains": (39.8328, -104.6575),  # KDEN
    "southeast": (33.6301, -84.4418),  # KATL
}


def test_registered_windows_are_named_and_contain_their_station() -> None:
    assert {w.region for w in pilot.REGISTERED_WINDOWS} == set(_REGISTERED_STATIONS)
    for window in pilot.REGISTERED_WINDOWS:
        station_lat, station_lon = _REGISTERED_STATIONS[window.region]
        assert window.lat_min < station_lat < window.lat_max, window.region
        assert window.lon_min < station_lon < window.lon_max, window.region


def test_tierb_stations_covers_exactly_the_registered_windows() -> None:
    # event_selection.py's RNG consumption depends on this mapping's keys
    # (and iteration order) matching REGISTERED_WINDOWS exactly -- a
    # window with no station, or a station key naming an unregistered
    # window, would silently change what tierb_full_scale.py reproduces.
    assert set(pilot.TIERB_STATIONS) == set(pilot.REGISTERED_WINDOWS)
    expected_codes = {
        "southern-plains": "KOKC",
        "gulf-coast": "KMSY",
        "pacific-northwest": "KSEA",
        "desert-southwest": "KPHX",
        "upper-midwest": "KORD",
        "northeast-coast": "KBOS",
        "high-plains": "KDEN",
        "southeast": "KATL",
    }
    for window, station in pilot.TIERB_STATIONS.items():
        assert station == expected_codes[window.region]


def test_registered_windows_are_pairwise_disjoint() -> None:
    windows = pilot.REGISTERED_WINDOWS
    for i, left in enumerate(windows):
        for right in windows[i + 1 :]:
            lat_overlap = left.lat_min < right.lat_max and right.lat_min < left.lat_max
            lon_overlap = left.lon_min < right.lon_max and right.lon_min < left.lon_max
            assert not (lat_overlap and lon_overlap), f"{left.region} overlaps {right.region}"


def test_trim_to_factor_rejects_a_field_too_small_for_the_factor() -> None:
    import numpy as np
    import xarray as xr

    field = xr.DataArray(
        np.zeros((1, 4)),
        dims=("lat", "lon"),
        coords={"lat": [1.0], "lon": [1.0, 2.0, 3.0, 4.0]},
    )
    with pytest.raises(ValueError, match="too small"):
        pilot._trim_to_factor(field, factor=2)


def _label_rows(export_dir: str) -> list[dict]:
    reader = SweepExportReader(export_dir)
    return reader.labels.to_dict(orient="records")
