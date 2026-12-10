"""Offline tests for ``terraroute-fetch-full-scale`` (data/products/full_scale.py).

Uses the same injected opener / tiny event list pattern as
``tests/test_tierb_pilot.py``. No live network is reachable from this
module. Registered production events (``tierb_full_scale.MRMS_EVENTS`` /
``IMERG_EVENTS``) are never fetched here -- only used, read-only, by the
``--cache-only`` cold-cache test, which must refuse before calling any
opener.

Five distinct fake regions, all sharing the real pilot test fixtures'
coordinate domain (so decode/crop succeeds identically regardless of the
region label), give five distinct ``product|region|season`` families per
product -- ``family_split.freeze_family_split``'s stated minimum.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from terraroute.data.contract import SweepExportReader
from terraroute.data.family_split import read_split_assignments, validate_split_coverage
from terraroute.data.products import full_scale
from terraroute.data.products import imerg as imerg_module
from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.mrms import build_mrms_url
from terraroute.data.products.tierb_full_scale import IMERG_EVENTS, MRMS_EVENTS

MRMS_FIXTURE = Path(__file__).parent / "fixtures" / "mrms_qpe_tiny.grib2.gz"
IMERG_FIXTURE = Path(__file__).parent / "fixtures" / "imerg_daily_v07_tiny.nc4"

# Same bounds as test_tierb_pilot.py's MRMS_TEST_WINDOW/IMERG_TEST_WINDOW --
# only the region name (and therefore the family key) differs per entry.
_MRMS_BOUNDS = dict(lat_min=37.9, lat_max=40.1, lon_min=-105.1, lon_max=-101.9)
_IMERG_BOUNDS = dict(lat_min=34.9, lat_max=35.2, lon_min=-100.2, lon_max=-99.8)

_FAMILY_REGIONS = ("fam-a", "fam-b", "fam-c", "fam-d", "fam-e")


def _tiny_mrms_events() -> tuple[tuple[SpatialWindow, datetime], ...]:
    return tuple(
        (
            SpatialWindow(region=region, **_MRMS_BOUNDS),
            datetime(2025, 1, 1 + i, 8, 0, tzinfo=UTC),
        )
        for i, region in enumerate(_FAMILY_REGIONS)
    )


def _tiny_imerg_events() -> tuple[tuple[SpatialWindow, datetime, str], ...]:
    return tuple(
        (
            SpatialWindow(region=region, **_IMERG_BOUNDS),
            datetime(2025, 2, 1 + i, tzinfo=UTC),
            f"https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGDF.07/2025/02/tiny-{i}.nc4",
        )
        for i, region in enumerate(_FAMILY_REGIONS)
    )


def _mrms_opener_factory():
    payload = MRMS_FIXTURE.read_bytes()
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return payload

    return opener, calls


def _imerg_opener_factory():
    payload = IMERG_FIXTURE.read_bytes()
    calls: list[str] = []

    def opener(url: str) -> bytes:
        calls.append(url)
        return payload

    return opener, calls


def test_run_full_scale_fetch_writes_both_products_and_freezes_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(imerg_module.EARTHDATA_TOKEN_ENV, "offline-test-token")
    mrms_opener, mrms_calls = _mrms_opener_factory()
    imerg_opener, imerg_calls = _imerg_opener_factory()

    summary = full_scale.run_full_scale_fetch(
        tmp_path / "estate",
        tmp_path / "cache",
        products="both",
        mrms_events=_tiny_mrms_events(),
        imerg_events=_tiny_imerg_events(),
        mrms_opener=mrms_opener,
        imerg_opener=imerg_opener,
    )

    assert len(mrms_calls) == 5
    assert len(imerg_calls) == 5
    assert set(summary["products"]) == {"mrms", "imerg"}

    for product in ("mrms", "imerg"):
        export_dir = Path(summary["products"][product]["export_dir"])
        reader = SweepExportReader(export_dir)
        split_path = export_dir / "split_assignments.csv"
        assert split_path.is_file()
        assignments = read_split_assignments(split_path)
        # Never read rows belonging to the frozen test split -- only
        # coverage-validate the assignment sidecar itself.
        validate_split_coverage(reader.config_ids(), assignments)
        assert set(assignments["split"]) <= {"train", "calibration", "validation", "test"}
        assert "test" in set(assignments["split"])
        assert "validation" in set(assignments["split"])

    summary_path = Path(summary["summary_path"])
    assert summary_path.is_file()
    assert summary_path.parent == tmp_path / "estate"
    assert summary["total_config_count"] == (
        summary["products"]["mrms"]["config_count"] + summary["products"]["imerg"]["config_count"]
    )


def test_run_full_scale_fetch_derives_frozen_backup_name_from_run_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An explicit run_date makes the backup filename deterministic for the
    # test, instead of depending on whatever "today" happens to be.
    monkeypatch.setenv(imerg_module.EARTHDATA_TOKEN_ENV, "offline-test-token")
    mrms_opener, _ = _mrms_opener_factory()

    summary = full_scale.run_full_scale_fetch(
        tmp_path / "estate",
        tmp_path / "cache",
        products="mrms",
        mrms_events=_tiny_mrms_events(),
        mrms_opener=mrms_opener,
        run_date=date(2026, 9, 3),
    )

    assert summary["run_date"] == "2026-09-03"
    export_dir = Path(summary["products"]["mrms"]["export_dir"])
    backup_path = export_dir / "split_assignments.frozen-2026-09-03.csv"
    assert backup_path.is_file()
    # The date-stamped 2026-08-28 name stays reserved for the existing
    # estate; a fresh run at a different date must not reuse it.
    assert not (export_dir / "split_assignments.frozen-2026-08-28.csv").exists()


def test_run_full_scale_fetch_defaults_run_date_to_today(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(imerg_module.EARTHDATA_TOKEN_ENV, "offline-test-token")
    mrms_opener, _ = _mrms_opener_factory()

    summary = full_scale.run_full_scale_fetch(
        tmp_path / "estate",
        tmp_path / "cache",
        products="mrms",
        mrms_events=_tiny_mrms_events(),
        mrms_opener=mrms_opener,
    )

    today = date.today().isoformat()
    assert summary["run_date"] == today
    export_dir = Path(summary["products"]["mrms"]["export_dir"])
    assert (export_dir / f"split_assignments.frozen-{today}.csv").is_file()


def test_run_full_scale_fetch_refuses_when_out_dir_exists(tmp_path: Path) -> None:
    existing = tmp_path / "estate"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        full_scale.run_full_scale_fetch(
            existing,
            tmp_path / "cache",
            products="mrms",
            mrms_events=_tiny_mrms_events(),
            mrms_opener=lambda url: MRMS_FIXTURE.read_bytes(),
        )


def test_run_full_scale_fetch_single_product_only_touches_that_product(
    tmp_path: Path,
) -> None:
    mrms_opener, mrms_calls = _mrms_opener_factory()

    summary = full_scale.run_full_scale_fetch(
        tmp_path / "estate",
        tmp_path / "cache",
        products="mrms",
        mrms_events=_tiny_mrms_events(),
        mrms_opener=mrms_opener,
    )

    assert set(summary["products"]) == {"mrms"}
    assert len(mrms_calls) == 5
    assert not (tmp_path / "estate" / "imerg").exists()


def test_cache_only_refuses_before_any_fetch_on_a_cold_cache(tmp_path: Path) -> None:
    def opener(url: str) -> bytes:
        raise AssertionError("opener must not be called when --cache-only refuses")

    with pytest.raises(full_scale.CacheMissError) as excinfo:
        full_scale.run_full_scale_fetch(
            tmp_path / "estate",
            tmp_path / "cache",
            products="mrms",
            cache_only=True,
            mrms_events=_tiny_mrms_events(),
            mrms_opener=opener,
        )
    assert "5" in str(excinfo.value)
    assert not (tmp_path / "estate").exists()


def test_untokened_cold_cache_imerg_run_refuses_at_the_token_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reaches full_scale.py's actual token pre-flight: real registered
    # IMERG events (cold cache => all miss), no injected opener (so a real
    # auth path would be exercised if the pre-flight did not refuse first),
    # and no token in the environment.
    monkeypatch.delenv(imerg_module.EARTHDATA_TOKEN_ENV, raising=False)
    out_dir = tmp_path / "estate"

    with pytest.raises(imerg_module.EarthdataAuthRequired) as excinfo:
        full_scale.run_full_scale_fetch(
            out_dir,
            tmp_path / "cache",
            products="imerg",
        )

    assert not out_dir.exists()
    assert "cache" in str(excinfo.value)


def test_whitespace_only_token_is_treated_as_absent_at_the_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # fetch_imerg itself treats a whitespace-only token as absent (`.strip()`
    # in imerg.py); the pre-flight in full_scale.py must agree, or a
    # whitespace-only token would sail past the pre-flight here only to be
    # refused later by fetch_imerg, after burning the MRMS leg.
    monkeypatch.setenv(imerg_module.EARTHDATA_TOKEN_ENV, "   ")
    out_dir = tmp_path / "estate"

    with pytest.raises(imerg_module.EarthdataAuthRequired):
        full_scale.run_full_scale_fetch(
            out_dir,
            tmp_path / "cache",
            products="imerg",
        )

    assert not out_dir.exists()


def test_check_cache_coverage_reports_misses_for_registered_events_without_fetching(
    tmp_path: Path,
) -> None:
    # Uses the real registered event lists but only checks a cold cache
    # directory -- no network call, no opener, ever invoked.
    misses = full_scale.check_cache_coverage(cache_dir=tmp_path / "cold-cache", products="both")
    assert len(misses["mrms"]) == len(MRMS_EVENTS)
    assert len(misses["imerg"]) == len(IMERG_EVENTS)
    assert misses["mrms"][0] == build_mrms_url(MRMS_EVENTS[0][1])


def test_check_cache_coverage_reports_no_misses_once_cache_is_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(imerg_module.EARTHDATA_TOKEN_ENV, "offline-test-token")
    cache_dir = tmp_path / "cache"
    mrms_opener, _ = _mrms_opener_factory()
    imerg_opener, _ = _imerg_opener_factory()
    events = _tiny_mrms_events()
    imerg_events = _tiny_imerg_events()

    full_scale.run_full_scale_fetch(
        tmp_path / "estate",
        cache_dir,
        products="both",
        mrms_events=events,
        imerg_events=imerg_events,
        mrms_opener=mrms_opener,
        imerg_opener=imerg_opener,
    )

    misses = full_scale.check_cache_coverage(
        cache_dir=cache_dir, products="both", mrms_events=events, imerg_events=imerg_events
    )
    assert misses == {"mrms": [], "imerg": []}


def test_products_choice_rejects_an_unknown_value(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        full_scale.run_full_scale_fetch(
            tmp_path / "estate",
            tmp_path / "cache",
            products="goes",  # type: ignore[arg-type]
        )


def test_cli_help() -> None:
    from terraroute.cli import terraroute_fetch_full_scale_main

    with pytest.raises(SystemExit) as excinfo:
        terraroute_fetch_full_scale_main(["--help"])
    assert excinfo.value.code == 0
