"""``terraroute-estates`` loads the frozen chain or refuses (spec Section 5.6)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from terraroute.cli import terraroute_estates_main
from terraroute.data.products.windows import held_out_window_names, proposed_windows
from terraroute.study.estates import cli as estates_cli
from terraroute.study.estates import imerg_harmony, mrms_scaleup
from terraroute.study.holdout import (
    HeldOutYear,
    proposed_amendment,
    proposed_manifest,
    write_manifest,
)

MRMS_FIXTURE = Path(__file__).parent / "fixtures" / "mrms_qpe_tiny.grib2.gz"


@pytest.mark.parametrize(
    "argv",
    [
        ["tier-a", "--out", "x", "--events", "2"],
        [
            "mrms",
            "--out",
            "x",
            "--cache",
            "c",
            "--windows",
            "kansas",
            "--start",
            "2025-05-01",
            "--end",
            "2025-05-02",
        ],
        [
            "imerg",
            "--out",
            "x",
            "--cache",
            "c",
            "--windows",
            "kansas",
            "--start",
            "2025-05-01",
            "--end",
            "2025-05-02",
        ],
        ["verify-stations", "--cache", "c"],
    ],
)
def test_every_subcommand_refuses_to_run_without_a_frozen_manifest(tmp_path, capsys, argv):
    args = [a if a not in ("x", "c") else str(tmp_path / a) for a in argv]
    assert terraroute_estates_main(["--holdout-dir", str(tmp_path / "holdout"), *args]) == 1
    captured = capsys.readouterr()
    assert "no frozen held-out manifest" in captured.err
    assert not (tmp_path / "x").exists()


def test_tier_a_refuses_a_frozen_chain_without_tier_a_ranges(tmp_path, capsys):
    write_manifest(proposed_manifest(), tmp_path / "holdout")
    code = terraroute_estates_main(
        [
            "--holdout-dir",
            str(tmp_path / "holdout"),
            "tier-a",
            "--out",
            str(tmp_path / "x"),
            "--events",
            "2",
        ]
    )
    assert code == 1
    assert "Tier A ranges" in capsys.readouterr().err
    assert not (tmp_path / "x").exists()


def test_mrms_runs_discovery_and_the_writer_from_the_frozen_chain(tmp_path, capsys, monkeypatch):
    pytest.importorskip("xesmf", reason="the estate writer runs the library operators")
    write_manifest(proposed_manifest(), tmp_path / "holdout")
    hours = [datetime(2025, 9, 19, 8, tzinfo=UTC)]
    monkeypatch.setattr(estates_cli, "discover", lambda *a, **k: hours)
    monkeypatch.setattr(mrms_scaleup, "fetch_mrms", lambda *a, **k: MRMS_FIXTURE.read_bytes())
    code = terraroute_estates_main(
        [
            "--holdout-dir",
            str(tmp_path / "holdout"),
            "mrms",
            "--out",
            str(tmp_path / "x"),
            "--cache",
            str(tmp_path / "c"),
            "--windows",
            "fixture-plains:37.5:40.5:-105.5:-101.5",
            "--station",
            "KICT",
            "--start",
            "2025-09-19",
            "--end",
            "2025-09-19",
            "--geometries",
            "shifted",
        ]
    )
    assert code == 0, capsys.readouterr().err
    assert (tmp_path / "x" / "manifest.json").is_file()
    assert "1 cases" in capsys.readouterr().out


def _never(*args, **kwargs):
    raise AssertionError("no archive may be read before the guard")


def test_verify_stations_asks_the_time_guard_before_reading_the_archive(
    tmp_path, capsys, monkeypatch
):
    held_out_2025 = proposed_manifest().model_copy(
        update={"years": (HeldOutYear(year=2025, products=("mrms",)),)}
    )
    write_manifest(held_out_2025, tmp_path / "holdout")
    monkeypatch.setattr(estates_cli, "discover_wet_hours", _never, raising=False)
    monkeypatch.setattr(mrms_scaleup, "discover_wet_hours", _never)
    code = terraroute_estates_main(["--holdout-dir", str(tmp_path / "holdout"), "verify-stations"])
    err = capsys.readouterr().err
    assert code == 1
    assert "refused by the held-out guard" in err and "held-out year 2025" in err
    assert "no archive may be read" not in err, "no station may be queried before the guard refuses"


PREREGISTRATION_SHA = "5e" * 32
DEVELOPMENT_MANIFEST = {
    "sweep_id": "estates-mrms",
    "created_at": "2026-11-12T00:00:00Z",
    "engine_version": "xesmf 0.9.2; esmpy 8.9.1",
    "schema_version": "0.7",
    "platform": "linux/x86_64",
    "provenance": {"generator": "test", "seed": 0, "suite_digest": "abc"},
    "n_configs": 1,
    "n_methods": 3,
    "n_label_rows": 3,
    "notes": "",
}


@pytest.fixture
def frozen(tmp_path, monkeypatch) -> list[str]:
    """The frozen chain and the preregistration hash, with every archive read forbidden."""
    first = proposed_manifest()
    write_manifest(first, tmp_path / "holdout")
    write_manifest(proposed_amendment(first), tmp_path / "holdout")
    monkeypatch.setattr(estates_cli, "discover_wet_hours", _never)
    monkeypatch.setattr(mrms_scaleup, "discover_wet_hours", _never)
    monkeypatch.setattr(mrms_scaleup, "fetch_mrms", _never)
    monkeypatch.setattr(imerg_harmony, "cmr_granule_id", _never)
    monkeypatch.delenv(imerg_harmony.EARTHDATA_TOKEN_ENV, raising=False)
    return ["--holdout-dir", str(tmp_path / "holdout"), "--confirmatory", PREREGISTRATION_SHA]


def _product(command: str, out: Path, window: str, day: str) -> list[str]:
    args = [command, "--out", str(out), "--cache", str(out.parent / "cache"), "--windows", window]
    return [*args, "--start", day, "--end", day, "--geometries", "shifted"]


@pytest.mark.parametrize("sha", ["5e" * 31, "5E" * 32, "5g" * 32])
@pytest.mark.parametrize("command", ["mrms", "imerg", "verify-stations", "tier-a"])
def test_confirmatory_refuses_a_value_that_is_not_a_sha256(tmp_path, capsys, frozen, command, sha):
    out = tmp_path / "held-out" / "x"
    argv = {
        "verify-stations": ["verify-stations"],
        "tier-a": ["tier-a", "--out", str(out), "--events", "2"],
    }.get(command) or _product(command, out, "tennessee", "2025-05-01")

    assert terraroute_estates_main([*frozen[:3], sha, *argv]) == 1
    err = capsys.readouterr().err
    assert "64 lowercase hexadecimal characters" in err
    assert "no archive may be read" not in err
    assert not out.parent.exists()


@pytest.mark.parametrize("content", [json.dumps(DEVELOPMENT_MANIFEST), "not a manifest"])
@pytest.mark.parametrize("out", ["exports/held-out", "exports/mrms-2026/tennessee/deeper"])
def test_confirmatory_refuses_an_out_beside_a_development_export(
    tmp_path, capsys, frozen, out, content
):
    development = tmp_path / "exports" / "mrms-kansas"
    development.mkdir(parents=True)
    (development / "manifest.json").write_text(content)
    (development / "labels.arrow").write_bytes(b"")

    argv = _product("mrms", tmp_path / out, "tennessee", "2025-05-01")
    assert terraroute_estates_main([*frozen, *argv]) == 1
    err = capsys.readouterr().err
    assert "development export" in err and str(tmp_path / "exports") in err
    assert "no archive may be read" not in err
    assert not (tmp_path / out).exists()


@pytest.mark.parametrize("content", [json.dumps({"name": "web-app"}), "not a manifest"])
def test_confirmatory_ignores_a_manifest_json_that_is_not_an_export(
    tmp_path, capsys, frozen, monkeypatch, content
):
    unrelated = tmp_path / "exports-holdout" / "web-app"
    unrelated.mkdir(parents=True)
    (unrelated / "manifest.json").write_text(content)
    monkeypatch.setattr(estates_cli, "discover", lambda *a, **k: [])

    argv = _product("mrms", tmp_path / "exports-holdout" / "tennessee", "tennessee", "2025-05-01")
    assert terraroute_estates_main([*frozen, *argv]) == 1
    captured = capsys.readouterr()
    assert "tennessee: 0 wet hours at KBNA" in captured.out
    assert captured.err.strip() == "no cases to write"


def test_confirmatory_accepts_an_out_beside_a_confirmatory_export(
    tmp_path, capsys, frozen, monkeypatch
):
    earlier = tmp_path / "exports-holdout" / "minnesota"
    earlier.mkdir(parents=True)
    stamp = {"preregistration_sha256": PREREGISTRATION_SHA}
    (earlier / "manifest.json").write_text(
        json.dumps({**DEVELOPMENT_MANIFEST, "confirmatory": stamp})
    )
    (earlier / "labels.arrow").write_bytes(b"")
    monkeypatch.setattr(estates_cli, "discover", lambda *a, **k: [])

    argv = _product("mrms", tmp_path / "exports-holdout" / "tennessee", "tennessee", "2025-05-01")
    assert terraroute_estates_main([*frozen, *argv]) == 1
    captured = capsys.readouterr()
    assert "tennessee: 0 wet hours at KBNA" in captured.out
    assert captured.err.strip() == "no cases to write"


def _tennessee_field(*args, **kwargs) -> xr.DataArray:
    window = proposed_windows()["tennessee"]
    lat = window.lat_min + 0.05 * (np.arange(20) + 0.5)
    lon = window.lon_min + 0.05 * (np.arange(20) + 0.5)
    values = 2.0 + np.sin(np.deg2rad(lat))[:, None] * 10 + np.cos(np.deg2rad(lon))[None, :] * 3
    return xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={"lat": lat, "lon": lon},
        name="precipitation",
        attrs={"units": "mm"},
    )


def test_confirmatory_mrms_stamps_the_manifest_with_the_preregistration_hash(
    tmp_path, capsys, frozen, monkeypatch
):
    pytest.importorskip("xesmf", reason="the estate writer runs the library operators")
    hours = [datetime(2025, 9, 19, 8, tzinfo=UTC)]
    monkeypatch.setattr(estates_cli, "discover", lambda *a, **k: hours)
    monkeypatch.setattr(mrms_scaleup, "fetch_mrms", lambda *a, **k: b"")
    monkeypatch.setattr(mrms_scaleup, "decode_mrms", _tennessee_field)
    out = tmp_path / "exports-holdout" / "mrms" / "tennessee"

    code = terraroute_estates_main([*frozen, *_product("mrms", out, "tennessee", "2025-09-19")])
    assert code == 0, capsys.readouterr().err
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["confirmatory"] == {
        "preregistration_sha256": PREREGISTRATION_SHA,
        "tier_a_held_out_parameters": [],
    }
    assert "1 cases" in capsys.readouterr().out


def test_confirmatory_imerg_stamps_the_manifest_with_the_preregistration_hash(
    tmp_path, capsys, frozen, monkeypatch
):
    pytest.importorskip("xesmf", reason="the estate writer runs the library operators")
    monkeypatch.setattr(mrms_scaleup, "fetch_mrms", lambda *a, **k: b"")
    monkeypatch.setattr(mrms_scaleup, "decode_mrms", _tennessee_field)

    def one_case(guard, window, day, cache, *, geometries):
        hour = datetime(day.year, day.month, day.day, 8, tzinfo=UTC)
        return mrms_scaleup.cases_for_hour(guard, window, hour, cache, geometries=geometries)

    monkeypatch.setattr(estates_cli, "cases_for_day", one_case)
    out = tmp_path / "exports-holdout" / "imerg" / "tennessee"

    code = terraroute_estates_main([*frozen, *_product("imerg", out, "tennessee", "2025-09-19")])
    assert code == 0, capsys.readouterr().err
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["confirmatory"]["preregistration_sha256"] == PREREGISTRATION_SHA


@pytest.mark.parametrize(
    ("window", "day", "reason"),
    [
        ("kansas", "2025-05-01", "training window 'kansas'"),
        ("fixture-plains:37.5:40.5:-105.5:-101.5", "2025-05-01", "registered"),
        ("southern-plains", "2026-05-01", "registered"),
    ],
)
@pytest.mark.parametrize("command", ["mrms", "imerg"])
def test_confirmatory_builds_refuse_training_and_unregistered_windows_before_any_fetch(
    tmp_path, capsys, frozen, command, window, day, reason
):
    out = tmp_path / "held-out" / "x"
    argv = _product(command, out, window, day)
    if command == "mrms":
        argv += ["--station", "KICT"]
    assert terraroute_estates_main([*frozen, *argv]) == 1
    err = capsys.readouterr().err
    assert "refused by the held-out guard" in err and reason in err
    assert not out.exists()


@pytest.mark.parametrize(
    ("window", "day"),
    [("tennessee", "2025-05-01"), ("tennessee", "2026-05-01"), ("kansas", "2026-05-01")],
)
def test_confirmatory_imerg_admits_held_out_cases_as_far_as_the_token_gate(
    tmp_path, capsys, frozen, window, day
):
    out = tmp_path / "held-out" / "x"
    assert terraroute_estates_main([*frozen, *_product("imerg", out, window, day)]) == 1
    err = capsys.readouterr().err
    assert "refused by the held-out guard" not in err
    assert imerg_harmony.EARTHDATA_TOKEN_ENV in err


def test_confirmatory_tier_a_refuses_a_draw_without_its_held_out_parameters(
    tmp_path, capsys, frozen
):
    out = tmp_path / "held-out" / "tier-a"
    assert terraroute_estates_main([*frozen, "tier-a", "--out", str(out), "--events", "2"]) == 1
    err = capsys.readouterr().err
    assert "--held-out-parameters" in err and "--confirmatory" in err
    assert not out.parent.exists()


def test_tier_a_refuses_held_out_parameters_without_the_flag(tmp_path, capsys, frozen):
    out = tmp_path / "x"
    argv = ["tier-a", "--out", str(out), "--events", "2", "--held-out-parameters", "anisotropy"]
    assert terraroute_estates_main([*frozen[:2], *argv]) == 1
    err = capsys.readouterr().err
    assert "--held-out-parameters" in err and "--confirmatory" in err
    assert not out.exists()


def test_confirmatory_tier_a_refuses_a_parameter_named_twice(tmp_path, capsys, frozen):
    out = tmp_path / "held-out" / "tier-a"
    argv = ["tier-a", "--out", str(out), "--events", "2"]
    argv += ["--held-out-parameters", "anisotropy", "anisotropy"]
    assert terraroute_estates_main([*frozen, *argv]) == 1
    assert "held-out range" in capsys.readouterr().err
    assert not out.parent.exists()


def test_confirmatory_tier_a_refuses_the_seed_of_the_development_estate(tmp_path, capsys, frozen):
    out = tmp_path / "held-out" / "tier-a"
    argv = ["tier-a", "--out", str(out), "--events", "2", "--held-out-parameters", "anisotropy"]
    assert terraroute_estates_main([*frozen, *argv, "--seed", "0"]) == 1
    assert "--seed" in capsys.readouterr().err
    assert not out.parent.exists()


def test_confirmatory_tier_a_stamps_the_manifest_with_the_hash_and_the_parameters(
    tmp_path, capsys, frozen
):
    pytest.importorskip("xesmf", reason="the estate writer runs the library operators")
    out = tmp_path / "exports-holdout" / "tier-a"
    names = ["wet_fraction", "source_cell_deg"]
    argv = ["tier-a", "--out", str(out), "--events", "2", "--seed", "5"]

    code = terraroute_estates_main([*frozen, *argv, "--held-out-parameters", *names])
    assert code == 0, capsys.readouterr().err
    assert "2 cases" in capsys.readouterr().out
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["confirmatory"] == {
        "preregistration_sha256": PREREGISTRATION_SHA,
        "tier_a_held_out_parameters": sorted(names),
    }
    held = {r.parameter: r for r in proposed_amendment(proposed_manifest()).tier_a_ranges}
    index = json.loads((out / "event_index.json").read_text())
    assert len(index) == 2
    for name in names:
        assert all(held[name].contains(event[name]) for event in index.values()), name


def test_confirmatory_verify_stations_asks_for_exactly_the_eight_held_out_stations(
    capsys, frozen, monkeypatch
):
    asked: list[tuple[str, object, object]] = []

    def record(station, start, end, **kwargs):
        asked.append((station, start, end))
        return []

    monkeypatch.setattr(estates_cli, "discover_wet_hours", record)
    assert terraroute_estates_main([*frozen, "verify-stations"]) == 0
    day = estates_cli.STATION_CHECK_DAY
    assert asked == [
        (station, day, day)
        for station in ("KMSO", "KABQ", "KSAT", "KMSP", "KBNA", "KBAX", "KMIA", "KBGR")
    ]
    out = capsys.readouterr().out
    assert [line.split(":")[0] for line in out.splitlines()] == held_out_window_names()


def test_without_the_flag_a_held_out_window_has_no_station(tmp_path, frozen):
    argv = _product("mrms", tmp_path / "x", "tennessee", "2025-05-01")
    with pytest.raises(SystemExit, match="no registered station for window 'tennessee'"):
        terraroute_estates_main([*frozen[:2], *argv])
