"""Phase 0 held-out set: the window rule, the manifest hash, freezing and the guard."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from terraroute.cli import terraroute_holdout_main
from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.windows import (
    CURRENT_WINDOWS,
    PROPOSED_CENTRES,
    held_out_window_names,
    proposed_windows,
    training_window_names,
)
from terraroute.study.holdout import (
    HASH_NAME,
    MANIFEST_NAME,
    ConfirmatoryGuard,
    HeldOutDataError,
    HeldOutRange,
    HeldOutYear,
    HoldoutGuard,
    HoldoutManifest,
    amend,
    load_chain,
    load_frozen,
    merge,
    proposed_amendment,
    proposed_manifest,
    write_manifest,
)

# The eight held-out windows recorded by the 2026-10-23 exploration (worked
# examples, plan-mrms-windows figure); the rule must keep reproducing them.
EXPLORATION_HELD_OUT = [
    "northern-rockies", "new-mexico", "south-texas", "minnesota",
    "tennessee", "lower-michigan-thumb", "south-florida", "interior-maine",
]


def test_held_out_rule_reproduces_the_exploration() -> None:
    assert held_out_window_names() == EXPLORATION_HELD_OUT


def test_windows_partition_the_proposed_set() -> None:
    held, train = set(held_out_window_names()), set(training_window_names())
    assert len(held) == 8 and len(train) == 16
    assert held.isdisjoint(train) and held | train == set(PROPOSED_CENTRES)
    assert {w.region for w in CURRENT_WINDOWS}.isdisjoint(held | train)


def test_proposed_windows_are_one_degree_boxes() -> None:
    for name, window in proposed_windows().items():
        lat, lon = PROPOSED_CENTRES[name]
        assert window.lat_max - window.lat_min == pytest.approx(1.0)
        assert window.lon_max - window.lon_min == pytest.approx(1.0)
        assert (window.lat_min + window.lat_max) / 2 == pytest.approx(lat)
        assert (window.lon_min + window.lon_max) / 2 == pytest.approx(lon)


def test_hash_is_of_the_canonical_content() -> None:
    a, b = proposed_manifest(), proposed_manifest()
    assert a.sha256() == b.sha256() and len(a.sha256()) == 64
    assert proposed_manifest(prepared="2026-10-24").sha256() != a.sha256()


def test_freeze_writes_once_and_verifies(tmp_path) -> None:
    manifest = proposed_manifest()
    write_manifest(manifest, tmp_path)
    assert load_frozen(tmp_path) == manifest
    with pytest.raises(FileExistsError):
        write_manifest(manifest, tmp_path)


def test_a_changed_manifest_is_refused(tmp_path) -> None:
    write_manifest(proposed_manifest(), tmp_path)
    path = tmp_path / MANIFEST_NAME
    record = json.loads(path.read_text())
    record["years"] = [{"year": 2025, "products": None}]
    path.write_text(json.dumps(record))
    with pytest.raises(HeldOutDataError):
        load_frozen(tmp_path)
    assert (tmp_path / HASH_NAME).exists()


def test_guard_refuses_held_out_windows_by_name_and_by_ground() -> None:
    guard = HoldoutGuard(proposed_manifest())
    windows = proposed_windows()
    guard.check_window(windows["kansas"])
    with pytest.raises(HeldOutDataError):
        guard.check_window(windows["south-texas"])
    held = windows["south-texas"]
    renamed = SpatialWindow(region="my-box", lat_min=held.lat_min, lat_max=held.lat_max,
                            lon_min=held.lon_min, lon_max=held.lon_max)
    with pytest.raises(HeldOutDataError):
        guard.check_window(renamed)
    shifted = SpatialWindow(region="near-texas", lat_min=held.lat_min + 0.5,
                            lat_max=held.lat_max + 0.5, lon_min=held.lon_min,
                            lon_max=held.lon_max)
    with pytest.raises(HeldOutDataError):
        guard.check_window(shifted)
    # The same ground written in the 0..360 convention is still held out.
    wrapped = SpatialWindow(region="my-box-east", lat_min=held.lat_min, lat_max=held.lat_max,
                            lon_min=held.lon_min + 360.0, lon_max=held.lon_max + 360.0)
    with pytest.raises(HeldOutDataError):
        guard.check_window(wrapped)
    # ...and a 0..360 window one degree east of it is not.
    guard.check_window(SpatialWindow(region="east-of-texas", lat_min=held.lat_min,
                                     lat_max=held.lat_max, lon_min=held.lon_max + 360.0,
                                     lon_max=held.lon_max + 361.0))
    for window in CURRENT_WINDOWS:
        guard.check_window(window)


def test_guard_refuses_a_registry_that_drifted_from_the_frozen_windows() -> None:
    manifest = proposed_manifest()
    moved = manifest.regions[0].model_copy(update={"lat_min": manifest.regions[0].lat_min + 0.1})
    drifted = manifest.model_copy(update={"regions": (moved, *manifest.regions[1:])})
    with pytest.raises(HeldOutDataError):
        HoldoutGuard(drifted)


def test_guard_refuses_spans_that_reach_the_held_out_year() -> None:
    guard = HoldoutGuard(proposed_manifest())
    guard.check_time("mrms", datetime(2025, 12, 31, 23, tzinfo=UTC))
    with pytest.raises(HeldOutDataError):
        guard.check_time("mrms", datetime(2026, 1, 1, 0, tzinfo=UTC))
    # 2025-12-31 20:00 at UTC-5 is already 2026 in UTC.
    with pytest.raises(HeldOutDataError):
        guard.check_time("mrms", datetime(2025, 12, 31, 20, tzinfo=timezone(timedelta(hours=-5))))
    # A 24 h accumulation labelled at its start in 2025 still reaches 2026.
    with pytest.raises(HeldOutDataError):
        guard.check_time("stage_iv", datetime(2025, 12, 31, 12, tzinfo=UTC),
                         datetime(2026, 1, 1, 12, tzinfo=UTC))
    with pytest.raises(HeldOutDataError):
        guard.check_time("mrms", datetime(2025, 6, 1))
    with pytest.raises(HeldOutDataError):
        guard.check_time("mrms", datetime(2025, 6, 2, tzinfo=UTC), datetime(2025, 6, 1, tzinfo=UTC))


def test_a_product_scoped_year_applies_only_to_its_products() -> None:
    manifest = proposed_manifest().model_copy(
        update={"years": (HeldOutYear(year=2026, products=("mrms",)),)})
    guard = HoldoutGuard(manifest)
    guard.check_time("imerg", datetime(2026, 3, 1, tzinfo=UTC))
    with pytest.raises(HeldOutDataError):
        guard.check_time("mrms", datetime(2026, 3, 1, tzinfo=UTC))


BETA = HeldOutRange(parameter="spectral_slope_beta", low_exclusive=5.0, high_inclusive=6.0)


def test_tier_a_check_fails_closed() -> None:
    first = proposed_manifest()
    assert first.tier_a_ranges == ()  # added by amendment at Phase 2
    guard = HoldoutGuard(merge([first, amend(first, "2026-11-09", tier_a_ranges=(BETA,))]))
    guard.check_tier_a({"spectral_slope_beta": 5.0})
    for draw in ({"spectral_slope_beta": 5.5}, {}, {"beta": 5.5},
                 {"spectral_slope_beta": float("nan")}):
        with pytest.raises(HeldOutDataError):
            guard.check_tier_a(draw)


def test_the_chain_only_grows_and_verifies_every_link(tmp_path) -> None:
    first = proposed_manifest()
    write_manifest(first, tmp_path)
    second = amend(first, "2026-11-09", tier_a_ranges=(BETA,))
    write_manifest(second, tmp_path)
    merged = load_frozen(tmp_path)
    assert merged.tier_a_ranges == (BETA,) and merged.regions == first.regions
    assert [m.sequence for m in load_chain(tmp_path)] == [1, 2]
    with pytest.raises(FileExistsError):
        write_manifest(second, tmp_path)
    # A second amendment number 2 is refused; one that skips ahead is refused.
    with pytest.raises(FileExistsError):
        write_manifest(amend(first, "2026-11-10", notes=("late",)), tmp_path)
    with pytest.raises(HeldOutDataError):
        write_manifest(HoldoutManifest(sequence=4, previous_sha256=second.sha256(),
                                       prepared="2026-11-10"), tmp_path)
    # Tampering with the first manifest breaks the chain on load.
    path = tmp_path / MANIFEST_NAME
    record = json.loads(path.read_text())
    record["notes"] = list(record["notes"])[:1]
    path.write_text(json.dumps(record))
    with pytest.raises(HeldOutDataError):
        load_frozen(tmp_path)


def test_a_gap_or_orphan_in_the_chain_fails_closed(tmp_path) -> None:
    first = proposed_manifest()
    write_manifest(first, tmp_path)
    second = amend(first, "2026-11-09", tier_a_ranges=(BETA,))
    write_manifest(second, tmp_path)
    third = amend(second, "2026-11-10", notes=("third",))
    write_manifest(third, tmp_path)
    assert [m.sequence for m in load_chain(tmp_path)] == [1, 2, 3]
    # Deleting the middle link must not quietly shorten the chain to [1].
    (tmp_path / "holdout-manifest.2.json").unlink()
    with pytest.raises(HeldOutDataError, match="gap or an orphaned"):
        load_frozen(tmp_path)
    # An orphaned hash file is refused too.
    (tmp_path / "holdout-manifest.3.json").unlink()
    with pytest.raises(HeldOutDataError, match="gap or an orphaned"):
        load_frozen(tmp_path)


def test_freeze_cannot_overwrite_a_record_that_appeared_after_the_check(tmp_path, monkeypatch):
    # Simulate a competing freezer that wins the race between the existence
    # check and the write: the file exists by the time this one opens it.
    import terraroute.study.holdout as holdout_module

    manifest = proposed_manifest()
    original_mkdir = holdout_module.Path.mkdir

    def mkdir_then_race(self, *args, **kwargs):
        original_mkdir(self, *args, **kwargs)
        (self / MANIFEST_NAME).write_text("{}")

    monkeypatch.setattr(holdout_module.Path, "mkdir", mkdir_then_race)
    with pytest.raises(FileExistsError):
        write_manifest(manifest, tmp_path)
    assert (tmp_path / MANIFEST_NAME).read_text() == "{}"
    assert not (tmp_path / HASH_NAME).exists()


def test_only_the_first_manifest_lacks_a_link() -> None:
    with pytest.raises(ValidationError):
        HoldoutManifest(sequence=2, prepared="2026-11-09")
    with pytest.raises(ValidationError):
        HoldoutManifest(sequence=1, previous_sha256="0" * 64, prepared="2026-11-09")


def test_frozen_manifest_refuses_coercion_and_a_missing_or_wrong_hash(tmp_path) -> None:
    write_manifest(proposed_manifest(), tmp_path)
    path, hash_path = tmp_path / MANIFEST_NAME, tmp_path / HASH_NAME
    good = path.read_text()
    record = json.loads(good)
    record["years"][0]["year"] = "2026"
    path.write_text(json.dumps(record))
    with pytest.raises(ValidationError):
        load_frozen(tmp_path)
    path.write_text(good)
    hash_path.write_text("0" * 64 + "\n")
    with pytest.raises(HeldOutDataError):
        load_frozen(tmp_path)
    hash_path.unlink()
    with pytest.raises(HeldOutDataError):
        load_frozen(tmp_path)


def test_cli_prints_freezes_and_verifies(tmp_path, capsys) -> None:
    assert terraroute_holdout_main([]) == 0
    assert proposed_manifest().sha256() in capsys.readouterr().out
    assert terraroute_holdout_main(["--freeze", str(tmp_path)]) == 0
    assert terraroute_holdout_main(["--verify", str(tmp_path)]) == 0
    assert "verified" in capsys.readouterr().out


PREREGISTRATION_SHA = "ab" * 32
HELD_OUT = held_out_window_names()
TRAINING = training_window_names()
DEVELOPMENT_DRAW = {
    "spectral_slope_beta": 3.0,
    "anisotropy": 1.0,
    "wet_fraction": 0.5,
    "latitude_center_deg": 40.0,
    "source_cell_deg": 0.1,
}
HELD_OUT_VALUES = {
    "spectral_slope_beta": 5.5,
    "anisotropy": 4.0,
    "wet_fraction": 0.2,
    "latitude_center_deg": 60.0,
    "source_cell_deg": 1.0,
}
INTO_2026 = (datetime(2025, 12, 31, 12, tzinfo=UTC), datetime(2026, 1, 1, 12, tzinfo=UTC))
OUT_OF_2026 = (datetime(2026, 12, 31, 12, tzinfo=UTC), datetime(2027, 1, 1, 12, tzinfo=UTC))


def _amended() -> HoldoutManifest:
    first = proposed_manifest()
    return merge([first, proposed_amendment(first)])


def _confirmatory(name: str | None = None) -> ConfirmatoryGuard:
    guard = ConfirmatoryGuard(_amended(), PREREGISTRATION_SHA)
    return guard if name is None else guard.for_window(proposed_windows()[name])


def _whole_year(year: int) -> tuple[datetime, datetime]:
    return datetime(year, 1, 1, tzinfo=UTC), datetime(year, 12, 31, 23, tzinfo=UTC)


def _admits(check, *args) -> bool:
    try:
        check(*args)
    except HeldOutDataError:
        return False
    return True


@pytest.mark.parametrize("year", [2024, 2025])
@pytest.mark.parametrize("name", HELD_OUT)
def test_confirmatory_guard_admits_a_held_out_window_before_2026(name, year) -> None:
    guard = _confirmatory(name)
    guard.check_window(proposed_windows()[name])
    guard.check_time("mrms", *_whole_year(year))
    guard.check_time("imerg", datetime(year, 6, 1, tzinfo=UTC))


@pytest.mark.parametrize("year", [2024, 2025])
@pytest.mark.parametrize("name", TRAINING)
def test_confirmatory_guard_refuses_a_training_window_before_2026(name, year) -> None:
    guard = _confirmatory(name)
    with pytest.raises(HeldOutDataError, match=name):
        guard.check_time("mrms", *_whole_year(year))
    with pytest.raises(HeldOutDataError, match=name):
        guard.check_time("imerg", datetime(year, 6, 1, tzinfo=UTC))


@pytest.mark.parametrize("name", [*HELD_OUT, *TRAINING])
def test_confirmatory_guard_admits_every_registered_window_in_2026(name) -> None:
    guard = _confirmatory(name)
    guard.check_window(proposed_windows()[name])
    guard.check_time("mrms", *_whole_year(2026))
    guard.check_time("mrms", datetime(2026, 1, 1, tzinfo=UTC))


@pytest.mark.parametrize("span", [INTO_2026, OUT_OF_2026])
@pytest.mark.parametrize("name", ["tennessee", "kansas"])
def test_confirmatory_guard_refuses_a_span_that_crosses_the_2026_boundary(name, span) -> None:
    with pytest.raises(HeldOutDataError, match="2026"):
        _confirmatory(name).check_time("mrms", *span)


def test_an_unbound_confirmatory_guard_refuses_every_window_and_span() -> None:
    guard = _confirmatory()
    assert guard.window is None
    with pytest.raises(HeldOutDataError, match="bound"):
        guard.check_window(proposed_windows()["tennessee"])
    with pytest.raises(HeldOutDataError, match="bound"):
        guard.check_time("mrms", datetime(2026, 3, 1, tzinfo=UTC))


def test_for_window_binds_a_new_guard_and_only_to_a_registered_window() -> None:
    guard = _confirmatory()
    tennessee = proposed_windows()["tennessee"]
    bound = guard.for_window(tennessee)
    assert isinstance(bound, HoldoutGuard)
    assert bound.window == tennessee and guard.window is None
    assert bound.preregistration_sha256 == PREREGISTRATION_SHA
    assert bound.manifest == guard.manifest
    with pytest.raises(HeldOutDataError, match="south-texas"):
        bound.check_window(proposed_windows()["south-texas"])

    renamed = tennessee.model_copy(update={"region": "my-box"})
    moved = tennessee.model_copy(update={"lat_min": tennessee.lat_min + 0.1})
    for window in (renamed, moved, CURRENT_WINDOWS[0]):
        with pytest.raises(HeldOutDataError, match="registered"):
            guard.for_window(window)
        with pytest.raises(HeldOutDataError, match="registered"):
            ConfirmatoryGuard(_amended(), PREREGISTRATION_SHA, window=window)


def test_confirmatory_guard_refuses_naive_and_reversed_timestamps() -> None:
    guard = _confirmatory("tennessee")
    with pytest.raises(HeldOutDataError, match="timezone"):
        guard.check_time("mrms", datetime(2026, 6, 1))
    with pytest.raises(HeldOutDataError, match="before it starts"):
        guard.check_time("mrms", datetime(2026, 6, 2, tzinfo=UTC), datetime(2026, 6, 1, tzinfo=UTC))


@pytest.mark.parametrize("sha", ["AB" * 32, "ab" * 31, "ab" * 32 + "\n", "", None])
def test_confirmatory_guard_needs_a_sha256_of_the_preregistration(sha) -> None:
    with pytest.raises(HeldOutDataError, match="preregistration"):
        ConfirmatoryGuard(_amended(), sha)


def test_confirmatory_guard_refuses_a_registry_that_drifted() -> None:
    manifest = proposed_manifest()
    moved = manifest.regions[0].model_copy(update={"lat_min": manifest.regions[0].lat_min + 0.1})
    drifted = manifest.model_copy(update={"regions": (moved, *manifest.regions[1:])})
    with pytest.raises(HeldOutDataError, match="drifted"):
        ConfirmatoryGuard(drifted, PREREGISTRATION_SHA)


@pytest.mark.parametrize("parameter", sorted(HELD_OUT_VALUES))
def test_confirmatory_tier_a_admits_a_draw_with_one_parameter_held_out(parameter) -> None:
    draw = {**DEVELOPMENT_DRAW, parameter: HELD_OUT_VALUES[parameter]}
    _confirmatory().check_tier_a(draw)
    with pytest.raises(HeldOutDataError):
        HoldoutGuard(_amended()).check_tier_a(draw)


def test_confirmatory_tier_a_refuses_what_is_not_held_out_or_cannot_be_judged() -> None:
    guard = _confirmatory()
    with pytest.raises(HeldOutDataError, match="held-out range"):
        guard.check_tier_a(DEVELOPMENT_DRAW)
    HoldoutGuard(_amended()).check_tier_a(DEVELOPMENT_DRAW)
    held_out = {**DEVELOPMENT_DRAW, "spectral_slope_beta": 5.5}
    missing = {k: v for k, v in held_out.items() if k != "anisotropy"}
    with pytest.raises(HeldOutDataError, match="anisotropy"):
        guard.check_tier_a(missing)
    with pytest.raises(HeldOutDataError, match="NaN"):
        guard.check_tier_a({**held_out, "wet_fraction": float("nan")})
    # A chain without Tier A ranges names nothing a draw could be held out by.
    with pytest.raises(HeldOutDataError, match="held-out range"):
        ConfirmatoryGuard(proposed_manifest(), PREREGISTRATION_SHA).check_tier_a(held_out)


@pytest.mark.parametrize("name", [*HELD_OUT, *TRAINING])
def test_the_two_guards_never_both_admit_a_window_and_span(name) -> None:
    window = proposed_windows()[name]
    development, confirmatory = HoldoutGuard(_amended()), _confirmatory(name)
    spans = {2024: _whole_year(2024), 2025: _whole_year(2025), 2026: _whole_year(2026)}
    spans |= {"into 2026": INTO_2026, "out of 2026": OUT_OF_2026}
    for label, span in spans.items():
        by_development = _admits(development.check_window, window) and _admits(
            development.check_time, "mrms", *span
        )
        by_confirmatory = _admits(confirmatory.check_window, window) and _admits(
            confirmatory.check_time, "mrms", *span
        )
        assert by_development == (name in TRAINING and label in (2024, 2025)), label
        in_one_year = isinstance(label, int)
        assert by_confirmatory == (in_one_year and (label == 2026 or name in HELD_OUT)), label
        assert not (by_development and by_confirmatory), label
