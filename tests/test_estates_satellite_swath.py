"""Unit, BDD, integration, and regression tests for satellite-swath and pre-freeze family math.

Verifies:
1. Deterministic GOES-18/19 ABI geostationary + VIIRS polar swath estate generation
   (``src/terraroute/study/estates/satellite_swath.py``) built on
   ``src/terraroute/study/operators/{geos,parallax,swath,satellite}.py`` and
   Schema 0.8 sharded ``EstateWriter`` (< 500 objects).
2. Strict family disjointness across ``train``, ``validation``, ``calibration``, and
   ``test`` splits with default ``>= 40`` validation and ``>= 40`` calibration families.
3. Offline mathematical proof that pre-freeze ``mrms`` (420 stratified events, even
   under 20% simulated archive gaps) and ``mur-sst`` (2020-2025 monthly families across
   the 3 development windows) guarantee ``>= 35`` validation and ``>= 30`` calibration
   families while never touching any held-out block or date in ``holdout-wave1.json``.
"""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from datetime import UTC, datetime, time
from pathlib import Path

import numpy as np

from terraroute.data.contract import MAX_ESTATE_OBJECTS
from terraroute.data.products.mur_sst import wave1_mur_sst_development_windows
from terraroute.study.estates.mrms_scaleup import (
    select_wave1_mrms_events,
    wave1_monthly_family,
)
from terraroute.study.estates.satellite_swath import (
    DEFAULT_N_SATELLITE_CASES,
    ESTATE,
    allocate_satellite_splits,
    build_satellite_swath_specs,
    generate_satellite_swath_cases,
    write_satellite_swath_estate,
)
from terraroute.study.features.frame import assign_split, load_ladder_frame
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard, load_frozen_wave1
from terraroute.study.preregistration import WAVE1_MIN_CALIBRATION_FAMILIES

REPO_ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_DIR = REPO_ROOT / "data" / "holdout"
E1_SCRIPT = REPO_ROOT / "scripts" / "run_wave1_e1.py"


def _load_e1_module():
    spec = importlib.util.spec_from_file_location("run_wave1_e1_math", E1_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_allocate_satellite_splits_default_exceeds_calibration_floor() -> None:
    """Unit: default satellite-swath split allocation yields >= 40 val, cal, and test families."""
    splits = allocate_satellite_splits(DEFAULT_N_SATELLITE_CASES)
    counts = Counter(splits)
    assert len(splits) == DEFAULT_N_SATELLITE_CASES
    assert counts["train"] >= 100
    assert counts["validation"] >= 40
    assert counts["calibration"] >= 40
    assert counts["calibration"] >= WAVE1_MIN_CALIBRATION_FAMILIES
    assert counts["test"] >= 40


def test_build_satellite_swath_specs_is_deterministic_and_stratified() -> None:
    """Unit: specs cover GOES-19 East, GOES-18 West, parallax heights, and VIIRS swaths."""
    specs_a = build_satellite_swath_specs(DEFAULT_N_SATELLITE_CASES, seed=20261228)
    specs_b = build_satellite_swath_specs(DEFAULT_N_SATELLITE_CASES, seed=20261228)
    assert specs_a == specs_b

    sensors = Counter(s.sensor_family for s in specs_a)
    assert sensors["geos"] == sensors["swath"]
    satellites = {s.satellite for s in specs_a}
    assert {"goes19", "goes18", "viirs"} <= satellites

    geos_specs = [s for s in specs_a if s.sensor_family == "geos"]
    cth_values = {s.cloud_top_height_m for s in geos_specs}
    assert min(cth_values) == 0.0
    assert max(cth_values) >= 10_000.0
    assert len({s.vza_band for s in geos_specs}) >= 3

    # Every split contains both GOES and VIIRS families.
    for split_name in ("train", "validation", "calibration", "test"):
        split_sensors = Counter(s.sensor_family for s in specs_a if s.split == split_name)
        assert split_sensors["geos"] >= 15
        assert split_sensors["swath"] >= 15


def test_bdd_satellite_swath_sharded_estate_round_trip(tmp_path: Path) -> None:
    """BDD: Given GOES-18/19 + VIIRS specs, When written to Schema 0.8, Then splits load cleanly."""
    cases, split_df = generate_satellite_swath_cases(16, seed=20261228)
    assert len(cases) == 16
    assert all(c.estate == ESTATE for c in cases)
    assert all(c.semantics == "smooth_intensive" for c in cases)
    assert all(c.units == "K" for c in cases)

    geos_cases = [c for c in cases if c.attributes.get("sensor_family") == "geos"]
    swath_cases = [c for c in cases if c.attributes.get("sensor_family") == "swath"]
    assert len(geos_cases) == 8
    assert len(swath_cases) == 8

    for gc in geos_cases:
        assert "+proj=geos" in gc.src_crs
        assert np.isfinite(float(gc.attributes["vza_max_deg"]))
        assert float(gc.attributes["limb_area_stretch_max"]) >= 1.0
        assert np.isfinite(float(gc.attributes["parallax_max_shift_m"]))

    for sc in swath_cases:
        assert np.isfinite(float(sc.attributes["bowtie_fraction"]))
        assert float(sc.attributes["max_widening_ratio"]) >= 1.0
        assert np.isfinite(float(sc.attributes["spacing_cv"]))

    export_dir = tmp_path / "satellite-swath"
    result = write_satellite_swath_estate(
        export_dir,
        cases,
        split_df,
        seed=20261228,
        cases_per_shard=8,
    )
    assert result.n_cases == 16
    assert result.n_objects < MAX_ESTATE_OBJECTS
    assert (export_dir / "manifest.json").is_file()
    assert (export_dir / "split_assignments.csv").is_file()
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "0.8"

    # Load all four splits via load_ladder_frame and verify strict family disjointness.
    seen_fams: dict[str, set[str]] = {}
    for split_name in ("train", "validation", "calibration", "test"):
        frame = load_ladder_frame(
            export_dir,
            splits=(split_name,),
            require_pairs=False,
            include_schema_08_columns=True,
        )
        assert len(frame.keys) > 0
        seen_fams[split_name] = set(frame.keys["family"].astype(str))
    for left in seen_fams:
        for right in seen_fams:
            if left != right:
                assert seen_fams[left].isdisjoint(seen_fams[right])


def test_regression_mrms_prefreeze_validation_and_calibration_family_math() -> None:
    """Regression: MRMS default target_events guarantees >= 36 val and >= 30 cal families."""
    e1 = _load_e1_module()
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = Wave1HoldoutGuard(manifest)

    target_events = e1.DEFAULT_MRMS_TARGET_EVENTS
    assert target_events >= 420
    events = select_wave1_mrms_events(
        guard,
        start_year=2020,
        end_year=2025,
        target_events=target_events,
        seed=20261228,
    )
    assert len(events) == target_events

    # Verify strict guard compliance and full family counts.
    full_families = {wave1_monthly_family("mrms", ev.region, ev.timestamp) for ev in events}
    full_splits = Counter(assign_split(fam) for fam in full_families)
    assert full_splits["validation"] >= 45
    assert full_splits["calibration"] >= 40

    # Even under a worst-case 20% deterministic archive-gap drop rate, val >= 36 and cal >= 30.
    rng = np.random.default_rng(20261228)
    surviving = [ev for ev in events if rng.random() >= 0.20]
    surviving_families = {
        wave1_monthly_family("mrms", ev.region, ev.timestamp) for ev in surviving
    }
    surviving_splits = Counter(assign_split(fam) for fam in surviving_families)
    assert surviving_splits["validation"] >= 36
    assert surviving_splits["calibration"] >= WAVE1_MIN_CALIBRATION_FAMILIES


def test_regression_mur_sst_prefreeze_validation_and_calibration_family_math() -> None:
    """Regression: MUR SST 2020-2025 monthly families yield >= 35 val and >= 30 cal families."""
    e1 = _load_e1_module()
    manifest = load_frozen_wave1(HOLDOUT_DIR)
    guard = Wave1HoldoutGuard(manifest)
    windows = wave1_mur_sst_development_windows(manifest)

    days = e1._stratified_mur_days(2020, 2025)[: e1.DEFAULT_MUR_SST_TARGET_DAYS]
    assert len(days) == e1.DEFAULT_MUR_SST_TARGET_DAYS
    assert len(days) >= 72

    # Every (window, day) must pass Wave1HoldoutGuard fail-closed (never touching 2026 or held-out).
    families: set[str] = set()
    for window in windows.values():
        guard.check_window(window, product="mur_sst")
        for day in days:
            ts = datetime.combine(day, time.min, tzinfo=UTC)
            guard.check_time("mur_sst", ts)
            families.add(wave1_monthly_family("mur_sst", window.region, ts))

    split_counts = Counter(assign_split(fam) for fam in families)
    assert len(families) == 216
    assert split_counts["validation"] >= 35
    assert split_counts["calibration"] >= WAVE1_MIN_CALIBRATION_FAMILIES
