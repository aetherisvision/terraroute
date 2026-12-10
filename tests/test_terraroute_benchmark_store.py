"""Tests for the persisted Tier A manufactured benchmark (Fable review item
5, 2026-09-03): ``cold_latency_s`` is measured wall-clock, so a saved-and-
reloaded frame must be byte-identical across loads rather than silently
re-timed.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from terraroute.benchmark_store import (
    generator_version,
    load_manufactured_benchmark,
    load_manufactured_benchmark_manifest,
    save_manufactured_benchmark,
)
from terraroute.manufactured import make_manufactured_plan_outcomes


def test_two_loads_of_a_saved_benchmark_are_bit_identical(tmp_path):
    frame = make_manufactured_plan_outcomes(n_events=12, seed=3, timing_repeats=1)
    path = tmp_path / "manufactured_benchmark.arrow"

    save_manufactured_benchmark(frame, path, n_events=12, seed=3)
    first = load_manufactured_benchmark(path)
    second = load_manufactured_benchmark(path)

    pd.testing.assert_frame_equal(first, second)
    # And the loaded frame matches what was actually written (values, not
    # just internal consistency between two loads).
    pd.testing.assert_frame_equal(
        first.reset_index(drop=True), frame.reset_index(drop=True), check_like=True
    )


def test_latency_columns_survive_the_round_trip(tmp_path):
    frame = make_manufactured_plan_outcomes(n_events=12, seed=4, timing_repeats=1)
    path = tmp_path / "manufactured_benchmark.arrow"
    save_manufactured_benchmark(frame, path, n_events=12, seed=4)

    loaded = load_manufactured_benchmark(path)

    assert "cold_latency_s" in loaded.columns
    assert (loaded["cold_latency_s"] > 0).all()
    pd.testing.assert_series_equal(
        loaded["cold_latency_s"].reset_index(drop=True),
        frame["cold_latency_s"].reset_index(drop=True),
    )


def test_parquet_extension_round_trips_too(tmp_path):
    frame = make_manufactured_plan_outcomes(n_events=12, seed=5, timing_repeats=1)
    path = tmp_path / "manufactured_benchmark.parquet"
    save_manufactured_benchmark(frame, path, n_events=12, seed=5)

    loaded = load_manufactured_benchmark(path)
    pd.testing.assert_frame_equal(
        loaded.reset_index(drop=True), frame.reset_index(drop=True), check_like=True
    )


def test_save_writes_a_manifest_with_n_events_seed_and_generator_version(tmp_path):
    frame = make_manufactured_plan_outcomes(n_events=12, seed=6, timing_repeats=1)
    path = tmp_path / "manufactured_benchmark.arrow"
    save_manufactured_benchmark(frame, path, n_events=12, seed=6)

    manifest = load_manufactured_benchmark_manifest(path)
    assert manifest["n_events"] == 12
    assert manifest["seed"] == 6
    assert manifest["n_rows"] == len(frame)
    assert manifest["generator_version"] == generator_version()

    manifest_path = tmp_path / "manufactured_benchmark.arrow.manifest.json"
    json.loads(manifest_path.read_text())  # must be valid, human-readable JSON


def test_load_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="no manufactured benchmark"):
        load_manufactured_benchmark(tmp_path / "does-not-exist.arrow")


def test_load_rejects_a_missing_digest_sidecar(tmp_path):
    frame = make_manufactured_plan_outcomes(n_events=12, seed=7, timing_repeats=1)
    path = tmp_path / "manufactured_benchmark.arrow"
    save_manufactured_benchmark(frame, path, n_events=12, seed=7)
    (tmp_path / "manufactured_benchmark.arrow.sha256").unlink()

    with pytest.raises(FileNotFoundError, match="digest sidecar"):
        load_manufactured_benchmark(path)


def test_load_rejects_a_missing_manifest_sidecar(tmp_path):
    frame = make_manufactured_plan_outcomes(n_events=12, seed=8, timing_repeats=1)
    path = tmp_path / "manufactured_benchmark.arrow"
    save_manufactured_benchmark(frame, path, n_events=12, seed=8)
    (tmp_path / "manufactured_benchmark.arrow.manifest.json").unlink()

    with pytest.raises(FileNotFoundError, match="manifest sidecar"):
        load_manufactured_benchmark(path)


def test_load_rejects_a_corrupted_file_via_digest_mismatch(tmp_path):
    frame = make_manufactured_plan_outcomes(n_events=12, seed=9, timing_repeats=1)
    path = tmp_path / "manufactured_benchmark.arrow"
    save_manufactured_benchmark(frame, path, n_events=12, seed=9)

    with open(path, "r+b") as handle:
        handle.seek(0)
        handle.write(b"\x00\x00\x00\x00")

    with pytest.raises(ValueError, match="digest mismatch"):
        load_manufactured_benchmark(path)


def test_generator_version_is_stable_and_short():
    first = generator_version()
    second = generator_version()
    assert first == second
    assert isinstance(first, str)
    assert len(first) == 16
