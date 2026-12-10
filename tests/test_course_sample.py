"""Tests for terraroute-course-sample (terraroute.course_sample).

Builds a sample against a tiny synthetic stand-in ``runs/``-shaped tree, not
the real repository's ``runs/`` directory -- these tests must pass on a
clean checkout with no Tier B data ever fetched. The Tier A leg genuinely
regenerates the manufactured benchmark (that part of the module has no
``runs/`` dependency at all), at the minimum viable event count
(``make_manufactured_plan_outcomes`` requires at least twelve).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from terraroute import course_sample

_TIER_B_PRODUCTS = ("mrms", "imerg")
_TIER_B_FILES = (
    "manifest.json",
    "labels.arrow",
    "event_index.json",
    "split_assignments.csv",
)
# The pre-validation-carve backup is date-stamped and located by glob
# (course_sample.py's _FROZEN_BACKUP_GLOB), not a fixed name -- the fake
# source tree below uses the real 2026-08-28 estate's name for realism, but
# any name matching the glob would exercise the same code path.
_FROZEN_BACKUP_FILE = "split_assignments.frozen-2026-08-28.csv"
_RESULT_SOURCES = (
    "test-open-2026-09-03-corrected/corrected_report.json",
    "test-open-2026-09-03-corrected/corrected_pass_disclosure.txt",
    "test-open-2026-09-03-corrected/frozen_summary.json",
    "test-open-2026-09-03/test_open_report.json",
    "test-open-2026-09-03-second-look/second_look_report.json",
    "threshold-selection-2026-09-02/threshold_sensitivity_validation.json",
    ".test-open-sentinel.json",
)


def _build_fake_source_runs(root: Path) -> Path:
    """A tiny stand-in for a real ``runs/`` tree, with the exact filenames
    ``course_sample.py`` looks for and small placeholder content."""

    tier_b_root = root / "tierb-full-2026-09-02"
    for product in _TIER_B_PRODUCTS:
        product_dir = tier_b_root / product
        product_dir.mkdir(parents=True)
        for filename in _TIER_B_FILES:
            (product_dir / filename).write_text(f"fake {product}/{filename} content\n")
        (product_dir / _FROZEN_BACKUP_FILE).write_text(
            f"fake {product}/{_FROZEN_BACKUP_FILE} content\n"
        )

    for rel_src in _RESULT_SOURCES:
        path = root / rel_src
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fake {rel_src} content\n")

    return root


def test_build_course_sample_from_tiny_stand_ins(tmp_path: Path) -> None:
    source_runs = _build_fake_source_runs(tmp_path / "fake-runs")
    out_dir = tmp_path / "sample"

    result = course_sample.build_course_sample(
        out_dir,
        tier_a_events=12,
        seed=0,
        source_runs=source_runs,
    )

    assert Path(result["out_dir"]) == out_dir
    assert out_dir.is_dir()
    assert result["total_bytes"] > 0
    assert result["total_bytes"] < 15 * 1024 * 1024

    # Tier A: regenerated, not copied.
    assert (out_dir / "tier_a" / "manufactured_benchmark.arrow").is_file()
    assert (out_dir / "tier_a" / "manufactured_benchmark.arrow.sha256").is_file()
    assert (out_dir / "tier_a" / "manufactured_benchmark.arrow.manifest.json").is_file()

    # Tier B: file-for-file copies, no pairs/.
    for product in _TIER_B_PRODUCTS:
        product_dir = out_dir / "tier_b" / product
        for filename in _TIER_B_FILES:
            copied = product_dir / filename
            assert copied.is_file()
            assert copied.read_text() == f"fake {product}/{filename} content\n"
        # The frozen-split backup is copied under its actual (glob-matched)
        # filename, not a name course_sample.py hard-requires.
        frozen_copy = product_dir / _FROZEN_BACKUP_FILE
        assert frozen_copy.is_file()
        assert frozen_copy.read_text() == f"fake {product}/{_FROZEN_BACKUP_FILE} content\n"
        assert not (product_dir / "pairs").exists()

    # results/: flattened, explicit destination names.
    results_dir = out_dir / "results"
    for name in (
        "corrected_report.json",
        "corrected_pass_disclosure.txt",
        "frozen_summary.json",
        "test_open_report.json",
        "second_look_report.json",
        "threshold_sensitivity_validation.json",
        ".test-open-sentinel.json",
    ):
        assert (results_dir / name).is_file()

    assert (out_dir / "README.md").is_file()
    readme_text = (out_dir / "README.md").read_text()
    assert "include_test=True" in readme_text
    assert "pairs/*.nc" in readme_text
    assert "TierBSweepWriter" in readme_text

    assert (out_dir / "MANIFEST.json").is_file()


def test_manifest_hashes_verify(tmp_path: Path) -> None:
    source_runs = _build_fake_source_runs(tmp_path / "fake-runs")
    out_dir = tmp_path / "sample"

    course_sample.build_course_sample(out_dir, tier_a_events=12, seed=0, source_runs=source_runs)

    problems = course_sample.verify_manifest(out_dir)
    assert problems == []

    manifest = json.loads((out_dir / "MANIFEST.json").read_text())
    assert manifest["seed"] == 0
    assert manifest["tier_a_events"] == 12
    assert manifest["source_runs"] == str(source_runs)
    assert "generating_command" in manifest
    # total_bytes covers every file MANIFEST.json itself records -- which
    # cannot include MANIFEST.json's own not-yet-written bytes (chicken and
    # egg), so it is exactly the on-disk size minus that one file.
    manifest_file_bytes = (out_dir / "MANIFEST.json").stat().st_size
    assert manifest["total_bytes"] == course_sample.sample_size_bytes(out_dir) - manifest_file_bytes

    manifest_paths = {entry["path"] for entry in manifest["files"]}
    assert "README.md" in manifest_paths
    assert "tier_a/manufactured_benchmark.arrow" in manifest_paths
    assert "tier_b/mrms/labels.arrow" in manifest_paths
    assert "results/corrected_report.json" in manifest_paths
    # Every file on disk (other than MANIFEST.json itself) is recorded.
    on_disk = {
        str(p.relative_to(out_dir))
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != "MANIFEST.json"
    }
    assert on_disk == manifest_paths


def test_manifest_detects_tampering(tmp_path: Path) -> None:
    source_runs = _build_fake_source_runs(tmp_path / "fake-runs")
    out_dir = tmp_path / "sample"
    course_sample.build_course_sample(out_dir, tier_a_events=12, seed=0, source_runs=source_runs)

    (out_dir / "tier_b" / "mrms" / "labels.arrow").write_text("tampered\n")

    problems = course_sample.verify_manifest(out_dir)
    assert any("tier_b/mrms/labels.arrow" in problem for problem in problems)


def test_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    source_runs = _build_fake_source_runs(tmp_path / "fake-runs")
    out_dir = tmp_path / "sample"
    course_sample.build_course_sample(out_dir, tier_a_events=12, seed=0, source_runs=source_runs)

    with pytest.raises(FileExistsError):
        course_sample.build_course_sample(
            out_dir, tier_a_events=12, seed=0, source_runs=source_runs
        )


def test_force_rebuilds_an_existing_sample(tmp_path: Path) -> None:
    source_runs = _build_fake_source_runs(tmp_path / "fake-runs")
    out_dir = tmp_path / "sample"
    course_sample.build_course_sample(out_dir, tier_a_events=12, seed=0, source_runs=source_runs)
    (out_dir / "stray-file.txt").write_text("should not survive a forced rebuild\n")

    course_sample.build_course_sample(
        out_dir, tier_a_events=12, seed=0, source_runs=source_runs, force=True
    )

    assert not (out_dir / "stray-file.txt").exists()
    assert course_sample.verify_manifest(out_dir) == []


def test_missing_source_file_raises(tmp_path: Path) -> None:
    source_runs = _build_fake_source_runs(tmp_path / "fake-runs")
    (source_runs / "tierb-full-2026-09-02" / "mrms" / "labels.arrow").unlink()
    out_dir = tmp_path / "sample"

    with pytest.raises(FileNotFoundError):
        course_sample.build_course_sample(
            out_dir, tier_a_events=12, seed=0, source_runs=source_runs
        )
    assert not out_dir.exists()


def test_missing_frozen_backup_raises(tmp_path: Path) -> None:
    # No file matching split_assignments.frozen-*.csv exists for mrms.
    source_runs = _build_fake_source_runs(tmp_path / "fake-runs")
    (source_runs / "tierb-full-2026-09-02" / "mrms" / _FROZEN_BACKUP_FILE).unlink()
    out_dir = tmp_path / "sample"

    with pytest.raises(FileNotFoundError, match="frozen split backup"):
        course_sample.build_course_sample(
            out_dir, tier_a_events=12, seed=0, source_runs=source_runs
        )
    assert not out_dir.exists()


def test_frozen_backup_is_located_by_glob_under_its_actual_name(tmp_path: Path) -> None:
    # A later run's backup, date-stamped differently from the 2026-08-28
    # estate, must still be found and copied under its own real filename.
    source_runs = _build_fake_source_runs(tmp_path / "fake-runs")
    for product in _TIER_B_PRODUCTS:
        product_dir = source_runs / "tierb-full-2026-09-02" / product
        (product_dir / _FROZEN_BACKUP_FILE).unlink()
        (product_dir / "split_assignments.frozen-2026-09-05.csv").write_text(
            f"fake {product} later backup content\n"
        )
    out_dir = tmp_path / "sample"

    course_sample.build_course_sample(out_dir, tier_a_events=12, seed=0, source_runs=source_runs)

    for product in _TIER_B_PRODUCTS:
        copied = out_dir / "tier_b" / product / "split_assignments.frozen-2026-09-05.csv"
        assert copied.is_file()
        assert copied.read_text() == f"fake {product} later backup content\n"
        # The old, differently-dated name must not appear in the sample.
        assert not (out_dir / "tier_b" / product / _FROZEN_BACKUP_FILE).exists()

    manifest = json.loads((out_dir / "MANIFEST.json").read_text())
    manifest_paths = {entry["path"] for entry in manifest["files"]}
    assert "tier_b/mrms/split_assignments.frozen-2026-09-05.csv" in manifest_paths
    assert course_sample.verify_manifest(out_dir) == []


def test_course_sample_paths_helper(tmp_path: Path) -> None:
    source_runs = _build_fake_source_runs(tmp_path / "fake-runs")
    out_dir = tmp_path / "sample"
    course_sample.build_course_sample(out_dir, tier_a_events=12, seed=0, source_runs=source_runs)

    paths = course_sample.course_sample_paths(out_dir)
    assert paths["root"] == out_dir
    assert paths["manifest"] == out_dir / "MANIFEST.json"
    assert paths["readme"] == out_dir / "README.md"
    assert paths["tier_a_benchmark"].is_file()
    assert paths["tier_b_mrms_dir"] == out_dir / "tier_b" / "mrms"
    assert paths["tier_b_mrms_labels_arrow"].is_file()
    assert paths["tier_b_imerg_labels_arrow"].is_file()
    # Discovered by glob (its filename is date-stamped, not fixed).
    frozen_key = f"tier_b_mrms_{_FROZEN_BACKUP_FILE.replace('.', '_').replace('-', '_')}"
    assert paths[frozen_key].is_file()
    assert paths["results_dir"] == out_dir / "results"
    assert paths["results_corrected_report_json"].is_file()


def test_cli_help() -> None:
    from terraroute.cli import terraroute_course_sample_main

    with pytest.raises(SystemExit) as excinfo:
        terraroute_course_sample_main(["--help"])
    assert excinfo.value.code == 0
