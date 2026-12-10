"""A small, course-safe sample of the real estate, for graders (M5).

The real reproduction path (``README.md``'s "Reproducing everything"
section) needs a NASA Earthdata token and a ~3.5 GB one-time download for
Tier B, plus running the full manufactured/model/evaluation pipeline for
Tier A. A grader running every notebook and command against this repository
should not have to pay either cost. This module builds a self-contained
sample, well under 15 MB, that lets every notebook and command run without
either dependency:

- **Tier A**: the manufactured benchmark is not copied from a frozen file --
  it is *regenerated fresh*, from the same generator
  (``terraroute.manufactured.make_manufactured_plan_outcomes``) every real
  run used, at the caller's seed. Regeneration reproduces every column
  except ``cold_latency_s`` bit-for-bit (see ``benchmark_store.py``'s own
  docstring), and `joint_pass` wherever a remeasured latency crosses the
  latency budget: that one column is wall-clock, remeasured on whatever
  machine runs this command, and the sample's manifest says so explicitly
  so a grader does not mistake it for a frozen number.
- **Tier B**: real product manifests/labels/splits are copied from
  ``<source_runs>/tierb-full-2026-09-02/{mrms,imerg}/`` -- but never the
  ``pairs/*.nc`` pair files (the multi-megabyte netCDF store per config,
  which is most of the real estate's 67 MB), and never by reading a single
  row out of ``labels.arrow`` for any computation: every Tier B file here is
  a byte-for-byte file copy, not a re-derived value, so nothing this module
  does can accidentally compute over the frozen test split it is copying.
- **results/**: copies of the real, already-computed M3/M4 report JSON
  files, so a notebook can display the actual reported numbers without
  rerunning threshold selection or (never to be rerun) the test-open gate.

Every file this module writes is recorded in ``MANIFEST.json`` with its
sha256 and byte size, so a grader (or a later run of this same module) can
verify the sample was not silently altered after being built.

Rubric element: Infrastructure.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from terraroute.benchmark_store import save_manufactured_benchmark
from terraroute.manufactured import make_manufactured_plan_outcomes

# Relative to --source-runs.
_TIER_B_SOURCE_DIR = "tierb-full-2026-09-02"
_TIER_B_PRODUCTS = ("mrms", "imerg")
_TIER_B_FILES = (
    "manifest.json",
    "labels.arrow",
    "event_index.json",
    "split_assignments.csv",
)
# The pre-validation-carve backup is date-stamped by whichever run produced
# it (data/products/full_scale.py::_frozen_backup_name) -- not a fixed name
# -- so it is located by glob rather than listed in _TIER_B_FILES above.
_FROZEN_BACKUP_GLOB = "split_assignments.frozen-*.csv"

# (relative source path under --source-runs, relative destination path under
# results/) -- explicit pairs, not a directory copy, since only some files
# in each source directory belong in the sample.
_RESULT_FILES: tuple[tuple[str, str], ...] = (
    ("test-open-2026-09-03-corrected/corrected_report.json", "corrected_report.json"),
    (
        "test-open-2026-09-03-corrected/corrected_pass_disclosure.txt",
        "corrected_pass_disclosure.txt",
    ),
    ("test-open-2026-09-03-corrected/frozen_summary.json", "frozen_summary.json"),
    ("test-open-2026-09-03/test_open_report.json", "test_open_report.json"),
    (
        "test-open-2026-09-03-second-look/second_look_report.json",
        "second_look_report.json",
    ),
    (
        "threshold-selection-2026-09-02/threshold_sensitivity_validation.json",
        "threshold_sensitivity_validation.json",
    ),
    (".test-open-sentinel.json", ".test-open-sentinel.json"),
)

_TIER_A_DIRNAME = "tier_a"
_TIER_B_DIRNAME = "tier_b"
_RESULTS_DIRNAME = "results"
_MANIFEST_NAME = "MANIFEST.json"
_README_NAME = "README.md"
_BENCHMARK_NAME = "manufactured_benchmark.arrow"


@dataclass(frozen=True)
class _FileRecord:
    relative_path: str
    sha256: str
    bytes: int
    source: str


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_file(root: Path, path: Path, source: str) -> _FileRecord:
    return _FileRecord(
        relative_path=str(path.relative_to(root)),
        sha256=_sha256_of(path),
        bytes=path.stat().st_size,
        source=source,
    )


def _copy_tracked(
    src: Path, dst: Path, root: Path, source_label: str, records: list[_FileRecord]
) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"course sample source file is missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    records.append(_record_file(root, dst, source_label))


def _build_tier_a(
    staging: Path, *, tier_a_events: int, seed: int, records: list[_FileRecord]
) -> None:
    outcomes = make_manufactured_plan_outcomes(n_events=tier_a_events, seed=seed)
    benchmark_path = staging / _TIER_A_DIRNAME / _BENCHMARK_NAME
    save_manufactured_benchmark(outcomes, benchmark_path, n_events=tier_a_events, seed=seed)
    source = (
        f"regenerated fresh via terraroute.manufactured."
        f"make_manufactured_plan_outcomes(n_events={tier_a_events}, seed={seed}) -- "
        "every column reproduces bit-for-bit except cold_latency_s, which is "
        "wall-clock and remeasured on whichever machine builds the sample, and "
        "joint_pass wherever a remeasured latency crosses the latency budget "
        "(see benchmark_store.py's own docstring)"
    )
    sidecar_paths = (
        benchmark_path,
        benchmark_path.with_name(benchmark_path.name + ".sha256"),
        benchmark_path.with_name(benchmark_path.name + ".manifest.json"),
    )
    for path in sidecar_paths:
        records.append(_record_file(staging, path, source))


def _build_tier_b(staging: Path, *, source_runs: Path, records: list[_FileRecord]) -> None:
    tier_b_source_root = source_runs / _TIER_B_SOURCE_DIR
    for product in _TIER_B_PRODUCTS:
        product_src_dir = tier_b_source_root / product
        for filename in _TIER_B_FILES:
            src = product_src_dir / filename
            dst = staging / _TIER_B_DIRNAME / product / filename
            _copy_tracked(src, dst, staging, str(src), records)

        # Copy every frozen-split backup present, keyed by its actual
        # filename (not a fixed date) -- see _FROZEN_BACKUP_GLOB above.
        frozen_backups = sorted(product_src_dir.glob(_FROZEN_BACKUP_GLOB))
        if not frozen_backups:
            raise FileNotFoundError(
                "course sample source is missing a frozen split backup "
                f"matching {_FROZEN_BACKUP_GLOB!r} under {product_src_dir}"
            )
        for src in frozen_backups:
            dst = staging / _TIER_B_DIRNAME / product / src.name
            _copy_tracked(src, dst, staging, str(src), records)


def _build_results(staging: Path, *, source_runs: Path, records: list[_FileRecord]) -> None:
    for rel_src, rel_dst in _RESULT_FILES:
        src = source_runs / rel_src
        dst = staging / _RESULTS_DIRNAME / rel_dst
        _copy_tracked(src, dst, staging, str(src), records)


_README_TEMPLATE = """\
# TerraRoute course sample

A small, self-contained sample of the real TerraRoute estate, built so every
notebook and command in this repository can run against *something real*
without a NASA Earthdata token or the ~3.5 GB Tier B download. Built by
`terraroute-course-sample` (`terraroute.course_sample`).

Generated: {generated_at}
Source runs root: `{source_runs}`
Tier A events: {tier_a_events}  Seed: {seed}
Total size (excluding this README.md and MANIFEST.json themselves, both
negligible): {total_bytes} bytes ({total_mb:.2f} MB).
See `MANIFEST.json`'s own `total_bytes` for the figure that also includes
this README.md -- it still excludes MANIFEST.json itself, since that file's
own byte count cannot be known before it is written.

## What is in here

### `tier_a/manufactured_benchmark.arrow`

The Tier A manufactured benchmark, **regenerated fresh** (not copied) from
`terraroute.manufactured.make_manufactured_plan_outcomes`,
at `n_events={tier_a_events}`, `seed={seed}`, via
`terraroute.benchmark_store.save_manufactured_benchmark`.
Every column reproduces the same values a real run at this seed and event
count would produce, **except `cold_latency_s`**: that column is measured
wall-clock (`perf_counter()` around each candidate operator), so it differs
run to run, machine to machine, even at a fixed seed. Do not treat this
sample's `cold_latency_s` values as reproducing any reported number; every
other column, including every accuracy/bias/conservation/spectrum metric, is
exactly reproducible from the seed, **and `joint_pass` wherever a
remeasured latency crosses the latency budget** (`joint_pass` is derived
from `cold_latency_s` against `FROZEN.tier_a_budgets.latency_s`, so it can
flip between runs precisely when a remeasured latency lands on the other
side of that budget).

`tier_a/manufactured_benchmark.arrow.sha256` and
`tier_a/manufactured_benchmark.arrow.manifest.json` are the same digest and
manifest sidecars `save_manufactured_benchmark` always writes; load the
frame with `terraroute.benchmark_store.load_manufactured_benchmark`.

### `tier_b/{{mrms,imerg}}/`

Real MRMS and IMERG product exports, copied file-for-file from
`{source_runs}/{tier_b_source_dir}/{{mrms,imerg}}/`:

- `manifest.json` -- the export's `SweepManifest` (schema version,
  provenance, config/method/row counts).
- `labels.arrow` -- the full real measured-label table (35 columns per
  row: accuracy/bias/conservation/runtime/features, one row per
  config_id x method). Load with `terraroute.data.contract.read_labels`
  or `SweepExportReader(export_dir).labels`.
- `event_index.json` -- the `config_id -> product/region/event_timestamp/
  geometry` sidecar `TierBSweepWriter` writes, needed to derive family keys
  (`terraroute.data.family_split.tierb_family_key`).
- `split_assignments.csv` -- the frozen train/calibration/validation/test
  split (whole-family, `data/family_split.py`).
- `split_assignments.frozen-2026-08-28.csv` -- the pre-validation-carve
  backup of that same split, written by `terraroute-freeze-validation`
  before it moved any family from `train` to `validation`.

**What is deliberately NOT here: `pairs/*.nc`.** The per-config paired
netCDF store (coarse/baseline/fine_truth/mask fields with CF bounds) is most
of the real estate's size and is not needed for anything this sample
supports -- `labels.arrow` already carries every measured feature and
metric a routing model reads. Because `pairs/` is absent, open these
directories with the explicit opt-in
`load_tierb_estate(path, require_pairs=False)` (or
`SweepExportReader(path, require_pairs=False)`); the default reader is
fail-closed on a missing pair store by design. A notebook that needs to
*see* an actual paired field (for example, the CNN rung's source-image
input) should build one locally with
`terraroute.data.products.common.TierBSweepWriter` from a small
synthetic field instead: it produces the same pair/label/manifest layout
at the writer's current schema (0.6, where the committed sample is 0.5)
from a synthetic field, not a real product, so it is a stand-in for
structure and code-path exercise, never a substitute for a real number.

**Test rows are in `labels.arrow`, but only reachable on purpose.**
`labels.arrow` is a full, unfiltered copy -- it contains every split's rows,
`"test"` included, because this module never reads a single row out of it
(only copies bytes and hashes them). The loader every rung actually uses,
`terraroute.tierb_data.load_tierb_estate`, defaults to
`include_test=False` and drops `"test"`-split rows before returning a
frame; you only see them if you explicitly pass `include_test=True`. Do the
same in any notebook code you write against this sample: never filter,
group, or score by `split == "test"` without passing that flag on purpose,
exactly as the real repository's own doctrine requires.

### `results/`

Copies of the real, already-computed M3/M4 report files -- nothing here is
regenerated or rescored, only copied:

- `test_open_report.json` -- the first (and only) real test-open pass
  (`runs/test-open-2026-09-03/`).
- `second_look_report.json` -- the disclosed second look over the same
  frozen test rows (Tier A whole-family holdout + Tier B H1 only).
- `corrected_report.json`, `corrected_pass_disclosure.txt`,
  `frozen_summary.json` -- the disclosed corrected pass
  (`runs/test-open-2026-09-03-corrected/`) and its disclosure text and
  frozen-thresholds snapshot.
- `threshold_sensitivity_validation.json` -- the H4 probability-threshold
  sensitivity table `terraroute-select-threshold` printed and wrote on
  Tier A validation.
- `.test-open-sentinel.json` -- the open-once sentinel recording every real
  pass over the frozen test set (first pass, second look, corrected pass).

These are read-only historical artifacts. The test set itself was opened
exactly once, by Marston, and must never be reopened -- this sample exists
so a grader can see what that one real opening reported, not to enable
another one.

### `MANIFEST.json`

Every file in this sample, with its sha256 digest, byte size, the command
that generated the sample, and (for copied files) the exact source path it
came from. Regenerating the sample at the same seed and event count
reproduces every file's digest except the Tier A benchmark's
`cold_latency_s` column and anything derived from it (including
`joint_pass` wherever a remeasured latency crosses the latency budget), and
except `README.md` itself, which never reproduces bit-for-bit: it embeds
`generated_at` and the run's byte totals, both of which differ every time
this module runs.

## What this sample can and cannot reproduce

**Can:** every code path that reads a manifest, a labels frame, a split
assignment file, or a results JSON -- which is every notebook cell and CLI
command in this repository except three: fetching Tier B from the real
archives (`terraroute-pilot` / `terraroute-fetch-full-scale`), loading a
real paired netCDF field (`SweepExportReader.load_pair` /
`.iter_pairs()` against `tier_b/{{mrms,imerg}}/pairs/`, which does not
exist here), and reopening the test set (must never be done again,
sample or not).

**Cannot:** reproduce `cold_latency_s` bit-for-bit (wall-clock, by design),
or provide the real paired fields for visualization or CNN input -- build
a small synthetic export with `TierBSweepWriter` for that, understanding
its fields are synthetic, not real MRMS/IMERG observations.
"""


def build_course_sample(
    out_dir: str | Path,
    *,
    tier_a_events: int = 2500,
    seed: int = 0,
    source_runs: str | Path = "runs",
    force: bool = False,
    generating_command: str | None = None,
) -> dict:
    """Build the course-safe sample described in this module's docstring.

    Writes to a private staging directory and publishes it with one
    ``os.replace``, matching ``TierBSweepWriter.write``'s own
    build-then-publish convention -- a failure partway through never
    leaves a plausible-looking partial sample at ``out_dir``.

    ``out_dir`` must not already exist unless ``force=True``, in which case
    any existing directory at ``out_dir`` is removed first.
    """

    out_path = Path(out_dir)
    if out_path.exists() and not force:
        raise FileExistsError(
            f"refusing to overwrite an existing course sample at {out_path} "
            "(pass force=True / --force to rebuild it)"
        )
    # Deliberately not removed here: the old sample must survive if staging
    # the new one fails partway through. It is removed only immediately
    # before the atomic os.replace below, once the new sample is fully
    # built and known-good.

    source_runs_path = Path(source_runs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_path.name}.", dir=out_path.parent))
    try:
        records: list[_FileRecord] = []
        _build_tier_a(staging, tier_a_events=tier_a_events, seed=seed, records=records)
        _build_tier_b(staging, source_runs=source_runs_path, records=records)
        _build_results(staging, source_runs=source_runs_path, records=records)

        generated_at = datetime.now(UTC).isoformat()
        total_bytes = sum(r.bytes for r in records)

        readme = _README_TEMPLATE.format(
            generated_at=generated_at,
            source_runs=str(source_runs_path),
            tier_a_events=tier_a_events,
            seed=seed,
            total_bytes=total_bytes,
            total_mb=total_bytes / (1024 * 1024),
            tier_b_source_dir=_TIER_B_SOURCE_DIR,
        )
        (staging / _README_NAME).write_text(readme)
        records.append(_record_file(staging, staging / _README_NAME, "generated by this module"))

        command = generating_command or (
            f"terraroute-course-sample --out-dir {out_path} --tier-a-events "
            f"{tier_a_events} --seed {seed} --source-runs {source_runs_path}"
        )
        total_bytes = sum(r.bytes for r in records)
        manifest = {
            "generated_at": generated_at,
            "generating_command": command,
            "seed": seed,
            "tier_a_events": tier_a_events,
            "source_runs": str(source_runs_path),
            "files": [
                {
                    "path": r.relative_path,
                    "sha256": r.sha256,
                    "bytes": r.bytes,
                    "source": r.source,
                }
                for r in sorted(records, key=lambda r: r.relative_path)
            ],
            "total_bytes": total_bytes,
        }
        (staging / _MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))

        # mkdtemp creates 0700; a published sample should be as readable as
        # any other output directory in this repository (e.g. a
        # TierBSweepWriter export), not locked to the building user only.
        os.chmod(staging, 0o755)

        # The new sample is fully built and verified-by-construction at this
        # point -- only now is it safe to remove whatever force=True is
        # replacing, immediately before the atomic publish.
        if out_path.exists():
            shutil.rmtree(out_path)
        os.replace(staging, out_path)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    total_bytes_on_disk = sum(f.stat().st_size for f in out_path.rglob("*") if f.is_file())
    return {
        "out_dir": str(out_path),
        "total_bytes": total_bytes_on_disk,
        "n_files": sum(1 for _ in out_path.rglob("*") if _.is_file()),
        "manifest_path": str(out_path / _MANIFEST_NAME),
        "readme_path": str(out_path / _README_NAME),
    }


def course_sample_paths(root: str | Path) -> dict[str, Path]:
    """Return a ``dict`` of well-known paths inside a built course sample.

    A thin, dependency-free lookup so a notebook can find things by name
    (``course_sample_paths("data/course_sample")["tier_b_mrms_labels"]``)
    instead of re-deriving this module's directory layout.
    """

    root = Path(root)
    tier_a = root / _TIER_A_DIRNAME
    tier_b = root / _TIER_B_DIRNAME
    results = root / _RESULTS_DIRNAME

    paths: dict[str, Path] = {
        "root": root,
        "manifest": root / _MANIFEST_NAME,
        "readme": root / _README_NAME,
        "tier_a_dir": tier_a,
        "tier_a_benchmark": tier_a / _BENCHMARK_NAME,
        "tier_a_benchmark_sha256": tier_a / f"{_BENCHMARK_NAME}.sha256",
        "tier_a_benchmark_manifest": tier_a / f"{_BENCHMARK_NAME}.manifest.json",
        "tier_b_dir": tier_b,
        "results_dir": results,
    }
    for product in _TIER_B_PRODUCTS:
        product_dir = tier_b / product
        paths[f"tier_b_{product}_dir"] = product_dir
        for filename in _TIER_B_FILES:
            key = f"tier_b_{product}_{filename.replace('.', '_').replace('-', '_')}"
            paths[key] = product_dir / filename
        # The frozen-split backup is date-stamped, not a fixed name (see
        # _FROZEN_BACKUP_GLOB), so its path key is discovered by glob rather
        # than looked up in _TIER_B_FILES; a not-yet-built sample simply
        # yields no such key.
        for frozen_backup in sorted(product_dir.glob(_FROZEN_BACKUP_GLOB)):
            key = f"tier_b_{product}_{frozen_backup.name.replace('.', '_').replace('-', '_')}"
            paths[key] = frozen_backup
    for _rel_src, rel_dst in _RESULT_FILES:
        key = "results_" + Path(rel_dst).name.replace(".", "_").replace("-", "_")
        paths[key] = results / rel_dst
    return paths


def sample_size_bytes(root: str | Path) -> int:
    """Total on-disk size, in bytes, of a built course sample."""
    root = Path(root)
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())


def verify_manifest(root: str | Path) -> list[str]:
    """Return a list of problems (empty if clean): missing files or hash mismatches."""

    root = Path(root)
    manifest_path = root / _MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text())
    problems: list[str] = []
    for entry in manifest["files"]:
        path = root / entry["path"]
        if not path.is_file():
            problems.append(f"missing file recorded in manifest: {entry['path']}")
            continue
        actual_bytes = path.stat().st_size
        if actual_bytes != entry["bytes"]:
            problems.append(
                f"{entry['path']}: manifest says {entry['bytes']} bytes, actual {actual_bytes}"
            )
        actual_sha256 = _sha256_of(path)
        if actual_sha256 != entry["sha256"]:
            problems.append(
                f"{entry['path']}: manifest sha256 {entry['sha256']} does not match "
                f"actual {actual_sha256}"
            )
    return problems


__all__ = [
    "build_course_sample",
    "course_sample_paths",
    "sample_size_bytes",
    "verify_manifest",
]
