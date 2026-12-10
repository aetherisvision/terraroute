# TerraRoute course sample

A small, self-contained sample of the real TerraRoute estate, built so every
notebook and command in this repository can run against *something real*
without a NASA Earthdata token or the ~3.5 GB Tier B download. Built by
`terraroute-course-sample` (`terraroute.course_sample`).

Generated: 2026-09-03T21:08:07.901272+00:00
Source runs root: `runs`
Tier A events: 2500  Seed: 0
Total size (excluding this README.md and MANIFEST.json themselves, both
negligible): 5048053 bytes (4.81 MB).
See `MANIFEST.json`'s own `total_bytes` for the figure that also includes
this README.md -- it still excludes MANIFEST.json itself, since that file's
own byte count cannot be known before it is written.

## What is in here

### `tier_a/manufactured_benchmark.arrow`

The Tier A manufactured benchmark, **regenerated fresh** (not copied) from
`terraroute.manufactured.make_manufactured_plan_outcomes`,
at `n_events=2500`, `seed=0`, via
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

### `tier_b/{mrms,imerg}/`

Real MRMS and IMERG product exports, copied file-for-file from
`runs/tierb-full-2026-09-02/{mrms,imerg}/`:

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
synthetic field instead: it produces the same schema-0.5
pair/label/manifest layout from a
synthetic field, not a real product, so it is a stand-in for structure and
code-path exercise, never a substitute for a real number.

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
`.iter_pairs()` against `tier_b/{mrms,imerg}/pairs/`, which does not
exist here), and reopening the test set (must never be done again,
sample or not).

**Cannot:** reproduce `cold_latency_s` bit-for-bit (wall-clock, by design),
or provide the real paired fields for visualization or CNN input -- build
a small synthetic export with `TierBSweepWriter` for that, understanding
its fields are synthetic, not real MRMS/IMERG observations.
