# Tier B ingestion design — GPM IMERG + NOAA MRMS

**Status:** implemented 2026-08-24 (`data/products/`, Fable GO-WITH-FIXES,
all fixes merged). Claude-authored design; Codex implementation. **GOES
update (2026-08-25): real-radiance GOES is deferred and decomposed** — og
scoping found its exporter structurally cannot represent real-field truth
(seed-regenerated digest validation) and no exact curvilinear→rectilinear
reference operator exists outside og's core geometry; Tier B products are
IMERG + MRMS, GOES's geometry science comes from og's existing
analytic-truth curvilinear sweeps, and real-radiance self-reference is og
roadmap work for the publication track. See `docs/ARCHITECTURE.md` §5.

**Pilot driver (2026-08-25, ROADMAP.md M1):** `data/products/pilot.py`,
Fable GO-WITH-FIXES, all four fixes applied. Two facts this section
assumed are now confirmed live, not assumed: the exact GES DISC IMERG URL
template (via public CMR granule search), and MRMS bucket retention
(confirmed 200 OK to at least 730 days old — much deeper than the ~30-day
risk implicitly assumed below). **Correction:** IMERG Final-run production
latency is running ~11 months as of 2026-08-25 (latest published granule:
2025-09-30), not the ~3.5 months assumed in "Fetch mechanics" below — any
future pilot/scale-up date must be re-confirmed against the live archive.
The pilot's two registered windows and pinned events are recorded with
their discovery provenance in `pilot.py`'s module docstring. Offline-tested
(`tests/test_tierb_pilot.py`) against the checked-in fixtures; the actual
live fetch against NASA/NOAA archives is gated on Marston's explicit
go-ahead (downloading real files requires per-action confirmation under
this session's standing safety rules), pending as of 2026-08-25.

## Purpose and scientific frame

Tier B events measure transformation risk on real-product fields. No product
is atmospheric truth. Each row's reference is constructed from the source
product itself by an exact or high-precision operator on a declared target
support, and every Tier B row carries schema-0.5
`reference_provenance = "product-self-reference"` so Tier A and Tier B
statistics can never silently pool (see `data/contract.py`, schema 0.5).

Product selection is by field structure + trustworthy geolocation, never
access convenience:

- **GPM IMERG** (GPM_3IMERGDF.07 daily, 0.1°, global, HDF5/netCDF4 at GES
  DISC): intermittent, nonnegative, heavy-tailed precipitation — the
  proposal's original precipitation case.
- **NOAA MRMS** (MultiSensor_QPE_01H_Pass2, 0.01°, CONUS, gzipped GRIB2 on
  the public `noaa-mrms-pds` bucket): independently-derived radar-mosaic
  QPE; second precipitation lineage (radar vs. satellite merge). Scope
  addition beyond the approved proposal — flagged for Erin.

Both are precipitation accumulations (mm/day, mm/hr) → `semantics =
"extensive"`, following the synthetic writer's `precip_flux` precedent.
Conservation metrics apply.

## The two admissible event geometries

`validate_pair_dataset` requires the destination grid to be an integer
refinement of the source (`ny % nys == 0`, equal factors both axes). Within
that constraint there are exactly two honest Tier B configurations:

### Primary: shifted-grid, same resolution (factor 1) — defect-4-clean

- Source: the product's native cells in window A (e.g. 64×64).
- Destination: same cell count, grid offset by a half cell (declared via
  `lat`/`lon` vs `lat_src`/`lon_src`; the shape check passes at factor 1).
- Reference on destination (`fine_truth`): **exact overlap-weighted average
  of native cells** — each destination cell overlaps 4 native cells with
  analytically known weights. For cell-mean support this operator is exact;
  the reference inherits only the product's own (declared, not claimed-true)
  values.
- Candidates: nearest, bilinear, conservative, executed source→destination
  with the operators in `terraroute/manufactured.py` (they take edge arrays;
  degree edges work unchanged).
- **Conservative coincides with the reference operator by construction** in
  this geometry. Its rows are still written, marked
  `accuracy_discrimination = "vacuous-exact-agreement"` — this is exactly
  what that column exists for; do not exclude the method silently.

No information is destroyed before the measured transformation, so the
measured discrepancy is attributable to the candidate method. This is the
primary Tier B evidence class.

### Secondary: refinement-direction reconstruction — labeled, not hidden

- Source: exact block-average of the native field at integer factor f
  (`block_average` from `data/synthetic.py` — exact aggregation for
  cell-mean support; the aggregation is the declared, provenance-documented
  construction of the source, not a hidden step).
- Destination: the native grid. `fine_truth` = the product's own field.
- Candidates reconstruct source→native. Measured discrepancy = aggregation
  information loss (common floor across methods) + method error. Absolute
  values therefore overstate method-attributable error; method
  *differences* remain meaningful. The adversarial review's defect 4
  applies to this class: rows are honest only as a **reconstruction
  sensitivity layer**, and the manifest `notes` plus this file must say so.
  Report these rows separately from the primary class in any aggregate.

Aggregation-direction events (native→coarser destination) are **not
representable** under the current pair contract shape check. Do not relax
the check as a side effect of ingestion — it is Fable-reviewed contract
code; if aggregation-direction Tier B evidence is later wanted, that is a
deliberate schema-0.6 conversation.

## Module layout

```
src/terra_downscale/data/products/
  __init__.py
  common.py    # window/crop, overlap-average reference, feature computation
               # (reuse correlation_range_km + the gradient/zero_fraction/
               # value_discreteness recipes from data/synthetic.py; factor the
               # inline feature block out of SyntheticSweepWriter rather than
               # duplicating it), TierBSweepWriter (labels + pairs + manifest,
               # schema 0.5, provenance digest over fetch identity)
  imerg.py     # fetch + decode GPM_3IMERGDF.07 (h5py — existing dependency)
  mrms.py      # fetch + decode MultiSensor_QPE_01H_Pass2 (gzip + cfgrib)
```

Fetch mechanics:

- **IMERG:** GES DISC direct HTTPS with bearer auth. Token env var:
  `OG_SOURCE_NASA_EARTHDATA_TOKEN` (already live; it is what omni-gridder's
  SMAP source authenticates with in production today). Missing env var →
  a typed error naming the variable, mirroring og-fetch's AuthRequired
  semantics. The exact URL template is verified against the live archive
  during the pilot, not assumed from memory.
- **MRMS:** anonymous HTTPS GET to
  `https://noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_01H_Pass2_00.00/{YYYYMMDD}/MRMS_MultiSensor_QPE_01H_Pass2_00.00_{YYYYMMDD}-{HHMMSS}.grib2.gz`
  (no boto3/s3fs — plain HTTPS; stdlib gzip).
- Both fetchers take an injected `opener` callable (url → bytes) so tests
  run fully offline with fake bytes; **no live HTTP in any test.** Real
  network happens only in the pilot CLI run. Bounded retries with backoff
  on 5xx/429; no retry on 4xx.
- Downloaded granules cache under a caller-supplied directory keyed by URL
  sha256 (re-runs must not re-download; the pilot and the full generation
  share the cache).

New dependency: **cfgrib (+ eccodes)** for MRMS GRIB2 decode — the one new
runtime dependency this design introduces; pip wheels bundle the eccodes
binary on macOS/Linux (implementation verifies import in its own test
gate). h5py, xarray, numpy, pandas already cover IMERG.

## Event/config definition and holdout metadata

One config = product × spatial window × time × geometry class (primary
shift or secondary reconstruction-at-factor-f). Config IDs:
`tierb-{product}-{region}-{date}-{geometry}`. The labels rows carry real
`lat_min/lat_max/lon_min/lon_max` and time is recorded in the manifest
notes and config id — windows are drawn from a small registered set of
disjoint regions and dates chosen to enable whole-family holdouts (region
family, season, product) downstream; ingestion must never emit two configs
whose windows overlap spatially at the same time.

Masks: product-valid & finite cells only (`mask` var); IMERG/MRMS missing
sentinels decoded to NaN before masking; `nan_bleed_count` and
`unmapped_target_frac` measured, not planted. All label metrics (rmse, mae,
bias, conservation_defect_rel, variance_ratio, runtime_s, peak_mem_mb) are
**measured** by executing the candidate operators — nothing is planted;
timing via median of repeated `perf_counter` runs as in
`manufactured.py._timed_regrid`.

## Scale

- Pilot (first Codex deliverable): 2 regions × 1 date × both geometry
  classes per product ≈ 8 configs/product, run end-to-end through
  `terraroute-validate-sweep` + a contract round-trip test. Report actual
  bytes downloaded, wall time, and output size before any scale-up.
- Full Tier B: 240 events nominal across GOES/IMERG/MRMS (≈80 each;
  Marston may rebalance). Tier B's own power analysis happens after the
  pilot exists — do not assume Tier A's effect sizes transfer.

## Verification gates (every Codex hand-back)

1. `uv run pytest -q` fully green, offline (injected openers only).
2. Pilot output passes `terraroute-validate-sweep` and
   `SweepExportReader` round-trip, manifest `schema_version = "0.5"`, every
   row `reference_provenance = "product-self-reference"`, conservative
   shift-geometry rows marked `vacuous-exact-agreement`.
3. A tiny checked-in fixture (one synthetic-bytes granule per product, a
   few KB) exercises decode→pair→labels in CI — this doubles as the seed of
   the course-safe reproducible sample.
4. Independent Claude re-verification + Fable doctrine review before the
   work is considered done (standing rule).
