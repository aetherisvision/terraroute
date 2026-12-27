# TerraRoute development roadmap

**Canonical sequencing document** (created 2026-08-25 at Marston's
direction). Development follows this file top-down; the session plan and
module notes defer to it. Companions: [ARCHITECTURE.md](ARCHITECTURE.md)
(how the pieces fit), [VERIFICATION_MAP.md](VERIFICATION_MAP.md)
(claim → code → test), `notes/tierb-ingestion-design.md` (Tier B spec).

> **October 2026:** the milestones below are the September study, now the
> development stage. The redesigned study is sequenced in
> [STUDY.md](STUDY.md), module by module through 2026-12-07.

## How this document is used — the working agreement

1. **Follow the roadmap until evidence demands deviation.** A blocker, a
   premise change, or Marston's redirect justifies deviating; every
   deviation is recorded in the change log with its reason. The GOES
   entry is the pattern.
2. **Each increment ends done**: full test suite green, Fable doctrine
   review passed, VERIFICATION_MAP/ARCHITECTURE synced, this file's
   status updated. Small increments; no half-open long-running branches.
3. **Build roles** (standing doctrine): builder agents implement well-specified
   increments in an isolated worktree; orchestrator and review agents design
   contracts, independently re-verify (full diff read + suite), and integrate;
   reviewer gates. Author ≠ gate.
4. 🔒 marks a **Marston-only gate** — never crossed automatically.
5. **Nothing is pushed** and no PR is updated without Marston's explicit
   ask; commits stay local.
6. **Science over convenience**: blockers are dissolved or honestly
   decomposed, never papered over by cutting the science (standing rule
   from the ERA5 rejection and the GOES decomposition).
7. **ATBD currency (Marston, 2026-09-03)**: `docs/ATBD.md` is the
   Algorithm Theoretical Basis Document and is load-bearing. Every change
   that alters an operator, a reference construction, a feature, a
   metric, a budget, an estimator, an uncertainty method, a decision rule,
   or a frozen threshold updates the ATBD in the same commit, with a
   revision-history line. VERIFICATION_MAP maps claims to code and tests;
   the ATBD states the algorithms and their basis.

## Timeline anchor

~14 working weeks from 2026-08-24 (Marston, 2026-08-21) → target
completion early December 2026. W1 = week of Aug 24. Week ranges are
working assumptions with explicit slack (M6), not promises.

## Milestones

| # | Milestone | Weeks | Status |
|---|---|---|---|
| M0 | Foundation: schema 0.5, Tier B ingestion, power analysis, SBS/VBS, verification docs | W1 | ✅ done |
| M1 | Tier B real-data pilot | W1 | ✅ done |
| M2 | Full data estate (Tier A 2,500 + Tier B scaled; og curvilinear deferred to M3) | W1 | ✅ done |
| M3 | Model ladder + policy freeze | W4–6 | ✅ done 2026-09-02 |
| M4 | Evaluation — untouched-test open 🔒 | W7–8 | ✅ done 2026-09-03 (opened once by Marston) |
| M5 | Report + packaging support | W9–12 | code-side complete 2026-09-03 (scaffold removal, course sample, notebooks, report figures); Marston's narrative and instructor push still open |
| M6 | Buffer / stretch | W13–14 | reserved |

### M0 — Foundation ✅ (closed 2026-08-25)

Delivered: schema 0.5 `product-self-reference` with version-gated
validation; `data/products/` (IMERG + MRMS fetch/decode, two-geometry
`TierBSweepWriter`, offline-only tests, reproducible binary fixtures);
simulation-based power analysis (`terraroute-power`; 2,500-event Tier A
design ≈ 97% power); SBS/VBS gap-closed with the coverage-comparability
guard; VERIFICATION_MAP.md + ARCHITECTURE.md. Suite 158 green at
`b4981d0`. GOES deferred + decomposed (ARCHITECTURE.md §5).

### M1 — Tier B real-data pilot ✅ (closed 2026-08-25)

First real granules through the full path: fetch → decode → crop →
events → `TierBSweepWriter` → `terraroute-validate-sweep` + reader
round-trip.

- ✅ Pilot driver built: `src/terraroute/data/products/pilot.py`
  (CLI: `terraroute-pilot`), Fable GO-WITH-FIXES (all four fixes
  applied — shared trimmed field between geometry siblings, injectable
  windows/timestamps/openers, two independent per-product exports,
  correct token-check ordering in the offline test). Offline-tested
  against the checked-in fixtures (`tests/test_tierb_pilot.py`, 6
  tests); full suite 164 green.
- ✅ Live-confirmed, not assumed: the real GES DISC IMERG URL template
  (public CMR granule search) and MRMS bucket retention (≥730 days,
  far deeper than the ~30-day risk that was an open unknown).
  **Correction found in the process:** IMERG Final-run latency is
  running ~11 months as of 2026-08-25 (latest published granule:
  2025-09-30), not the ~3.5 months the design doc assumed.
- ✅ Two pilot windows and events pinned from real, independently
  verified wet observations (public IEM ASOS hourly precipitation for
  KOKC/KMSY) — not guessed dates: MRMS 2025-09-19 08:00Z
  (southern-plains) + 2025-09-25 10:00Z (gulf-coast); IMERG same two
  calendar days at the confirmed URLs.
- ✅ **Live fetch run** (Marston's go-ahead given 2026-08-25): 4 real
  files, ~65.5 MB total (2 MRMS ~474–598 KB anonymous; 2 IMERG ~31.9–33.0
  MB Earthdata-token-gated). Both legs decoded, cropped, written, and
  independently validated. A 4-dimension post-run review workflow
  (decode correctness per product, statistical-feature sanity,
  provenance/holdout correctness — 5 agents, adversarial verify on any
  finding flagged as a likely bug) then audited the real output against
  the actual code, not just the automated validator's pass/fail.
- **Found and fixed one real bug this surfaced:** MRMS real granules
  report `units="unknown"` (a WMO local-use GRIB2 discipline eccodes
  can't resolve — present, not missing, so the code's own fallback never
  fired). Fixed in `data/products/mrms.py`
  (`normalize_mrms_dataarray` now asserts the documented unit
  unconditionally); re-ran the MRMS leg against the warm cache (zero new
  network bytes) and confirmed the real re-export now carries correct
  units. Full details: `docs/VERIFICATION_MAP.md` §7.3. Also recorded
  (not bugs, but load-bearing for later modules): `variogram_range_km`
  is a window-size-clamped lower bound, not a real measurement, for
  IMERG at the pilot's 1°×1° window size — widen IMERG windows before
  M2 trains anything on that column (`docs/VERIFICATION_MAP.md` §8).
- **Exit-gate report** (post-fix, from the real re-exported artifacts):

  | | MRMS | IMERG |
  |---|---|---|
  | Fetched | 474,023 + 597,576 B (2 files) | 33,024,019 + 31,944,085 B (2 files) |
  | Wall time (fetch) | 0.71s + 0.52s | 4.08s + 6.20s |
  | Wall time (decode+crop) | 3.28s + 0.42s | 0.10s + 0.10s |
  | Configs written | 4 (2 regions × 2 geometries) | 4 (2 regions × 2 geometries) |
  | Export size | 1,021,635 B | 120,037 B |
  | Grid shape (shifted) | 100×100 (0.01°) | 10×10 (0.1°) |

  Fields are not degenerate: MRMS zero_fraction 0.45–0.61 (real scattered
  rain), IMERG zero_fraction 0.0 (real gauge-corrected daily accumulation
  over a confirmed-wet window, independently ruled out as a
  quality-flag-field mixup). 🔒 Reviewed by Marston before any scale-up.

### M2 — Full data estate ✅ (closed 2026-08-28)

- ✅ **Tier A regenerated at 2,500 events** (`runs/tierA-2500-seed0/`, via
  `terraroute-mvp --n-events 2500 --seed 0`): 7,500 outcome rows, split
  exactly 1,500/500/500 (60/20/20) via the existing seeded
  `split_by_event`. One exit-gate wording gap found: "all estates pass
  validate-sweep" doesn't literally apply to Tier A's CSV output (that
  validator is built for `SweepExportReader`'s manifest/labels/pairs
  layout) — not blocking, just a gate-wording mismatch to reconcile.
- ✅ **MRMS decode moved off cfgrib** (Marston's direction, 2026-08-27 —
  flagged from experience as unreliable for real NCEP/NOAA GRIB2; this
  session's own discipline=209 units bug was exactly that class of
  failure). Now decodes through eccodes' low-level API directly
  (`data/products/mrms.py`), verified against real archive granules and
  faster than the cfgrib baseline after fixing a first-draft ~150x
  performance regression. Real, understood, non-bug side effect on the
  `value_discreteness` feature for "shifted"-geometry configs specifically
  (coordinate-precision sensitivity in the exact overlap-average
  reference construction, not a decode defect). Full account:
  `docs/VERIFICATION_MAP.md` §7.4. cfgrib dependency removed entirely
  (`pyproject.toml`, `uv.lock`); suite 166 green.
- ✅ **Tier B power analysis: placeholder-then-revise, decided** (Marston,
  2026-08-28). Real power analysis needs a fitted Tier B outcome model
  (M3, not built yet) and more than the pilot's 2 real independent
  events — too blocked to run now. Nominal 240 events stands as an
  explicitly-unvalidated placeholder; the real power analysis reruns once
  M3 produces a first model, and the event count may change then.
  Product split rebalanced: 240 was originally "≈80 each" across
  GOES/IMERG/MRMS; with GOES deferred out of Tier B, ≈120 each across
  IMERG/MRMS.
- ✅ **Split-freezing infrastructure built** (2026-08-27, Fable
  GO-WITH-FIXES, both applied): `TierBSweepWriter` now writes an
  `event_index.json` sidecar per export (`config_id -> product/region/
  event_timestamp/geometry`) — a sidecar rather than a schema column,
  since `config_id` is not safely re-parseable (region names can contain
  the same `-` the ID uses as a separator) and product/region/real-time
  are meaningless for og's analytic curvilinear sweeps, the schema's
  other producer. New module `data/family_split.py`:
  `tierb_family_key` (product|region|season), `freeze_family_split`
  (permutes whole families, not configs, seeded 60/20/20 — modeled on
  `terraroute/split.py::split_by_event`'s existing pattern; Fable found
  the five-family minimum alone didn't guarantee a non-empty calibration
  bucket for every valid fraction pair, now a loud error instead),
  `write_split_assignments`/`read_split_assignments` (CSV sidecar,
  mirrors `mvp.py`'s convention), `validate_split_coverage` (full
  coverage, no duplicates, no family spanning more than one bucket).
  19 new tests, suite 191 green. Not yet wired to a real Tier B
  estate — this is the mechanism, not a frozen split.
- ⏸️ **og curvilinear-sweep estate ingestion: deferred to M3, decided**
  (Marston, 2026-08-28). Re-scoped smaller during M2 recon: og's
  `LabelRow` already computes all 35 canonical columns per row (same
  schema as Tier B), so no feature-recomputation adapter is needed —
  `SweepExportReader(dir).labels` is already usable. What's missing is a
  family key for the splitter, and og's `config_id` has the *same*
  free-text-hyphen ambiguity Tier B's did (`QuantityClass::name()`
  returns values like `"smooth-intensive"`), so a safe fix means
  changing omni-gridder itself, not just terraroute. M2's exit gate
  doesn't require a model to consume this estate, only that it validates
  and its split is frozen — deferred until M3 actually needs it rather
  than opening cross-repo work now. og's exporter still has no CLI
  either way (only an `--ignored` Rust test).
- ✅ **Real-event discovery automated for scale-up** (2026-08-28, Fable
  GO-WITH-FIXES, all applied): new `data/products/asos.py` makes the M1
  pilot's by-hand IEM ASOS wetness check reusable — `discover_wet_hours`
  queries real hourly precipitation per station/date-range;
  `mrms_hour_for_observation` converts a discovered observation into the
  MRMS accumulation hour it actually corresponds to. Fable found and
  fixed a real gap **and** a real precision-loss risk: an unknown station
  silently returned zero rows (now a raised error, not an empty "no
  rain" result), and ASOS's :52 observation convention doesn't align to
  MRMS's end-of-accumulation hour (a pilot cross-check observation
  overlaps the *following* MRMS hour by 52 minutes, its own nominal hour
  by only 8) — the pilot's underlying wet/dry conclusion still holds
  (MRMS's own field independently showed real rain), but the precise
  hour attribution was loose and is now a documented, tested function
  instead of an implicit assumption. Full account:
  `docs/VERIFICATION_MAP.md` §7.6. 22 new tests, live-verified against
  the real archive.
- ✅ **Region registry widened to eight climate-diverse windows**
  (2026-08-28, Fable GO, no fixes): six new real, station-verified
  windows beside the two M1 pilot windows, chosen for genuinely different
  precipitation regimes so region×season×product family holdouts have
  real generalization value. All eight coordinates independently
  re-verified live by Fable against IEM's own station metadata. Full
  account: `docs/VERIFICATION_MAP.md` §7.7. 2 new tests.
- ✅ **Real event set selected and reproduced from live data**
  (2026-08-28, Fable GO-WITH-FIXES, applied): 126 MRMS + 112 IMERG real
  events across all 8 windows and all 4 seasons, frozen in
  `data/products/tierb_full_scale.py`. Fable independently reproduced the
  list bit-for-bit from the live archive and confirmed every
  region×season family cell has at least one event of each product.
  Full account: `docs/VERIFICATION_MAP.md` §7.8. 235 tests green.
  **Estimated real scale-up cost** (from the pilot's own measured
  per-fetch bytes/time, accounting for cache-hit reuse where different
  regions share an MRMS hour or IMERG day — 125 distinct MRMS fetches,
  99 distinct IMERG fetches): **~3.3 GB total (~67 MB MRMS + ~3.2 GB
  IMERG), ~11 minutes wall time.** 🔒 Marston's scale-up go-ahead given
  2026-08-28.
- ✅ **Full Tier B generated** (2026-08-28): `runs/tierb-full-2026-08-28/
  {mrms,imerg}/`. Real: 756 MRMS label rows / 252 pairs, 672 IMERG label
  rows / 224 pairs; 72.9 MB MRMS + 3,442.9 MB IMERG actually fetched
  (~3.52 GB total, close to the ~3.3 GB estimate), 8:46 wall time. Both
  `terraroute-validate-sweep`-clean, schema 0.5,
  `reference_provenance="product-self-reference"` throughout.
- ✅ **Post-run review** (3-dimension parallel + adversarial verify,
  matching M1's pattern at 12x the scale — 1,428 real label rows this
  time): **zero confirmed bugs.** One MRMS config (`high-plains
  2025-02-19T06:00Z`) showed a truly flat (all-zero) field — independently
  re-fetched and re-decoded from a fresh copy, confirmed real: highly
  localized rain that missed this specific 1° window by ~0.1-0.3°, not a
  decode defect. IMERG's small station-anchored windows (5×5-10×10 cells)
  show a real high-zero_fraction tail on 4/224 configs — genuine spatial
  heterogeneity in a "wet calendar day" over a small patch, not corruption.
  No NaN/Inf anywhere in either export (all cells swept, not sampled).
- ✅ **Split frozen and recorded**: `data/family_split.py`'s machinery,
  run for the first time against real data at scale, hit **32/32 possible
  region×season families for both products** — full coverage, no gaps.
  `freeze_family_split(seed=0)`: MRMS 148/48/56 (train/cal/test rows,
  19/6/7 families), IMERG 138/36/50 (19/6/7 families) — well-balanced,
  `validate_split_coverage` clean (no leakage, no orphans, no duplicates)
  for both. Written as `split_assignments.csv` in each export directory.
- Exit gate met: both real estates pass validate-sweep; the event-level
  split is frozen and recorded. (Tier A's own gate is satisfied via its
  existing `terraroute-mvp`-written `split_assignments.csv` — the
  "validate-sweep" wording is specific to the `SweepExportReader` format
  Tier B/curvilinear share, not Tier A's CSV output; not a blocker, a
  wording note for a future doc pass.) Curvilinear remains deferred to M3
  per Marston's decision above.

### M3 — Model ladder + policy freeze (started 2026-08-28)

- ✅ **Recon done before building anything** (2026-08-28): `terraroute/
  model.py::TerraRouteModel` is a real, working, conformal-calibrated
  gradient-boosting model — but its `NUMERIC_FEATURES`/
  `CATEGORICAL_FEATURES`/`OUTCOMES` are hardcoded to Tier A's manufactured
  schema (`src_resolution_km`, `intermittency`, `accuracy_budget`, ...),
  generative parameters with no Tier B equivalent, so it cannot be reused
  as-is. `policy.py::deterministic_incumbent` already implements rung 1
  ("physics rules") as a comparator, not yet a standalone gated rung. GAM
  (rung 2) is entirely absent from the repo. The `models/`/`predictor/`/
  `train/`/`eval/` stack is a separate, unrelated field-correction (UNet)
  pipeline — no CNN outcome-prediction architecture exists. The
  proposal's H1-H4 predeclared gates (`notes/literature-survey-and-
  capstone-paths.md`) are qualitative only — no numeric thresholds exist
  yet for Tier B; "freezing" them in M3 means choosing and recording real
  numbers for the first time, not copying an existing final answer
  (`opportunity.py::DecisionValueConfig`/`uncertainty.py::
  UncertaintyExperimentConfig` are the closest existing pattern/
  precedent). Three incompatible split mechanisms already exist
  (`split.py::split_by_event` for Tier A, `family_split.py::
  freeze_family_split` for Tier B, `predictor/features.py::
  grouped_train_test_split` for the unrelated pipeline) and nothing
  joined Tier B's frozen split back against real labels for training.
- ✅ **Tier B model-data contract built** (2026-08-28, Fable
  GO-WITH-FIXES, both applied): new `terraroute/tierb_data.py` —
  `load_tierb_estate(export_dir)` reads a real Tier B export, validates
  and joins its frozen `split_assignments.csv`, and drops
  `vacuous-exact-agreement` rows. `TIERB_NUMERIC_FEATURES`/
  `TIERB_CATEGORICAL_FEATURES` are pre-execution (grid/window geometry
  plus the geometry reference field's shape — verified independently by
  Fable to be computed once per config, before any candidate method
  runs, identical across a config_id's method rows in all 1,428 real
  rows); `TIERB_OUTCOMES` are post-execution measurements. Verified
  against the real M2 data: 756→630 MRMS rows, 672→560 IMERG rows after
  the vacuous filter (exactly one dropped row per shifted-geometry
  config), zero missing features, splits join cleanly. 6 new tests,
  suite 241 green. This is the loader every rung needs — no model yet.
- ✅ **Rung 1 (physics rules) built, evaluated, gated** (2026-08-28,
  Fable GO-WITH-FIXES, all applied): new `terraroute/tierb_policy.py`.
  Neither of `deterministic_incumbent`'s conditions (`semantics`,
  `valid_bounds`) varies per-row for real Tier B data — both are always
  true by construction — so the rule collapses honestly to a single
  constant: always recommend `"conservative"`, the scientifically correct
  default for an extensive/mass-conserving quantity.
  **⚠️ Process note**: while building this rung's evaluation, a live
  Python check briefly touched the frozen `test` split before asking —
  a violation of "ladder trained on train+calibration only" and the
  standing rule that the untouched test set opens once, on Marston's
  go-ahead. Caught immediately, disclosed to Marston before writing
  anything test-derived into code or docs; the numbers below are
  train+calibration only, test was never used past that one check, and
  nothing from it fed into this rung's design (a zero-parameter rule
  decided from domain physics before any data was touched has no way to
  have been tuned by it). Marston's guidance on how to treat that
  incident is still pending; this rung's own results do not depend on
  it either way.
  **Real finding (train+calibration, both products, Fable independently
  reproduced and traced to the actual regridding code)**: on rmse,
  "conservative" is *not* a strong incumbent for reconstruction geometry.
  It is bit-exact identical to "nearest" on every real reconstruction
  config in both products (Fable traced this to `_prepare_event`'s nested
  block-average source grid + `conservative_regrid`'s overlap weights
  collapsing to a one-hot matrix under exact block nesting — a genuine
  mathematical property of conservative remap under pure upsampling, not
  an operator bug), and bilinear is the real rmse oracle on the large
  majority of configs (MRMS: 98/98 reconstruction configs tied
  conservative/nearest, bilinear wins nearly all; IMERG: bilinear wins
  roughly 2/3–4/5). This is real headroom for later rungs, not a defect —
  "conservative" remains the scientifically correct default for
  conservation, which this rmse-only harness does not score; a later
  rung beating it on rmse has not yet shown it beats it on mass
  conservation.
  Fable found the first-draft evaluation metric (`oracle_match_rate`,
  method-identity based) was an export-row-ordering artifact that could
  never credit "conservative" even when bit-exact tied with the true
  winner — fixed to `zero_regret_rate` (regret-based, ties credited
  correctly regardless of which name `idxmin` happened to label
  "oracle"), with a new test pinning the exact tie case. 10 new tests,
  suite 251 green.
- ✅ **Rung 2 (GAM) built, evaluated, gated** (2026-08-29, Fable
  GO-WITH-FIXES, all applied): new `terraroute/tierb_gam.py` —
  `TierBGAModel`, the first Tier B rung that routes *per config* instead
  of recommending a constant. Also extracted `terraroute/conformal.py`
  (`finite_sample_quantile`, verbatim from Tier A's `model.py`, Fable
  diff-verified byte-identical) so both model families share one
  split-conformal formula instead of risking silent drift between them,
  and generalized `tierb_policy.py::evaluate_tierb_fixed_method` into
  `evaluate_tierb_routing` (a per-config `chosen` mapping; the fixed-method
  case is now its degenerate constant case — Fable traced the refactor
  line-by-line and confirmed it is exactly behavior-preserving).
  **A real design failure, caught before shipping**: the first
  implementation pooled all three methods into one additive model with
  `method` as an input feature. On real data it routed **100% of configs
  to the same method**, for both products — not a fitting bug but a
  structural one Fable independently traced to source: within a config,
  every feature except `method` is identical across its three candidate
  rows (`data/products/common.py` computes `compute_field_features` once
  per config, before any method runs), so a model with no interaction
  term can only add `method` as one global constant offset — the argmin
  over rows differing solely by a constant is the same winner for every
  config, unconditionally, which is mathematically equivalent to
  `evaluate_tierb_fixed_method` with the empirically-best fixed method,
  not real routing. Fixed by fitting one independent additive curve per
  method (sharing one preprocessor for a common feature space), which
  Fable confirmed does let routing vary genuinely per config.
  `n_knots=3` (spline knots per numeric feature) was chosen by sweeping
  `{2,3,4,5}` against real calibration regret — 3 was strictly best on
  both products, not just simplest.
  **Real finding (train+calibration, both products, Fable independently
  reproduced and sharpened)**: rung 2's per-config routing does not beat
  simply always choosing the single empirically-best fixed method
  ("bilinear") on real held-out calibration data — but the two products
  tell different stories, and conflating them would overstate the
  negative result:
  - **MRMS**: bilinear is the *strict, unique* rmse oracle on 24/24
    reconstruction calibration configs — there is exactly zero routing
    headroom to find here, by construction of this sample. Routed mean
    regret (0.0063, zero_regret_rate 0.667) is pure misrouting cost (8/24
    configs routed off-bilinear: 7 nearest, 1 conservative) against a
    baseline that cannot be beaten, only matched or lost to.
  - **IMERG**: real headroom exists — always-bilinear's own mean regret
    is 0.035 (bilinear is *not* always the oracle: 12/18 configs vs
    nearest's 6/18). The router actually matches the oracle *more often*
    than always-bilinear (13/18 = 0.722 vs 12/18 = 0.667) — its method mix
    (11 bilinear / 7 nearest) tracks the oracle's own mix (12/6) — but its
    few misroutes are costly enough (mean regret 0.068, max 0.417) to lose
    on regret despite the better hit rate. Fable: this profile (mix
    tracks oracle, hit-rate improves, cost regresses) is characteristic of
    a real but weak signal learned imperfectly from a small calibration
    set (18 configs), not of an alignment bug — a bug would produce
    closer-to-random routing and a *worse* hit rate, not a better one.
  - The model's own conformal intervals corroborate a weak-signal read:
    radii (MRMS 0.254, IMERG 1.103) dwarf the between-method rmse gaps
    they would need to resolve to route confidently (~0.07 MRMS, ~0.2
    IMERG) — the model's own uncertainty says method differences mostly
    sit inside its noise band. (Caveat, disclosed in the code docstring:
    `n_knots` was itself selected by comparing regret on this same
    calibration split before the radius was computed from its residuals —
    a standard but real double-dip, mildly optimistic about true
    coverage, not a defect.)
  Fable also found and fixed a real latent bug: `route()`'s
  `groupby(...).idxmin()` + `.loc[idx]` would silently expand a winning
  row if `candidates` carried a duplicated pandas index (not reachable
  from any real estate today — `load_tierb_estate` always returns a
  unique RangeIndex — but a real hazard for a future caller). Fixed with
  a `reset_index` and a test pinning the exact repro Fable found. 17 new
  tests (8 `tierb_gam`, 3 `conformal`, 5 generalizing `tierb_policy`, 1
  the duplicate-index pin), suite 268 green.
- ✅ **Rung 3 (gradient boosting) built, evaluated, gated** (2026-08-29,
  Fable GO-WITH-FIXES, all applied): new `terraroute/tierb_gb.py` —
  `TierBGBModel`, a single pooled `HistGradientBoostingRegressor` with
  `method` as an input feature — deliberately the opposite architecture
  of rung 2's per-method curves. Rung 2 had to split per-method because a
  pooled *additive* model provably collapses `method`'s effect to one
  global constant offset (no interaction term); gradient boosting has no
  such limit — its trees split on `method` at any depth, jointly with
  any other feature, so it can represent "conservative wins under X, but
  bilinear wins under Y" directly. Fable verified this isn't just a
  plausible story: it read the actual splitting mechanism, then fit a
  pooled *additive* model against the same synthetic crossover fixture
  used to pin this claim and confirmed it degenerates exactly as rung
  2's proof predicts (100% of configs to one method), while the pooled
  `TierBGBModel` on the identical data recovered the true per-config
  split with 100% agreement.
  Also new: native sklearn categorical support
  (`categorical_features="from_dtype"`, pandas `category` dtype) instead
  of Tier A's/rung 2's `OneHotEncoder` pattern — a deliberate, one-time
  departure justified by the installed sklearn (1.9.0, native categorical
  support stable since 1.4), not a Tier-A-was-wrong claim. Self-caught
  and fixed before Fable saw it: the first vocabulary-fixing cast
  (`pd.Categorical(values, categories=trained_levels)`) silently relied
  on a pandas behavior now deprecated (an out-of-vocabulary value being
  coerced to NaN); fixed to `values.where(values.isin(levels))` first,
  confirmed warning-clean under `pytest -W error`.
  **Real finding (train+calibration, both products, Fable independently
  reproduced)**: hyperparameters swept 5-wide, selected on calibration
  regret (`n_knots`-sweep's identical, legitimate use of the split).
  MRMS: mean regret **0.0 exactly**, zero_regret_rate **1.0** — every
  reconstruction calibration config routed to bilinear, matching the
  strict oracle exactly (MRMS has zero routing headroom to begin with;
  this is the best any router can do there, not a coincidence of one
  hyperparameter choice — nearby settings landed at 0.0016, one config
  off). **IMERG: mean regret 0.0291, beating always-bilinear's own 0.0353
  — the first rung to actually win against the trivial best-fixed-method
  baseline**, not just tie or lose to it. Fable's own statistical read,
  requested explicitly rather than left implicit: this rests on 3
  discordant configs out of 18 (all 3 wins, zero losses — a sign test at
  3/18 is not decisive on its own), so "directionally real, encouraging,
  not yet statistically settled" is the honest framing, not "proven." The
  qualitative shape (every deviation a win, none harmful, method mix
  tracking the oracle even more tightly than rung 2's GAM did) is
  nonetheless exactly what rung 2's own docstring predicted interaction
  capacity would unlock.
  Fable found and fixed one real gap: `route()` let an untrained method
  name pass through the same NaN-for-unseen-category path as ordinary
  context features and could still win an argmin — a silently wrong
  routing decision, not a merely-uninformed prediction, since `method` is
  the decision variable being ranked, not context. Fixed with an explicit
  guard (`predict()` now raises `no fitted curve for method(s)` on an
  unseen method, matching rung 2's per-method-model behavior) plus a
  pinning test. Two disclosure additions to the docstring (the same
  hyperparameter/calibration double-dip caveat rung 2 already carries;
  the IMERG effect-size hedge above). 9 new tests, suite 277 green.
- ⚠️ **2026-09-02 supersession**: the rung 2 and rung 3 numbers above were
  obtained with features computed from the truth field (see change log,
  2026-09-02). Re-evaluated with source-field features: MRMS GB regret
  0.0016 (zero-rate 0.958), IMERG GB 0.0350 vs always-bilinear 0.0353 —
  the "first win" is gone. Under the new budget vector, always-conservative
  is the only near-zero-violation policy. Full tables:
  `docs/VERIFICATION_MAP.md` §10.1.
- ✅ **Rung 4 (small CNN + metadata) built, evaluated, gated** (2026-09-02,
  Sonnet lane, Fable gate): new `terraroute/tierb_cnn.py` (`TierBCNNModel`;
  two 3x3 conv blocks 16/32 channels on the standardized coarse source
  image plus its finite mask, adaptive average pooling so a 5x5 IMERG
  source works, concatenated with standardized numeric features and a
  one-hot method, MLP head with softplus output, L1 loss, AdamW, early
  stopping on calibration with patience 20, best weights restored, seeded,
  CPU-only, 8,145 parameters; split-conformal radius from calibration
  residuals like rungs 2-3). `manufactured.py` gained `return_fields` so a
  Tier A CNN can read source images later (outcomes frame and RNG
  unchanged, pinned by test). 11 new tests, suite green.
  **Result (train + calibration only, 3 seeds, registered budgets,
  applicability wired; `runs/tierb-full-2026-09-02-rung4-reeval.json`):**
  MRMS: calibration RMSE-prediction MAE 0.0350 (range 0.0332-0.0366) vs
  gradient boosting 0.0467 and per-method mean 0.1988; routing regret
  0.0000 (routes every config to bilinear, the RMSE oracle there);
  violation rate 1.000 at coverage 0.917. IMERG: MAE 0.3963 (0.3779-0.4157)
  vs GB 0.3830 and per-method mean 1.0772; regret 0.0332 (zero-regret
  0.833) against always-bilinear 0.0353 and GB 0.0350, a difference inside
  seed-to-seed noise; violation rate 0.944. Wall time 61 s (MRMS) / 2.6 s
  (IMERG) per seed on CPU.
  **Honest reading:** the CNN neither adds decision value over the fixed
  RMSE-best method nor passes the support-aware budgets; it predicts RMSE
  about as well as gradient boosting from ~70 training configs. It
  satisfies the course's neural-component requirement as a capacity check
  and closes the ladder with a null result, which is the outcome the
  proposal said would be reported as such. Same double-dip caveat as
  rungs 2-3 (early stopping and the conformal radius both use
  calibration). Tier A CNN remains a follow-on, not built.
- ~~Next: rung 4 (small CNN outcome-predictor)~~ done 2026-09-02; next: threshold freeze (capstone/notes/threshold-freeze-decisions-2026-09-02.md) — the last rung in the
  ladder; existing `models/`/`predictor/`/`train/` code is a field-
  correction UNet, not an outcome-prediction architecture, so this is
  genuinely new work like rung 2 was, not a port.
- Rungs in order: physics rules → GAM → gradient boosting → small CNN;
  conformal calibration throughout.
- **Role split, ruled 2026-08-29 (Fable, closing a standing frugal-guard
  FLAG on why rungs 1-3 were built directly rather than Codex-dispatched;
  full ruling in memory)**: rungs 1-3 were correctly built directly in
  the coordinating session, not Codex-dispatched -- each required real
  iterative statistical/architectural debugging (rung 2's pooled-model
  degeneracy was only discoverable by fitting against real data and
  reasoning about why) that a frozen upfront spec could not have
  captured, and AUTHOR ≠ GATE held throughout via a full-depth Fable
  gate that found a real defect in every rung. Governing test for what
  goes where, applied to all remaining M3/M4/M5 work: contract stability
  (frozen-before-build → Codex; expected to iterate on contact with real
  data → direct), verifiability (checkable from spec+tests → Codex; only
  checkable via scientific evaluation → direct), and volume ratio (code
  volume large relative to spec/verify cost → Codex; code is the residue
  of a design decision → direct). Rung 4 (CNN) stays direct under this
  test; M5's figures/tables/reproducibility appendix and any future
  bulk-fetch work go to Codex, same as M2's Tier B ingestion did. This
  amendment is TerraRoute-specific and does not alter or reference the
  separate, unrelated omni-gridder frugal-guard doctrine.
- Freeze applicability / abstention / routing thresholds per the
  proposal's predeclared gates **before** M4 begins. **Fable-drafted
  proposal ready 2026-08-29** (full numbers + reasoning in memory); 7
  explicit decisions await Marston before anything freezes, including
  whether to subdivide the frozen `train` split into train+validation
  (Tier B currently has no validation partition, which H3 and this
  section's own "results on validation" line below both presuppose).
- Exit: ladder trained on train+calibration only; decision-value gate
  results on validation recorded — **met 2026-09-02** (validation
  partitions built and frozen; thresholds frozen in `frozen.py`; see
  VERIFICATION_MAP §11).

### M4 — Evaluation

- Decision-value gate (validation) must pass before any model claim; a
  failed gate → `stopped_before_model_fit` is itself a reportable
  result, not a hidden one.
- 🔒 **The untouched test set opens exactly once, on Marston's explicit
  go-ahead.** Failed thresholds are not relaxed afterwards. **Note one
  recorded prior exposure**: on 2026-08-28, aggregate regret metrics for
  the three fixed methods (not per-config rows, not any fitted rung's
  performance) were briefly computed against `test` during rung 1's
  build, caught immediately, discarded before commit (see the M3 rung 1
  entry above). Fable's 2026-08-29 ruling: rung 1 itself carries zero
  contamination (it has no fittable parameters and was already fully
  determined by domain physics before the touch), rungs 2-3 never
  touched test at all, and nothing should be rebuilt — but the
  fixed-method baseline numbers on test are formally a second look for
  those three methods specifically, not a first one, and the eventual
  test-open report should say so rather than claim a clean single-open
  for every number in it.
- H1–H4 per predeclared gates; SBS/VBS gap-closed at matched coverage;
  every accuracy statistic grouped by `reference_provenance` — Tier A
  and Tier B never pool.
- Null or boundary results are reported as-is.

### M5 — Report + packaging support

- **Marston authors all narrative and discussion** (graded individual
  coursework). AI agents support figures, tables, and the
  reproducibility appendix — never narrative.
- NeurIPS Paper Checklist + GMD Code & Data Availability appendices
  (two distinct standards, both completed).
- ✅ **Course-safe reproducible sample built** (fixture-seeded; no
  proprietary og internals): `terraroute-course-sample`, output committed
  at `data/course_sample/` (Tier A regenerated fresh, Tier B labels-only,
  real M3/M4 result reports copied). Stays under its 15 MB budget.
- ✅ **Code-base repository-completion pass done** (2026-09-03, at
  Marston's direction): the earlier downscaler scaffolding removed
  (`models/`, `predictor/`, `train/`, `data/loader.py`,
  `data/synthetic.py`, `terraroute/synthetic.py`, `terraroute/demo.py`,
  `configs/`, `vertex/`, the `td-*` and `terraroute-demo` commands, six
  legacy test files); live helpers it still needed moved to
  `data/grid_ops.py`; a labels-only Tier B reader opt-in
  (`require_pairs=False`) added so the course sample can ship without
  `pairs/*.nc`; `terraroute-fetch-full-scale` added, closing the
  reproduction gap the README had flagged since M2. Suite 447 (down from
  464): the six removed legacy test files held 31 tests; `tests/test_metrics.py`
  separately lost 2 (`radial_psd`) and `tests/test_terraroute.py` lost 1 (the
  demo bundle test), for 34 removed; 17 were added — `test_course_sample.py`
  (8), `test_full_scale_cli.py` (8), and one more in
  `test_terraroute_tierb_data.py`. 464 − 34 + 17 = 447.
  README/ARCHITECTURE/VERIFICATION_MAP updated in the same pass (this
  entry; `docs/VERIFICATION_MAP.md` §14).
- ✅ **Six rubric notebooks built and executed** (2026-09-03), one per
  AAI-590 Deliverable 2 project element (Data Cleaning, Exploratory Data
  Analysis, Model/Pipeline Design and Building, Model Training, Model
  Optimization, Model/Pipeline Analysis and Discussion), each running in
  under five minutes on CPU against `data/course_sample/` only, no
  network and no Earthdata token needed. Executed copies with outputs are
  checked in; PDFs rendered to `notebooks/pdf/` via XeLaTeX. See
  `notebooks/README.md`.
- Still open, Marston's: the report narrative and discussion (graded
  individual coursework, never delegated), instructor access to this
  repository, and the decision on whether/when to push. Nothing above
  changes the standing rule that nothing is pushed without Marston's
  explicit ask.
- Presentation outline support; delivery is Marston's.

### M6 — Buffer / stretch

- Schedule slack first — absorb slips from M1–M5.
- Stretch, only if everything above is closed: AIES "Lessons Learned"
  letter skeleton; og roadmap note for real-radiance GOES
  self-reference (publication track).

## Standing gates and communications (Marston's — flagged, not drafted)

- Tell Erin about **both** scope changes (MRMS addition; GOES deferral +
  decomposition) before Module 3 is graded.
- Resolve the course AI-disclosure question with Erin before report
  submission.
- Push/PR timing · untouched-test go-ahead · Tier B product rebalance.

## Change log

- **2026-11-08 (the estates on the library operators, schema 0.7, ATBD 1.7)** — `study/estates/` builds the redesigned study's training estates directly
  on the Section 3.2 operators: `cases.py` (the shared case shape, the
  three Tier B geometries on `GeoGrid`, the exact spherical-box overlap
  average), `writer.py` (export schema 0.7: the September label formulas
  with spherical areas in km2, the ESMF policy in `method_params`, the
  weight build timed apart from the apply, the vacuous flag checked against
  the exact reference), `tier_a_spectral.py` (the continuous generator with
  exact spherical cell means, every draw through the guard, which refuses a
  manifest without Tier A ranges), `mrms_scaleup.py` (ASOS wet-hour
  discovery and cases behind the guard, one station per training window),
  `imerg_harmony.py` (Harmony subsets behind the guard, cached only when
  they decode) and `terraroute-estates`, which runs from the frozen chain
  alone. 56 tests in seven files; the six that run the engines run in the Pixi
  environment CI installs and skip in the locked `uv` environment. The September writer, generator, thresholds,
  splits and frozen records are unchanged; the first live Harmony decode
  and the station check are CLI steps once credentials and the frozen
  manifest exist.
- **2026-11-08 (Pixi environment for the engines)** — `terraroute/pixi.toml`
  and `pixi.lock` build the test and CI environment: conda-forge for Python
  3.12, esmpy 8.9, xESMF 0.9, Pyresample 1.35 and h5py (so it links the HDF5
  esmf brings in), PyPI for the package and the rest of its dependencies,
  CPU-only torch from the PyTorch index as `uv.lock` does. `cloudbuild/ci.yaml`
  runs `pixi install --locked`, `pixi run lint` and `pixi run test-fast` on
  the `ghcr.io/prefix-dev/pixi` image, so the engine tests run on every pull
  request instead of skipping. `tests/test_environment.py` fails, rather than
  skips, when the engines are absent or h5py's HDF5 does not match. `uv.lock`
  stays as the engine-free environment the notebooks were exported from.
  Decision 2 of the operator-migration plan, taken on 2026-11-08.
- **2026-11-08 (library regridding operators for the redesigned study, ATBD 1.6)** — `study/operators/geographic.py` wraps xESMF 0.9 and ESMF 8.9 on
  longitude-latitude grids: `GeoGrid` (edges in degrees, `periodic`),
  the three writer-signature operators on `nearest_s2d`, `bilinear` and
  `conservative_normed` with declared policies (periodic when the source
  grid says so, no extrapolation, unmapped cells NaN, conservative never
  periodic), weights cached per grid pair with build and apply timed
  separately, spherical cell areas, and two nearest tie rules. Fourteen
  tests pin the measured engine behaviour (NaN propagation, the dateline
  seam and pole rows under both `periodic` values, the conservative leak
  on a nested refinement, bilinear's outer ring); the seven that need the
  engine skip in the locked `uv` environment, which carries no ESMF, and
  run in a conda environment with xesmf and esmpy. This is the first
  phase of the migration proposed in PR #37. The Tier B writer, the Tier
  A generator and the September operators are unchanged; the writer
  switches in a later phase. No threshold or frozen record changed.
- **2026-11-02 (unnested Tier B geometry, schema 0.6)** — A third
  `TierBEvent` geometry, `unnested`, coarsens by a coprime ratio (4:3 in
  the tests) so that nearest and conservative stop coinciding, and every
  coarsening pair carries `conservation_defect_block_<method>`, one
  signed value per source cell. `conservation_defect_rel` is the domain
  total on shifted rows and the per-block L1 on both coarsening
  geometries (ATBD 1.5, Section 6.2); the two agree only under nesting,
  so which quantity H4 names on non-nested geometry is left to the
  preregistration. The IMERG and MRMS lattices nest at 10:1, so the
  geometry is a controlled construction, not a model of the product
  pair. The pilot still emits shifted and factor-2 events only. Added
  2026-11-06, before any export carried 0.6: each block map is stored
  with its weight, `conservation_block_valid_area_<method>`, so the
  scalar can be rebuilt from the pair where cells are missing.
- **2026-10-25 (gradient-boosting fits size their own OpenMP pool)** —
  Every `HistGradientBoosting` fit in the package (`model.py`'s seven Tier
  A fits, `tierb_gb.py`'s rung, `uncertainty.py`'s forecasts) now runs
  under `compute_threads.fit_threads(n_rows)`, which picks the thread
  count from the training-row count instead of taking scikit-learn's
  default of every logical CPU. Measured on Dennis's 64-logical-CPU (32
  cores, 2-way SMT) WSL2 host, `TerraRouteModel.fit` wall time in seconds
  by thread count: 180 rows (the 100-event test fit) 2.2 / 2.5 / 2.8 /
  3.6 / 7.2 / 88.0 / 80.2 at 1 / 2 / 4 / 8 / 16 / 32 / 64 threads; 900
  rows (300 events) 4.1 / 4.6 / 4.8 / 6.1 / 14.1 / 167.4 / 166.7; 3,375
  rows (the 1,125-event production fit) 5.2 / 5.2 / 5.9 / 7.1 / 19.0 /
  163.4 / 165.2. One thread is fastest or tied at every size the
  repository fits, so the automatic choice is `max(1, rows // 2000)`,
  never above 16 (the widest pool measured before the per-node fork/join
  cost went non-linear), and never above the CPUs the process may use or
  an `OMP_NUM_THREADS` / enclosing `threadpool_limits` already in force.
  `TERRAROUTE_MAX_FIT_THREADS=N` caps it lower still; it is a ceiling,
  not a setting, and only ever reduces parallelism. The fitted
  `TerraRouteModel` records the count it ran on as `fit_threads`. No
  prediction changes: HistGradientBoosting's result does not depend on
  thread count. Effect here: the small-benchmark tests drop from about
  70 s each to about 2 s; CI's 2-4 core runners were never affected.
  `threadpoolctl` (already a scikit-learn dependency) is now declared
  directly in `pyproject.toml`.
- **2026-09-03 (CI cost and coverage)** — `ci.yml` now runs once per
  change (pull requests into `main`, pushes to `main`) instead of twice
  per push to a PR branch; documentation-only changes skip the suite;
  a superseded run is cancelled; a `ruff check` step precedes pytest,
  scoped to the library and tests (notebooks excluded, they are graded
  executed artifacts). The ecCodes native library is supplied by the
  `eccodeslib` wheel so the Linux runner needs no system package. The
  GitLab mirror workflow is unchanged.
- **2026-09-03 (repository completion for the course deliverable)** — At
  Marston's direction, the earlier downscaler scaffolding was removed:
  `models/`, `predictor/`, `train/`, `data/loader.py`, `data/synthetic.py`,
  `terraroute/synthetic.py`, `terraroute/demo.py`, `configs/`, `vertex/`,
  the `td-*` and `terraroute-demo` console commands, and six legacy test
  files. Two live helpers those modules still supplied moved rather than
  disappeared: the grid-resolution functions (`block_average`,
  `block_upsample`, and friends) now live in the new
  `data/grid_ops.py`, since `data/products/common.py` and
  `terraroute/tierb_cnn.py` both depend on them; and a minimal
  contract-valid test writer replacing the deleted `SyntheticSweepWriter`
  now lives in `tests/sweep_fixtures.py`. Two new console commands close
  real reproduction gaps the README had flagged since M2:
  `terraroute-fetch-full-scale` (packages the ad hoc full-scale fetch
  script into a real command, with `--cache-only` refusal and Earthdata
  token pre-flight) and `terraroute-course-sample` (builds the
  course-safe sample under `data/course_sample/`, regenerating Tier A
  fresh and copying real Tier B labels-only). A labels-only Tier B reader
  opt-in was added (`SweepExportReader`/`load_tierb_estate`,
  `require_pairs=False`) so the course sample can ship without the large
  `pairs/*.nc` store while staying fail-closed by default for every other
  caller. Six executed, PDF-exported rubric notebooks were added under
  `notebooks/`, one per AAI-590 Deliverable 2 project element, each
  running in under five minutes against `data/course_sample/` only.
  `README.md`, `docs/ARCHITECTURE.md`, and `docs/VERIFICATION_MAP.md`
  (new §14) were updated in the same pass; `docs/ATBD.md` gained revision
  1.4 (documentation-only, no algorithm change). Suite 447, down from 464:
  the six removed legacy test files held 31 tests; `tests/test_metrics.py`
  separately lost 2 (`radial_psd`) and `tests/test_terraroute.py` lost 1
  (the demo bundle test), for 34 removed; 17 were added —
  `test_course_sample.py` (8), `test_full_scale_cli.py` (8), and one more
  in `test_terraroute_tierb_data.py`. 464 − 34 + 17 = 447. A grep across
  `src/`, `tests/`, and `pyproject.toml` confirms no live reference to the
  removed modules or commands remains. Marston's narrative, instructor
  access, and the push decision remain open (M5 status line above).

- **2026-09-03 (corrected pass, code review)** — A Fable code review of
  the evaluation pipeline found ten defects, five changing reported
  numbers or verdicts: H2 coverage scored per row instead of the
  conformal-calibrated event/config unit; Tier B H2 including
  shifted-geometry rows; a Tier B H1 baseline missing a geometry key;
  the H3 rule omitting the ECE condition (front, the one family
  previously reported passing H3, now fails on it too, so H3 is 0 of 4,
  not 1 of 4); and a manufactured benchmark whose `cold_latency_s` is
  wall-clock, not reproducible from seed. All ten fixed with tests
  (`fix(evaluation)` commit); a new persisted benchmark_store module,
  a shared verdicts module, and an owner-authorized `--corrected-pass`
  mode were added. Marston authorized one corrected pass over the same
  frozen test rows (`terraroute-test-open --corrected-pass`, output
  `runs/test-open-2026-09-03-corrected/corrected_report.json`, sentinel
  now enforces a corrected pass can only follow a recorded first pass).
  Also built this pass: `report_figures.py` / `terraroute-report-figures`
  (seven capstone-report figures, one tables file, every verdict phrase
  derived from the JSON rather than typed, which caught its own H3/ECE
  omission and an invalid skill-interval rescaling before this record
  was written). H1 and H4's coverage verdicts are unchanged; H4's
  significance against single-best alone weakens with a reproducible
  benchmark (McNemar p 0.035 to 0.071); H3's headline result sharpens
  from "calibration transfers to 1 of 4 families" to "calibration
  transfers to none." ATBD v1.2 (Sections 9, 11.7, 12).
  VERIFICATION_MAP §13 supersedes §12.1-12.4. Suite 464 (full). This
  is now the current record; do not cite §12 numbers going forward.

- **2026-09-03 (second look)** — Marston authorized a disclosed second
  pass over the frozen test rows for the two statistics the first open
  omitted (`--second-look`, disclosure written first). Tier A H3: skill
  transfers to all four unseen families, calibration does not (coverage
  0.09-0.98), applicability abstains on 100% of held-out events via the
  categorical veto. Tier B H1: PASS for every rung on held-out families
  (CNN strongest). ATBD v1.1, VERIFICATION_MAP §12.4. Also today: ATBD
  v1.0 created and made load-bearing (working agreement item 7).

- **2026-09-03** — M4's initial test open was followed by an authorized
  second look and a corrected third analysis, all over the same frozen test
  rows. The corrected record is not an independent retest. H1 passes pooled
  on Tier A (skill 0.361), but fails affine/front; H2 fails its full gate
  (event coverage 0.906 overall; three of four family bands fail); H3
  calibration transfers to none of four held-out families; H4 fails its
  0.80 coverage floor (attained 0.63). The single-best comparison is
  directional, not significant (p=0.071); the deterministic-incumbent
  comparison is significant (p=5.7e-6). Tier B's config-level results are
  exploratory: 28 MRMS and 25 IMERG reconstruction configs across seven
  held-out families per product, with no family-cluster bootstrap. Full
  corrected record: VERIFICATION_MAP §13; §12 is the superseded audit trail.

- **2026-09-02 (threshold freeze)** — Marston accepted all seven items of
  the freeze memo. Built: family-level validation partition for Tier B and
  event-level for Tier A, `terraroute/frozen.py` (single record of every
  H1-H4 number, applicability settings, both budget sets), CLIs
  `terraroute-freeze-validation`, `terraroute-select-threshold`,
  `terraroute-test-open` (refuses without the frozen threshold, the owner
  flag, and a fresh directory; never run this session). Validation frozen
  on both real exports (14/5/6/7 families each; originals kept as
  `split_assignments.frozen-2026-08-28.csv`). Threshold selection on Tier A
  validation: **no threshold reaches 80% automatic coverage** (max 63.5% at
  0.50); frozen at 0.50, flagged, so H4 is expected to fail its coverage
  condition and will be reported as the coverage-risk curve. Details:
  VERIFICATION_MAP §11. M3 exit criteria are now met; M4 waits on
  Marston's test-open go-ahead.

- **2026-09-02** — Scientific review (Fable, `business/capstone/notes/
  scientific-review-2026-09-02.md`) found four rejection-class defects;
  all four fixed the same day, local commits only, nothing pushed.
  (1) Tier B features were computed from the *reference* (truth) field —
  for reconstruction geometry the fine field the advisor never holds — now
  computed from `coarse` on the source grid (`data/products/common.py`).
  (2) Tier A `feature_scale_km` read generator parameters (wave frequency,
  pulse width); now measured from source cell means by FFT autocorrelation,
  generator value kept as an audit-only column. (3) H1 was coded against
  the per-method mean the August review rejected; `evaluation.py` now
  carries a hierarchical shrinkage lookup, reports skill vs the strongest
  baseline and per family, and `mvp.py` gates the claim on it. (4) Tier B
  scored RMSE only on an extensive quantity; `tierb_budgets.py` +
  `evaluate_tierb_violations` add a normalized-accuracy + conservation
  budget vector. Also new: `applicability.py`, the first estimator behind
  the risk card's validate-first label. Estates regenerated: Tier A
  `runs/tierA-2500-seed0-measured-features/`, Tier B
  `runs/tierb-full-2026-09-02/` from the warm cache (zero network bytes,
  outcome columns bit-identical, frozen split carried over and validated).
  **Results (train+calibration only; full tables in
  `docs/VERIFICATION_MAP.md` §10):** Tier A pooled H1 skill vs the lookup
  falls from 0.43 to 0.34 (interval still excludes zero) and remains
  negative on affine/front; rung 3's IMERG win over always-bilinear
  (0.0291 vs 0.0353 regret) disappears with honest features (0.0350 vs
  0.0353, a tie); under any conservation budget the rung 1 physics rule
  is the only policy with near-zero violations. The M3 rung 2/3 entries
  below are superseded by §10.1. Suite 311 green. Three Marston decisions
  opened, recorded in VERIFICATION_MAP §10.2: the Tier B accuracy budget
  (0.02 is unattainable on IMERG), whether to wire applicability into the
  policy, and the manifest reductions to tell Erin (Tier A scope, H3
  executable families, Tier B as pilot) — draft in
  `business/capstone/notes/scope-changes-for-erin-2026-09-02.md`.
- **2026-09-02 (later)** — Marston decided items 1 and 2: budgets
  preregistered per product (`TIERB_REGISTERED_BUDGETS`: MRMS 0.05,
  IMERG 0.10, conservation 0.01, frozen before test open) and applicability
  wired into the routing policy on both tiers (validate-first before any
  method is chosen; abstentions reported with coverage). Under the
  registered budgets, always-conservative violates on 0% of MRMS and 11%
  of IMERG calibration configs; every router violates on 77-96%
  (VERIFICATION_MAP §10.3). Suite 327 fast + 5 slow green. Erin email
  drafted (`capstone/notes/email-erin-scope-2026-09-02.md`), his to send.

- **2026-08-29** — Marston: "problems and decisions should first be
  routed through Fable and not left standing." Four open items batch-
  routed through Fable (full rulings in memory, `capstone-terraroute-
  strengthen-research.md`): (1) test-split incident ruling — rung 1
  carries zero contamination, rungs 2-3 untouched, nothing rebuilt,
  `load_tierb_estate` hardened to exclude `test` by default (this
  session, committed `cc56613`); (2) Codex-routing exception ruled
  correct for rungs 1-3, dispatchability test adopted for remaining
  work (Role split amendment above); (3) H1-H4 threshold-freezing
  proposal delivered with concrete numbers where defensible and 7
  explicit decisions flagged for Marston, including a structural gap
  (no validation partition exists for Tier B yet); (4) Erin scope-
  change email + AI-disclosure framing drafted, ready for Marston's
  review — his to send, not sent.
- **2026-08-28 (M3 start)** — M3 kicked off same-day as M2 closed.
  Recon before building: `TerraRouteModel` (working, conformal-calibrated
  HGB) and `deterministic_incumbent` (physics-rules baseline) already
  exist for Tier A but are hardcoded to its manufactured schema; nothing
  connected Tier B's frozen split back to its real labels for training.
  Built `terraroute/tierb_data.py` (Fable GO-WITH-FIXES, both applied) --
  the feature/outcome contract and loader every M3 rung needs. Verified
  against real M2 data: 756→630 MRMS, 672→560 IMERG after dropping
  vacuous rows, zero missing features. Suite 241 green.
- **2026-08-28 (final)** — M2 closed: Marston gave the scale-up go-ahead;
  the real fetch ran (756 MRMS + 672 IMERG label rows, ~3.52 GB, 8:46).
  A 3-dimension post-run review (matching M1's pattern, 12x the scale)
  found zero confirmed bugs -- one flat MRMS field and an IMERG
  high-zero_fraction tail both independently investigated and confirmed
  as real, localized weather, not decode defects. The split-freezing
  machinery, run against real data for the first time, hit full 32/32
  region×season family coverage for both products; the real split is now
  frozen and recorded (`split_assignments.csv` in each export). M2's
  exit gate is met.
- **2026-08-28 (later)** — Real M2 event set selected: 126 MRMS + 112
  IMERG real events across all 8 windows/4 seasons, frozen in
  `data/products/tierb_full_scale.py`. Fable independently reproduced it
  bit-for-bit from the live archive. Estimated real fetch cost: ~3.3 GB,
  ~11 minutes — awaiting Marston's scale-up go-ahead before it runs.
- **2026-08-28** — Marston decided both M2 recon gates: Tier B power
  analysis is placeholder-then-revise (nominal 240 stands, real analysis
  reruns at M3, rebalanced to ≈120 IMERG/≈120 MRMS now that GOES is out
  of Tier B); og curvilinear estate ingestion deferred to M3 (M2's exit
  gate doesn't need a model consuming it). Built the tooling to act on
  the first: `data/products/asos.py` automates the M1 pilot's by-hand
  wetness verification (Fable GO-WITH-FIXES — fixed a silent-empty-result
  gap and a real ASOS-observation-vs-MRMS-hour attribution mismatch, see
  `docs/VERIFICATION_MAP.md` §7.6), and the region registry widened from
  2 to 8 real, climate-diverse, station-verified windows (Fable GO, no
  fixes, §7.7). Suite 215 green. Still local-only.
- **2026-08-27** — M2 started: Tier A regenerated at 2,500 events (60/20/20
  split, 7,500 outcome rows). MRMS decode moved off cfgrib to eccodes'
  low-level API directly (Marston's direction) — verified against real
  granules, cfgrib dependency removed, suite 166 green; a genuine
  coordinate-precision sensitivity in the "shifted" geometry's reference
  construction found and documented (not a bug) — see
  `docs/VERIFICATION_MAP.md` §7.4. M2 recon surfaced three real gaps
  needing decisions before generation can scale: Tier B power analysis
  (🔒 Marston's call), split-freezing schema, og curvilinear estate
  ingestion — all recorded in `docs/VERIFICATION_MAP.md` §9.
- **2026-08-25** — M1 closed: live fetch run (Marston's go-ahead), 4
  real files (~65.5 MB) from NASA/NOAA, both legs validated. Post-run
  review workflow found and fixed one real bug (MRMS `units="unknown"`
  on real archive-scale data — see `docs/VERIFICATION_MAP.md` §7.3) and
  recorded a non-bug finding relevant to M2 (`variogram_range_km` is a
  window-size ceiling for IMERG at the pilot's window size, §8).
- **2026-08-25** — M1 pilot driver built (`data/products/pilot.py`,
  Fable GO-WITH-FIXES, all fixes applied); offline-tested, suite 164
  green. Live-confirmed (not assumed) the real IMERG URL template and
  MRMS retention depth; corrected the design doc's IMERG latency
  assumption (~11 months observed, not ~3.5); pinned two real,
  independently wet-confirmed pilot events. The live fetch itself
  awaits Marston's explicit go-ahead (download-permission rule).
- **2026-08-25** — Roadmap created at Marston's direction ("have a
  roadmap and follow that in the development until there is a need for
  deviation — be agile"); supersedes the session plan's sequencing
  section as canonical.
- **2026-08-25** — GOES deferred + decomposed: og's sweep exporter
  cannot represent real-field truth (seed-regenerated digest
  validation) and no honest lightweight curvilinear→rectilinear exact
  reference exists. Field structure ← IMERG+MRMS; geometry ← og
  analytic curvilinear sweeps; real-radiance GOES ← og roadmap. See
  ARCHITECTURE.md §5.
- **2026-08-24** — Tier B = IMERG + MRMS: MRMS added (independent radar
  lineage, deliberate scope growth, Erin flag); ERA5 evaluated and
  rejected on science (model-generated precipitation). Schema 0.5
  (`product-self-reference`) introduced.
