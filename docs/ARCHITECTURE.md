# TerraRoute architecture: data flow, geometries, schema, gates

Companion to [VERIFICATION_MAP.md](VERIFICATION_MAP.md): that document maps
each claim to its enforcing code and proving test; this one shows how the
pieces fit together, so a reviewer can locate any component before
verifying it. Diagrams are Mermaid and render on GitHub.

## 1. System data flow: both evidence tiers

```mermaid
flowchart TD
    subgraph TierA["Tier A - analytic truth"]
        AF["Manufactured fields<br/>(affine, wave, front, pulse)<br/>terraroute/manufactured.py"]
        AR["Closed-form cell means<br/>= exact reference"]
        AF --> AR
    end

    subgraph TierB["Tier B - real products, never truth"]
        IM["GPM IMERG daily<br/>GES DISC + Earthdata token<br/>products/imerg.py"]
        MR["NOAA MRMS hourly QPE<br/>public AWS bucket<br/>products/mrms.py"]
        CW["crop_window + TierBEvent<br/>products/common.py"]
        REF["Exact overlap-average<br/>self-reference<br/>(independent of candidates)"]
        IM --> CW
        MR --> CW
        CW --> REF
    end

    OPS["Candidate operators<br/>nearest / bilinear / conservative<br/>terraroute/manufactured.py"]
    AR --> OPS
    REF --> OPS

    EXP["Sweep export (schema 0.6; 0.7 for the estates)<br/>manifest + labels.arrow + pairs/*.nc<br/>TierBSweepWriter / make_manufactured_plan_outcomes / EstateWriter"]
    OPS --> EXP

    RD["SweepExportReader<br/>data/contract.py<br/>fail-closed validation"]
    EXP --> RD

    FEAT["Field features from the SOURCE field<br/>compute_field_features(coarse)<br/>(never from the reference; fixed 2026-09-02)"]
    RD --> FEAT

    MDL["Model ladder<br/>lookups, rules, GAM, HGB, CNN<br/>+ conformal intervals<br/>+ applicability envelope"]
    FEAT --> MDL

    EVAL["Evaluation gates<br/>H1 vs strongest baseline (lookup), per family<br/>Tier B budget vector: accuracy + conservation<br/>SBS/VBS, event-block bootstrap, power"]
    MDL --> EVAL
```

The `reference_provenance` column travels with every row
(`analytic-exact` family for Tier A, `product-self-reference` for Tier B)
and is the mechanism that keeps the two tiers' accuracy statistics from
ever pooling in H1/H2 aggregates, so group by it, always.

## 2. The three Tier B event geometries

```mermaid
flowchart LR
    subgraph Shifted["PRIMARY - shifted (factor 1)"]
        N1["Native product cells<br/>= source"]
        T1["Half-cell-offset target<br/>(anchored outer edges,<br/>CF bounds recorded)"]
        R1["Reference = exact overlap<br/>average of 4 native cells"]
        N1 --> T1
        N1 --> R1
    end

    subgraph Recon["SECONDARY - reconstruction (factor >= 2)"]
        N2["Native product cells<br/>= reference"]
        C2["Exact block-average<br/>= source (declared)"]
        N2 --> C2
        C2 -->|"candidates upsample back"| N2
    end

    subgraph Unnested["SENSITIVITY - unnested (coprime ratio, 4:3 in tests)"]
        N3["Native product cells<br/>= reference"]
        C3["Exact overlap-average on<br/>interpolated coarse edges<br/>= source (declared)"]
        N3 --> C3
        C3 -->|"candidates regrid back"| N3
    end
```

- **Shifted** is defect-4-clean: nothing is destroyed before the measured
  transformation, so discrepancy is method-attributable. The conservative
  candidate *coincides with the reference operator by construction* here;
  its rows are written but marked `accuracy_discrimination =
  "vacuous-exact-agreement"`, asserted at write time, never assumed.
- **Reconstruction** measures aggregation loss (a common floor across
  methods) *plus* method error: absolute values overstate
  method-attributable error, method differences remain meaningful. Labeled
  a sensitivity layer in the manifest notes; report separately. Under
  nested integer upsampling the conservative operator is bit-identical to
  nearest, so the method choice here is nearest-vs-bilinear.
- **Unnested** (schema 0.6) coarsens by a coprime ratio, 4:3 in the
  tests, so some native cells straddle two source cells and conservative
  stops coinciding with nearest. It is a controlled construction. The
  IMERG and MRMS lattices nest at 10:1, so it models the
  non-commensurate case rather than the product pair. Coarsening pairs
  carry `conservation_defect_block_<method>`, one signed value per
  source cell, and `conservation_block_valid_area_<method>`, the area of
  each source cell under the target cells the method scored, zero where
  it scored none and the weight of every finite defect. On unnested rows
  the scalar `conservation_defect_rel` is that map's L1 under the stored
  weight, so it can be rebuilt from the pair, while shifted rows keep
  the domain total (ATBD Section 6.2). The pilot emits shifted and
  factor-2 events only.
  The September selectors pick coarsening rows by
  `resolution_ratio != 1.0`, which would pool unnested rows with nested
  ones, so key them on `src_grid_kind` before wiring the pilot.
- **Decision content (review finding, 2026-09-02):** because the
  conservative candidate coincides with the shifted reference by
  construction and bilinear beats nearest trivially there, the shifted
  layer carries no routing decision and is excluded from every rung
  evaluation (`evaluate_tierb_routing(reconstruction_only=True)`). All
  Tier B model results therefore come from the reconstruction layer;
  describe Tier B as a sensitivity layer, not a defect-4-clean primary.
- **Feature provenance:** every pre-execution feature is computed from
  `coarse` on the source grid (the block-averaged field for
  reconstruction), never from `reference`. Before 2026-09-02 the writer
  used the reference, which leaked the fine truth's texture into
  reconstruction features.
- Aggregation-direction events (native → coarser) remain
  **unrepresentable**. Schema 0.6 admits a rectilinear source coarser
  than its target at one ratio and still refuses a source finer than its
  target. Admitting aggregation would be a later deliberate schema
  conversation, not an ingestion-side relaxation.

## 3. Schema / provenance ladder

```mermaid
flowchart LR
    S2["0.2<br/>34 cols<br/>analytic-exact,<br/>numeric-highres"]
    S3["0.3<br/>+ curvilinear<br/>sources"]
    S4["0.4<br/>+ accuracy_discrimination col<br/>+ 2 analytic provenance values"]
    S5["0.5<br/>+ product-self-reference<br/>(terraroute-originated)"]
    S6["0.6<br/>+ unnested geometry<br/>(coarser rectilinear source,<br/>one ratio, CF bounds)<br/>+ conservation_defect_block_*<br/>+ conservation_block_valid_area_*"]
    S2 --> S3 --> S4 --> S5 --> S6
```

Version gating is strict in both directions: a newer provenance value in
an older export is malformed, not forward-compatible; every version's
allowed set is exactly what existed when it was current. 0.2–0.4 mirror
omni-gridder PRs; 0.5 and 0.6 are terraroute-originated bumps, and 0.2
to 0.5 keep rejecting a non-nested pair.

## 4. Evaluation gate flow: how a claim earns its way into the report

```mermaid
flowchart TD
    GEN["Generate events<br/>(train / validation / calibration / test<br/>split by event, family-grouped for Tier B<br/>- no leakage)"]
    DV{"Decision-value gate<br/>(validation only):<br/>rank reversals? oracle gap?"}
    STOP["stopped_before_model_fit<br/>- recorded, not hidden"]
    FIT["Fit model + conformal calibration<br/>(lookups, rules, GAM, HGB, CNN)"]
    FREEZE["Freeze H1-H4 thresholds + both budgets<br/>frozen.py::FROZEN (owner-accepted 2026-09-02)<br/>H4 threshold selected on validation only<br/>terraroute-select-threshold"]
    TEST["terraroute-test-open<br/>OPENED ONCE<br/>refuses without: frozen threshold set,<br/>--i-am-the-owner, fresh --out-dir"]
    H1{"H1 skill vs strongest<br/>baseline - bootstrap CI<br/>excludes zero?"}
    H2{"H2 calibration +<br/>abstention?"}
    ROUTE{"H4 routing - only at<br/>matched coverage vs<br/>SBS + incumbent"}
    CLAIM["Supported claim<br/>(grouped by provenance)"]
    NULLR["Null / boundary result<br/>- reported as-is"]

    GEN --> DV
    DV -->|fails| STOP
    DV -->|passes| FIT
    FIT --> FREEZE
    FREEZE --> TEST
    TEST --> H1
    H1 -->|yes| H2
    H1 -->|no| NULLR
    H2 --> ROUTE
    ROUTE -->|gates pass| CLAIM
    ROUTE -->|gates fail| NULLR
```

A disclosed, owner-authorized second pass over the same frozen test rows
(`terraroute-test-open --second-look`) is allowed exactly once, for
statistics the first pass did not produce, and never relaxes a threshold;
see section 8 below.

Sample size is power-justified by simulation of the *identical* bootstrap
procedure (`terraroute/power.py`): ~300 test events reach 80% power at the
pilot's own effect size; the design uses 500 (~97%). Routing comparisons
use the algorithm-selection standard single-best/virtual-best framing with
a coverage-comparability guard (undefined rather than biased when a
baseline couldn't resolve every event).

## 5. The GOES decision (2026-08-25): deferred and decomposed

Real-radiance GOES as a third self-reference product was scoped against
omni-gridder's actual code and found to require two deep pieces at once:
a new real-field provenance mode in og's sweep exporter (whose validator
regenerates the analytic suite from seed parameters and digest-matches, so
real fields are structurally unrepresentable), and an exact
curvilinear-to-rectilinear reference operator (spherical polygon clipping,
og-core geometry; no honest lightweight version exists, unlike the
regular-grid overlap average that made IMERG/MRMS a 40-line operator).

Decision: **defer real-radiance GOES; decompose its scientific role.**
Field-structure realism comes from two real precipitation products
(IMERG satellite-merge + MRMS radar mosaic, independently derived
lineages). Transformation-geometry rigor comes from omni-gridder's
existing analytic-truth sweeps over curvilinear sources with exact
references. Real-radiance GOES self-reference is recorded as og roadmap
work for the publication track, with the blocking reason stated plainly.
The reduction is recorded through the proposal's own manifest-reduction
mechanism, not silently.

## 6. Where things live

| Concern | Path |
|---|---|
| Contract + schema versions | `src/terraroute/data/contract.py` |
| Tier A benchmark + operators | `src/terraroute/manufactured.py` |
| Tier B ingestion | `src/terraroute/data/products/` |
| Tier B pilot driver (M1) | `src/terraroute/data/products/pilot.py` (CLI: `terraroute-pilot`) |
| Splits / budgets / policy / gates | `src/terraroute/{split,budgets,policy,opportunity}.py` |
| Evaluation + SBS/VBS + bootstrap | `src/terraroute/evaluation.py` |
| Power analysis | `src/terraroute/power.py` (CLI: `terraroute-power`) |
| MVP runner (gates end-to-end) | `src/terraroute/mvp.py` (CLI: `terraroute-mvp`) |
| Fixture reproducibility | `tests/fixtures/generate_fixtures.py` (`--check`) |
| Claim → code → test map | `docs/VERIFICATION_MAP.md` |
| Tier B screening budgets | `src/terraroute/tierb_budgets.py` |
| Tier B rung 4 (small CNN) | `src/terraroute/tierb_cnn.py` |
| Applicability envelope (wired into both tiers' routing policy) | `src/terraroute/applicability.py` |
| Frozen H1-H4 thresholds and both tiers' budgets, one immutable record | `src/terraroute/frozen.py` |
| H4 probability-threshold selection on validation only | `src/terraroute/threshold_selection.py` (CLI: `terraroute-select-threshold`) |
| One-time held-out test-set open, refuses without the frozen threshold, the owner flag, and a fresh output directory | `src/terraroute/test_open.py` (CLI: `terraroute-test-open`) |
| Report figures and tables consumed by the capstone report (added 2026-09-03; source PNGs also embedded in `docs/ATBD.md` Section 11.7) | `report_figures.py` (CLI: `terraroute-report-figures`); rendered output in `docs/figures/` |
| Full-scale Tier B fetch driver (M2 gap closed 2026-09-03): reruns the frozen event lists through the pilot ingestion path and freezes the split | `src/terraroute/data/products/full_scale.py` (CLI: `terraroute-fetch-full-scale`) |
| Grid-resolution helpers shared by Tier A/B feature computation and the CNN rung, split out of the removed legacy synthetic generator | `src/terraroute/data/grid_ops.py` |
| Course-safe sample builder for graders: regenerates Tier A fresh, copies real Tier B manifests/labels/splits (no `pairs/*.nc`), copies the real M3/M4 result reports | `src/terraroute/course_sample.py` (CLI: `terraroute-course-sample`); output in `data/course_sample/` |
| Minimal test-only sweep export writer, replacing the removed legacy `SyntheticSweepWriter` for contract-round-trip tests | `tests/sweep_fixtures.py` |
| OpenMP thread budget for every `HistGradientBoosting` fit (Tier A model, Tier B GB rung, uncertainty MVP): scaled to the training-row count, never above the CPUs or OpenMP limit already in force, capped by `TERRAROUTE_MAX_FIT_THREADS` (added 2026-10-25) | `src/terraroute/compute_threads.py` |
| Six executed, PDF-exported rubric notebooks, one per AAI-590 Deliverable 2 project element, running only against `data/course_sample/` | `notebooks/` (see `notebooks/README.md` and `README.md`'s "Rubric map") |

## 7. Budgets, baselines, and applicability (added 2026-09-02)

```mermaid
flowchart LR
    LAB["labels.arrow row<br/>rmse, conservation_defect_rel"]
    SCALE["add_tierb_accuracy_scale<br/>reference_scale from pairs/*.nc fine_truth<br/>accuracy_error = rmse / scale"]
    JP["add_tierb_joint_pass<br/>accuracy <= budget AND<br/>(not extensive OR conservation <= budget)"]
    VIO["evaluate_tierb_violations<br/>per policy: violation, avoidable, oracle pass"]
    LAB --> SCALE --> JP --> VIO

    CAL["calibration features"]
    APP["ApplicabilityModel<br/>robust-standardized kNN distance<br/>finite-sample LOO threshold<br/>unseen-category + constant-feature vetoes"]
    OUT["applicability high / low<br/>execute / validate_first"]
    CAL --> APP --> OUT
```

Tier A's H1 comparator is now `evaluation.lookup_baseline_predictions`
(method → family → source size → resolution band, finest key with ≥3
training rows), and `evaluate_outcome_predictions` reports skill against
the stronger of that lookup and the per-method mean, broken out per
family. The 2026-09-02 tables in `VERIFICATION_MAP.md` §10.1 are the
current evidence; the rung 2/3 numbers recorded in `ROADMAP.md` M3 are
superseded.

## 8. Evaluation protocol as executed

**Split structure.** Both tiers carry four buckets: train, validation,
calibration, and test. Tier A splits at the event level
(`terraroute/split.py::split_by_event`, seeded 60/20/20 into
train/calibration/test), then carves a validation partition out of train
(`split.py::subdivide_train_events`, 25 percent): 2,500 events, seed 0,
became 1,125 train / 375 validation / 500 calibration / 500 test. Tier B
splits by whole `(product, region, season)` family, never by individual
config, so two geometry variants of the same real observation or two
nearby-season events from the same product and region can never land in
different buckets (`data/family_split.py::freeze_family_split` for the
original train/calibration/test cut, `subdivide_train_split` for the
validation carve-out, both run via the `terraroute-freeze-validation` CLI).
As frozen 2026-09-02: 14 train / 5 validation / 6 calibration / 7 test
families for each of MRMS and IMERG.

**Frozen thresholds.** Every H1-H4 threshold and both tiers' screening
budgets live in one immutable record, `terraroute/frozen.py::FROZEN`,
accepted by Marston 2026-09-02 (values and reasoning: `VERIFICATION_MAP.md`
§11; scientific basis: `ATBD.md` §11). The one field filled in after the
rest, `h4_probability_threshold`, is chosen on the Tier A validation split
only, by `terraroute-select-threshold`, which prints a coverage sensitivity
table but never writes `frozen.py` itself; the owner records the chosen
value there by hand. No threshold reached the 80 percent automatic-coverage
target on validation, so the value frozen is 0.50, explicitly flagged as
below that target (the maximum reachable was 0.635).

**The one-time test open, plus the disclosed second look.** The held-out
test split opens exactly once. `terraroute-test-open` refuses to run at all
unless the frozen H4 threshold is set, `--i-am-the-owner` is passed, and
`--out-dir` points at a directory that does not yet exist
(`terraroute/test_open.py::check_test_open_allowed`). Marston ran it once,
at 05:22 UTC-5 on 2026-09-03 (`runs/test-open-2026-09-03/`). One recorded
prior exposure predates that open and is disclosed in every test-open output
directory: on 2026-08-28, aggregate regret metrics for the three fixed
methods (not any fitted model, not per-config rows) were briefly computed
against the test split while building rung 1, caught before commit, and
ruled by Fable to carry zero contamination for that zero-parameter,
physics-determined rung; the fixed-method baseline numbers are nonetheless
recorded as a second look for those three methods specifically, not a first
one (`ROADMAP.md`, 2026-08-29 change-log entry). Later on 2026-09-03,
Marston authorized one further disclosed second pass over the same frozen
test rows, via `terraroute-test-open --second-look`
(`runs/test-open-2026-09-03-second-look/`), to compute only the two
statistics the first pass had not produced: the Tier A whole-family holdout
(H3) and the Tier B H1 predicted-error statistic. No threshold, budget, or
model changed for that pass. Full verdicts: `VERIFICATION_MAP.md` §12
through §12.4; `ATBD.md` §11 and §11.6.

## Ecosystem Integration Seam (`terraroute.advisor.v1`)

As a standalone MIT-licensed package, TerraRoute is designed to plug **upstream** of deterministic Earth-system regridding engines and workflow orchestrators without coupling to any single host implementation.

```mermaid
flowchart LR
    REQ["AdvisoryRequest<br/>Source/dst topology, CRS/datum, 6-class quantity,<br/>4 metric feature blocks, explicit tolerances"] --> VETO["Support & CRS/Datum<br/>Refusal Gate"]
    VETO --> RANK["Calibrated Error Model +<br/>CQR 90% Upper Bound +<br/>OOD Applicability Envelope"]
    RANK --> RESP["AdvisorResponse<br/>Ranked proposals + predicted_risk in [0,1]<br/>or decision = validate_first"]
    RESP --> HOST["Host Engine Registry<br/>(sole execution-licensing authority)"]
    RESP --> LEDGER["Immutable Forecast-Before-Score<br/>Ledger (model & cal SHA-256)"]
    HOST -.->|"offline binary violation {0,1}"| LEDGER
```

Key contract invariants for host-engine adapters (planned as Wave 2 software work in `ZENITH_ROADMAP.md` §10):

1. **Advisor ranks; host engine licenses.** Proposals returned by TerraRoute never authorize execution of an operator the host engine's own registry refuses or has not licensed.
2. **Pre-execution inputs only.** `AdvisoryRequest` supplies source/destination geometry, CRS/datum metadata, vector frame indicators, bounds provenance, quantity class, pre-execution metric features (plus optional source field array and validity mask), pre-apply weight diagnostics, and explicit user tolerances - never the reference field.
3. **`validate_first` preserves ranked context.** Rather than dropping candidate details on abstention, `terraroute.advisor.v1` returns `decision: "validate_first"` alongside ranked candidates, calibrated upper bounds, and `applicability_reasons` so the host or scientist can decide whether to validate interactively or refuse execution.
4. **Probability-based Forecast-Before-Score ledger.** Every prediction records immutable `predicted_risk in [0, 1]`, `model_sha256`, `calibration_record_sha256`, and `predicted_at` *before* execution. Offline verification appends binary tolerance-violation outcomes `{0, 1}` with `measured_at >= predicted_at` for Brier and empirical-coverage drift monitoring; continuous ratios such as `rmse / tolerance` must not be substituted directly into the Brier monitor.
5. **Incremental discrepancy vs. source error.** TerraRoute predicts the incremental discrepancy added by the grid transformation, which is physically distinct from propagating pre-existing source observational variance (`W Sigma W^T`). Host engines should expose those two quantities separately in output metadata.
6. **MIT / GPL isolation.** Runtime advisory modules remain MIT-licensed with zero copyleft imports; reference engines run strictly as optional external benchmark subprocesses in isolated verification environments.
