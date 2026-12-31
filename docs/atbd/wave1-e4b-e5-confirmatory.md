# Stage E4b Preregistration Freezer and Stage E5 Confirmatory Runner (AMS *AIES*)

## 1. Architectural Boundary and Two-Phase Execution Flow

To preserve strict experimental separation between development/validation tuning and the single confirmatory evaluation for the unified **AMS *Artificial Intelligence for the Earth Systems* (*AIES*)** study, Stage E4b and Stage E5 are decoupled into two fail-closed CLI boundaries:

1. **Stage E4b Freezer (`scripts/freeze_wave1_e4b_preregistration.py::assemble_and_freeze_e4b`):** Locks scale-normalized `NRMSE` tolerance grids, Stage E1 estate `manifest.json` SHA-256 digests, calibration family counts ($K_g \ge 30$), and Stage E2–E4a model/envelope SHA-256 pins strictly *after* development/validation completes and *before* calibration or held-out evaluation begins.
2. **Stage E5 Confirmatory Runner (`scripts/run_wave1_e5_confirmatory.py::run_stage_e5_confirmatory`):** Verifies Study 1 immutability and the frozen Stage E4b preregistration SHA-256 *before* calibrating on `train` + `calibration` splits or opening a single held-out `test` row, evaluates `H1`, `H2`, `H3`, `H4`, and `H6a` plus the 5-rung ablation ladder and active/dry-flat stratification, writes the canonical confirmatory record once, and uploads it to GCS with a freshly fetched GCE metadata OAuth2 token.

```mermaid
flowchart TD
    E0["Stage E0 Frozen Holdout (data/holdout/holdout-wave1.json)"] --> E4B["Stage E4b Freezer (freeze_wave1_e4b_preregistration.py)"]
    E1["Stage E1 Estate Manifests & Split Metadata (Zero Test Rows)"] --> E4B
    E2["Stage E2-E4a Reports, GBDT Ensembles & H4 Envelopes"] --> E4B
    E4B -->|"freeze_wave1() + .sha256"| PREREG["Frozen Stage E4b Preregistration"]
    PREREG -->|"Phase A: Fail-Closed SHA-256 & Study 1 Guard"| E5A["Phase A Split Calibration (train + calibration Only)"]
    E1 --> E5A
    E2 --> E5A
    E5A -->|"Phase B: Disjoint Family Gate"| E5B["Phase B Held-Out Evaluation (H1, H2, H3, H4, H6a + 5-Rung Ladder)"]
    E5B -->|"write_wave1_confirmatory_record() + Fresh Metadata Token"| GCS["Immutable Confirmatory Record + .sha256 (ifGenerationMatch=0)"]
```

---

## 2. Stage E4b Anti-Leakage and Completeness Invariants

`scripts/freeze_wave1_e4b_preregistration.py` enforces four fail-closed invariants prior to invoking `src/terraroute/study/preregistration.py::freeze_wave1`:

1. **Zero Held-Out Access (`scripts/freeze_wave1_e4b_preregistration.py::assert_zero_held_out_leakage`):** Inspects Stage E1 manifests and Stage E2–E4a `e2_validation_report.json` payloads only; any confirmatory stamp or positive `test_rows` / `held_out_rows` counter raises `src/terraroute/study/preregistration.py::PreregistrationError`.
2. **Stage E0 Linkage and Post-Validation Gate (`src/terraroute/study/preregistration.py::ValidationGate`):** Verifies `data/holdout/holdout-wave1.json` via `src/terraroute/study/holdout_wave1.py::load_frozen_wave1`, sets `stage = "E4b"`, `validation_status = "completed"`, `calibration_started = False`, and records the deterministic `validation_summary_sha256` across all declared estates.
3. **Finite-Sample Calibration Support ($K_g \ge 30$):** Counts calibration families from frozen `split_assignments.csv` or `event_index.json` metadata (`scripts/freeze_wave1_e4b_preregistration.py::build_e4b_preregistration_payload`) and refuses any estate below `30` calibration families.
4. **Study 1 Immutability & Freeze-Once Verification:** Protects closed Study 1 directories with `src/terraroute/study/confirmatory_wave1.py::guard_study1_immutability`, cross-checks all estate and model digests via `src/terraroute/study/preregistration.py::cross_check_wave1`, writes canonical JSON once, and re-verifies on disk via `src/terraroute/study/preregistration.py::load_frozen_wave1_preregistration`.

---

## 3. Stage E5 Three-Phase Confirmatory Execution and Fresh-Token Upload

`scripts/run_wave1_e5_confirmatory.py` executes strictly in order:

- **Phase A — Preflight & Split-Conformal Calibration (Zero `test` Rows Opened):**
  1. Calls `src/terraroute/study/confirmatory_wave1.py::guard_study1_immutability` on the destination path and refuses overwriting any existing record.
  2. Verifies the frozen preregistration bytes, sidecar `.sha256`, CLI `--preregistration-sha256`, and Stage E0 holdout link in `scripts/run_wave1_e5_confirmatory.py::verify_and_load_preregistration`.
  3. Verifies every pinned GBDT pickle SHA-256 *before* deserializing bytes and checks every estate's H4 envelope SHA-256.
  4. Calibrates one-sided split-family CQR (`H2`), LTT/RCPS non-negative selective-risk margins (`H3`), and the 3-part H4 applicability envelope strictly on disjoint `train` and `calibration` splits.
- **Phase B — Single-Shot Held-Out Evaluation:**
  1. Opens `splits=("test",)` rows only after Phase A succeeds and rejects any family overlap with `train`, `validation`, or `calibration`.
  2. Evaluates all five locked rungs (`fixed`, `physics_rule`, `geostatistical`, `uncalibrated_ml`, `calibrated_terraroute`), resolving vacuous shifted `flux_extensive` self-reference drops deterministically via `scripts/run_wave1_e5_confirmatory.py::ensure_present_routing`, and runs `src/terraroute/study/confirmatory_wave1.py::evaluate_wave1_confirmatory`.
- **Phase C — Immutable Write & Fresh-Token Upload:**
  1. Emits canonical sorted-key JSON and `.sha256` once via `src/terraroute/study/confirmatory_wave1.py::write_wave1_confirmatory_record`.
  2. Immediately prior to upload, requests a fresh GCE metadata OAuth2 access token (`scripts/run_wave1_e5_confirmatory.py::fetch_metadata_access_token`) rather than reusing any startup download token, and uploads with create-only `ifGenerationMatch=0` (`scripts/run_wave1_e5_confirmatory.py::upload_file_to_gcs`).

---

## 3a. Stage E5 Held-Out Confirmatory Estate Ingestion

`scripts/run_wave1_e5_ingest_holdout.py` ingests and stages the 2026 held-out confirmatory estates (`tier-a-v2`, `hrrr`, `stage4`, `mrms`, `mur-sst`, and `satellite-swath` with 2026 GOES-19/GOES-18 ABI + NOAA-20 VIIRS) strictly *after* Stage E4b preregistration freezes:

1. **Fail-Closed Preregistration Gate (`scripts/run_wave1_e5_ingest_holdout.py::verify_preregistration_lock`):** Verifies `data/preregistration/wave1_aies_preregistration.json`, its `.sha256` sidecar, the caller's `--preregistration-sha256` pin, and the Stage E0 holdout link before performing any network fetch or file write.
2. **Held-Out Mirror Guard (`scripts/run_wave1_e5_ingest_holdout.py::Wave1ConfirmatoryGuard`):** Permits only registered `held_out_regions` ($\ge 400\text{ km}$ from every development block), only 2026 UTC timestamps, and `tier_a_v2_ranges` extrapolation draws (plus disjoint `tiera-v2-held-*` in-range seeds).
3. **Confirmatory Split & Upload (`scripts/run_wave1_e5_ingest_holdout.py::write_confirmatory_sharded_estate`):** Stamps `manifest.json["confirmatory"]["preregistration_sha256"]`, writes `split_assignments.csv` with `split = "test"` for every config after asserting 100% family disjointness from development, enforces `< 500` objects, and uploads to `gs://av-terraroute-wave1-data/estates/wave1-confirmatory/<regime>/` using a fresh GCE metadata OAuth2 token.

---

## 4. Automated Verification Witnesses

| Invariant | Witness in `tests/` |
| --- | --- |
| Offline end-to-end Stage E4b freeze, canonical SHA-256, and `cross_check_wave1` parity | `tests/test_wave1_e4b_preregistration.py::test_bdd_end_to_end_offline_freeze_verifies_all_pins` |
| Anti-leakage refusal of held-out `test` rows during Stage E4b freeze | `tests/test_wave1_e4b_preregistration.py::test_anti_leakage_refuses_reports_or_estates_touching_held_out_test_rows` |
| Stage E5 fail-closed preregistration SHA-256 mismatch before opening `test` rows | `tests/test_run_wave1_e5_confirmatory.py::test_bdd_fail_closed_preregistration_sha256_mismatch_before_opening_test_rows` |
| Full offline synthetic Stage E5 confirmatory run (`H1`–`H4`, `H6a`, 5-rung ladder, strata) | `tests/test_run_wave1_e5_confirmatory.py::test_bdd_full_offline_end_to_end_stage_e5_confirmatory_run` |
| Fresh GCE metadata OAuth2 token fetched right before `ifGenerationMatch=0` GCS upload | `tests/test_run_wave1_e5_confirmatory.py::test_fresh_metadata_oauth2_token_fetched_immediately_before_gcs_upload` |
| Stage E5 held-out ingest fail-closed preregistration lock & zero development overlap | `tests/test_run_wave1_e5_ingest_holdout.py::test_bdd_fail_closed_preregistration_sha256_mismatch_before_any_fetch_or_write` |
| Offline `tier-a-v2` held-out ingest round-trip into `load_ladder_frame(..., splits=("test",))` | `tests/test_run_wave1_e5_ingest_holdout.py::test_bdd_tier_a_v2_holdout_round_trips_into_load_ladder_frame_test_split` |
