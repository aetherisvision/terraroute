# Wave-1 Operational Execution Ledger (Stages E1 and E2–E4a)

## 1. Purpose and Scope

This ATBD supplement records the operational cloud execution pipeline, verified live-archive adaptations, pinned estate manifests, and pre-preregistration validation results for **Wave 1 (AMS *AIES*)** running in the dedicated GCP project `aetherisvision-terraroute` (`us-central1`, Artifact Registry `terraroute-wave1/runner`, Vertex AI Spot `n2-standard-16` / T4 GPU). Every Stage E1 and Stage E2–E4a run is strictly anchored to the frozen Stage E0 holdout manifest (`data/holdout/holdout-wave1.json`, SHA-256 `007924780b77b0775e42e2753e6877d2e14b91186b853878ba8564c4fce5904f`, verified in `docs/atbd/wave1-holdout-prereg.md`). No held-out rows are opened during Stages E1–E4a.

```mermaid
flowchart LR
    E0["Stage E0<br/>Frozen Holdout Manifest<br/>data/holdout/holdout-wave1.json"] --> E1["Stage E1<br/>Vertex Spot Sharded Estates<br/>gs://av-terraroute-wave1-data/estates/wave1/"]
    E1 --> E2["Stage E2-E4a<br/>Multi-Seed GBDT + H4 Envelope<br/>(train & validation splits only)"]
    E2 --> E4B["Stage E4b<br/>Frozen Preregistration<br/>& Locked NRMSE Tolerances"]
    E4B --> E5["Stage E5<br/>Single Confirmatory Vertex Run<br/>(one-shot holdout evaluation)"]
    E5 --> CONF["Confirmatory Archive<br/>gs://av-terraroute-wave1-confirmatory/"]
    CONF --> AIES["Issue #19<br/>AMS AIES Manuscript"]
```

---

## 2. Stage E1 Estate Generation and Live-Archive Adaptations

Stage E1 is executed by `scripts/run_wave1_e1.py::main` via `vertex/submit_spot.py::build_job_spec` and `vertex/run_job.sh`, writing sharded Schema `0.8` Parquet/HDF5 estates (`< 500` GCS objects per estate) to `gs://av-terraroute-wave1-data/estates/wave1/<regime>/` using stdlib HTTP uploads (`scripts/run_wave1_e1.py::upload_directory_to_gcs`) with a fresh GCE metadata OAuth2 access token (`scripts/run_wave1_e1.py::fetch_metadata_access_token`) requested immediately prior to upload so multi-hour runs never fail on the 60-minute token TTL.

Three operational archive adaptations were verified against live 2020–2025 federal archives:

1. **NCEP Stage IV daily `.tar` extraction (`scripts/run_wave1_e1.py::make_stage4_tar_opener`):** NOAA `water.noaa.gov` serves Stage IV source files as daily bundles (`ncep_stage_iv_source_files_YYYYMMDD.tar`) containing `conus_YYYYMMDD_24h.grb2` (from July 2020 onward) or gzipped GRIB1 `.grb.gz` (January–June 2020). The opener caches each daily `.tar` on local SSD, extracts the CONUS GRIB member as raw bytes, decompresses `.gz` members transparently, and lets `src/terraroute/data/products/hrrr_stage4.py::decode_stage4_grib2` fail closed on legacy pre-July-2020 GRIB1 payloads (`211 / 240` events ingested cleanly).
2. **JPL MUR SST v4.1 exact-day CMR granule disambiguation (`scripts/run_wave1_e1.py::make_mur_cmr_opener`):** Because MUR SST daily granules span `21:00 UTC` (day $d - 1$) to `21:00 UTC` (day $d$), a full-day UTC CMR temporal query returns two consecutive overlapping granules. `make_mur_cmr_opener` selects the unique granule whose `title` prefix matches `YYYYMMDD`, achieving `180 / 180` (`0` skipped) NASA Harmony regional subsets authenticated via Secret Manager (`scripts/run_wave1_e1.py::fetch_secret_payload` -> `OG_SOURCE_NASA_EARTHDATA_TOKEN`).
3. **NOAA HRRR `.idx` byte-range ingestion (`scripts/run_wave1_e1.py::run_hrrr`):** Pulls 10-m `UGRD`/`VGRD` (`uvRelativeToGrid = 1`) and `DSWRF` (`flux_extensive`) via coalesced HTTP byte ranges (`240 / 240` events, `0` skipped).

### 2.1 Stage E1 GCS Estate Inventory (`gs://av-terraroute-wave1-data/estates/wave1/`)

| Regime | Events Succeeded / Selected | Cases Written (Active / Dry-Flat) | Sharded GCS Objects | Estate `manifest.json` SHA-256 | Status |
|---|---|---|---|---|---|
| `hrrr` | `240 / 240` (`0` skipped) | `2,880` (`2,226` / `654`) | `50` | `76095244db020807c2a7416ec8429beffa820a523fa098281a249e006876bc20` | Complete |
| `stage4` | `211 / 240` (`29` pre-GRIB2 skipped) | `1,266` (`779` / `487`) | `25` | `0ad7ee346441ebfd3d54fc20d7feb0ef18c55d24cb077cddbf4e119070b94a6a` | Complete |
| `mrms` | `420` stratified target events | Expanded `K_g >= 30` (`60` val families) | Sharded (`< 500`) | `80983e10e4d466d2531de51fc9ba84ae840179ef2db7c035270f639ec4a092ba` | Complete |
| `mur-sst` | `144` days × `3` coastal windows | Expanded `K_g >= 30` (`44` val families) | Sharded (`< 500`) | `8e182d0fa03f5ca52b1a6d0dfecadddf86abd6e1a6d349c31a025f1d7509ef41` | Complete |
| `satellite-swath` | `520` real GOES-16/18 (`498`) + VIIRS (`22`) | `520` (`51` val / `53` cal families) | `23` | `156e011344386afc3c8face183d30988337cdbf0c6b0931b61d38df59fed7e0a` | Complete |
| `tier-a-v2` | `20,160` stratified analytic cases | `20,160` (`60,480` label rows) | `164` (`2` label shards + `158` pair shards) | `b41b84fa6b69d22c1a31d04ee3935f69fb2b488473a234fe6005b3c2801f841d` | Complete |

### 2.2 Pre-Freeze Estate Expansion (Calibration Family Floor & Satellite Regime)

Before freezing Stage E4b (`wave1_aies_preregistration.json`), every declared estate must satisfy `WAVE1_MIN_CALIBRATION_FAMILIES = 30` (`src/terraroute/study/preregistration.py::WAVE1_MIN_CALIBRATION_FAMILIES`) with margin across both validation and calibration splits:

1. **MRMS (`mrms`) expansion (`src/terraroute/study/estates/mrms_scaleup.py::wave1_monthly_family`, `scripts/run_wave1_e1.py::DEFAULT_MRMS_TARGET_EVENTS`):** Uses monthly `(product, region, YYYY-MM)` family grouping in `src/terraroute/study/estates/mrms_scaleup.py::cases_for_hour_wave1` (preserving synoptic decorrelation across calendar months while leaving Study 1 `src/terraroute/study/estates/mrms_scaleup.py::family` untouched) and raises the default MRMS target count to `420` stratified 2020–2025 events (`src/terraroute/data/products/hrrr_stage4.py::WAVE1_MAX_SYNOPTIC_EVENTS = 500`), guaranteeing `>= 36` validation families and `>= 30` calibration families even under a 20% archive-gap drop rate.
2. **JPL MUR SST v4.1 (`mur-sst`) expansion (`src/terraroute/study/estates/mur_sst_cases.py::build_mur_sst_cases`, `scripts/run_wave1_e1.py::_stratified_mur_days`, `scripts/run_wave1_e1.py::DEFAULT_MUR_SST_TARGET_DAYS`):** Uses `wave1_monthly_family` across the 3 development coastal windows (`2020–2025`, 72 months = `216` monthly families) and orders `_stratified_mur_days(2020, 2025)` month-first (`144` days: 15th and 5th of every month, all `<= 2025-12-15` outside the 7-day buffer before held-out year `2026`), yielding `132` train, `44` validation (`>= 35`), and `40` calibration (`>= 30`) families without touching any held-out block or date in `data/holdout/holdout-wave1.json`.
3. **Real NOAA GOES-16/18 ABI & NOAA-20 VIIRS (`satellite-swath`) regime (`src/terraroute/study/estates/satellite_swath.py::ingest_satellite_swath_cases`, `src/terraroute/study/estates/satellite_swath.py::write_satellite_swath_estate`, `scripts/run_wave1_e1.py::run_satellite_swath`):** Ingests real public-domain NOAA GOES-16/18 ABI Band 13 Clean IR (`ABI-L2-CMIPC`, `M6C13`, 2 km CONUS from `noaa-goes16` 2020–2025 & `noaa-goes18` 2023–2025) and NOAA-20 VIIRS Band I5 Thermal IR (`VIIRS-I5-SDR` + `VIIRS-IMG-GEO-TC`, 375 m from `noaa-nesdis-n20-pds` 2021–2025) over `Wave1HoldoutGuard`-verified coastal/CONUS development windows at `64x64`–`128x128` resolution into a sharded Schema `0.8` estate (`< 500` GCS objects). Monthly `(satellite, region, YYYY-MM)` families (`wave1_monthly_family`) split via `assign_split` yield `>= 40` validation families and `>= 30` calibration families with zero held-out `test` rows in E1–E4a, wired through Stage E1, Stage E2–E4a (`scripts/run_wave1_e2_train.py::DEFAULT_REGIMES`), Stage E4b (`scripts/freeze_wave1_e4b_preregistration.py::DEFAULT_REGIMES`, `src/terraroute/study/preregistration.py::WAVE1_SYNTHETIC_EXTENDED_ESTATES`), and Stage E5 (`scripts/run_wave1_e5_confirmatory.py::DEFAULT_REGIMES`).

---

## 3. Stage E2–E4a Training, Constrained Routing, and H4 Envelope Calibration

Stage E2–E4a is executed by `scripts/run_wave1_e2_train.py::train_and_validate_regime` strictly on the `train` and `validation` splits loaded via `src/terraroute/study/features/frame.py::load_ladder_frame` (`include_schema_08_columns=True`):

1. **Multi-seed Quantile GBDT (`src/terraroute/study/baselines/gradient_boosting.py::QuantileBoostedModel`):** Fits 3 seeds (`0, 1, 2`, `max_iter=200`) on `train` for `(q10, q50, q90)` of dimensionless `nrmse` (using pre-execution `scale_src`).
2. **Physics-Prior Constrained H1 Routing (`src/terraroute/study/baselines/physics_rule.py::admissible_row_mask`, `src/terraroute/study/baselines/physics_rule.py::score_constrained_choice`):** Before picking `argmin q50`, physically inadmissible candidate rows (such as non-conservative operators on `flux_extensive` fields or unrotated scalar winds) are masked to `+\infty`. Validation H1 comparison is restricted to non-vacuous complete configs where both the GBDT choice and `src/terraroute/study/baselines/physics_rule.py::wave1_physics_rule` have scorable rows (excluding shifted `flux_extensive` configs whose vacuous `conservative` self-reference row is filtered by Schema `0.8`).
3. **Train-Anchored `NRMSE` Tolerance Grids (`src/terraroute/study/calibration/tolerance_levels.py::wave1_nrmse_tolerance`):** Derived strictly from `train` split distributions for downstream Stage E4b preregistration locking.
4. **3-Part H4 Applicability Envelope (`src/terraroute/study/envelope/ensemble_spread.py::ThreePartApplicabilityEnvelope`):** Calibrated on `train` + `validation` family blocks (`alpha = 0.10`) using deterministic CRS/datum/vector vetoes, Ledoit-Wolf shrinkage Mahalanobis distance, and multi-seed epistemic ensemble spread.

### 3.1 Stage E2–E4a Validation Scoreboard (`gs://av-terraroute-wave1-data/models/wave1/`)

| Regime | Train / Val Rows (Families) | Val Configs (`H1`) | Feasibility | Zero-Regret Rate (GBDT vs. Physics) | Mean Regret (GBDT vs. Physics) | Mean `NRMSE` (GBDT vs. Physics) | Recommended E4b `NRMSE` Tolerances |
|---|---|---|---|---|---|---|---|
| `hrrr` | `4,862 / 1,768` (`143 / 52`) | `572` | `100.0%` | `90.9%` vs. `77.3%` | `0.000277` vs. `0.04329` (`156x` lower) | `0.0606` vs. `0.1036` (`-41.5%`) | `[0.024, 0.20, 0.34]` |
| `mur-sst` | `3,168 / 1,056` (`132 / 44`) | `352` | `100.0%` | `100.0%` vs. `50.0%` | `0.0` vs. `0.00851` | `0.0229` vs. `0.0314` (`-27.1%`) | `[0.015, 0.039, 0.08]` |
| `stage4` | `2,091 / 731` (`93 / 33`) | `215` | `100.0%` | `100.0%` vs. `100.0%` | `0.0` vs. `0.0` | `0.0765` vs. `0.0765` | `[0.0048, 0.21, 0.39]` |
| `mrms` | `3,570 / 1,292` (`153 / 60`) | `380` | `100.0%` | `100.0%` vs. `100.0%` | `0.0` vs. `0.0` | `0.0320` vs. `0.0320` | `[0.05, 0.15, 0.30]` |
| `satellite-swath` | `936 / 306` (`156 / 51`) | `102` | `100.0%` | `67.6%` vs. `49.0%` | `0.000334` vs. `0.000108` | `0.0773` vs. `0.0770` | `[0.018, 0.12, 0.19]` |
| `tier-a-v2` | `36,276 / 11,871` (`12,092 / 3,957`) | `3,957` | `100.0%` | `87.9%` vs. `65.8%` | `0.000899` vs. `0.07600` (`85x` lower) | `0.2412` vs. `0.3163` (`-23.7%`) | `[0.28, 0.44, 0.63]` |

### 3.2 Stage E4b Preregistration Lock (Frozen 2026-12-31)

- **Frozen artifact:** `data/preregistration/wave1_aies_preregistration.json` (`data/preregistration/wave1_aies_preregistration.json.sha256`)
- **Preregistration SHA-256:** `afce4fcb03f38c6f5dbfec17fa3cfa73eb3cc83e97a2a970d1d2381357b93ef5`
- **Validation summary SHA-256:** `be12e871ae201c226da5b4e329da3b0c05421f14c18adfe5c735e84b29f20628`
- **Stage E0 Holdout SHA-256:** `007924780b77b0775e42e2753e6877d2e14b91186b853878ba8564c4fce5904f` (verified untouched prior to Stage E5).

---

## 4. Automated Verification Witnesses

- Offline Stage E1 runner tests: `tests/test_run_wave1_e1.py::test_stage4_tar_opener_extracts_conus_grib2`, `tests/test_run_wave1_e1.py::test_mur_cmr_opener_selects_exact_day_granule`, `tests/test_run_wave1_e1.py::test_tier_a_v2_cli_smoke_skip_upload`, `tests/test_run_wave1_e1.py::test_satellite_swath_cli_smoke_skip_upload_and_prefreeze_defaults`.
- Offline Stage E2–E4a runner tests: `tests/test_run_wave1_e2_train.py::test_list_and_download_gcs_prefix_skips_pairs_by_default`, `tests/test_run_wave1_e2_train.py::test_end_to_end_e2_train_and_h4_envelope_offline`, `tests/test_run_wave1_e2_train.py::test_satellite_swath_e2_train_and_h4_envelope_offline`.
- Offline satellite-swath estate & pre-freeze family math proofs: `tests/test_estates_satellite_swath.py::test_bdd_offline_ingest_and_sharded_estate_round_trip`, `tests/test_estates_satellite_swath.py::test_satellite_swath_schedule_family_math_exceeds_40_val_and_30_cal`, `tests/test_estates_satellite_swath.py::test_regression_mrms_prefreeze_validation_and_calibration_family_math`, `tests/test_estates_satellite_swath.py::test_regression_mur_sst_prefreeze_validation_and_calibration_family_math`.
- Structured bounded logging utility: `src/terraroute/logging_utils.py::configure_structured_logging` (`tests/test_logging_utils.py::test_configure_structured_logging_rotates_bounded_file`).
- ATBD path and symbol integrity audit: `scripts/check_atbd_currency.py::audit_repository`.
