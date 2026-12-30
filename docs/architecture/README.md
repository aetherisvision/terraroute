# TerraRoute System Architecture, Scientific Workflow & Provenance Traceability

This document provides the complete system architecture, end-to-end scientific workflow, anti-leakage controls, statistical model design, and module-to-evidence provenance map for **TerraRoute** (Wave 1, unified **AMS *Artificial Intelligence for the Earth Systems* (*AIES*)** publication scope). It is designed for external peer reviewers, operational Earth-system engineers, and automated audits to verify every data boundary, mathematical invariant, and cloud artifact from raw federal archive ingestion through single-shot confirmatory evaluation.

> **Core Scientific Invariant:** TerraRoute estimates the **incremental discrepancy and calibrated upper uncertainty bound contributed by a grid transformation**, never total observational or atmospheric error. Pre-execution features never read reference or truth fields, held-out manifests are append-only and opened once, and execution-licensing authority remains with the downstream host engine (`terraroute.advisor.v1`).

**Companion References:**
- **Execution Ledger & Live Wave-1 Inventory:** [wave1-execution-ledger.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-execution-ledger.md)
- **Interactive Transparency Audit Dashboard:** [wave1-transparency-dashboard.html](https://github.com/aetherisvision/terraroute/blob/main/docs/audit/wave1-transparency-dashboard.html)
- **Formal Algorithm Theoretical Basis Document (ATBD):** [docs/ATBD.md](https://github.com/aetherisvision/terraroute/blob/main/docs/ATBD.md) and [docs/atbd/README.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/README.md)
- **Study 1 Baseline Architecture & Geometries:** [docs/ARCHITECTURE.md](https://github.com/aetherisvision/terraroute/blob/main/docs/ARCHITECTURE.md)
- **Cloud Storage — Wave-1 Development & Estate Data:** [av-terraroute-wave1-data](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-data)
- **Cloud Storage — Wave-1 Immutable Confirmatory Archive:** [av-terraroute-wave1-confirmatory](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-confirmatory)

---

## 1. System Architecture Diagram

The diagram below maps the exact Python modules, storage boundaries, and operational cloud runners across TerraRoute's seven architectural layers. MIT/GPL license isolation is strictly enforced: no GPL packages are imported inside `src/terraroute/`.

```mermaid
flowchart TB
    subgraph L1["1. Federal & Satellite Data Ingestion (src/terraroute/data/products/)"]
        P_HRRR["hrrr_stage4.py<br/>NOAA HRRR 3 km LCC (.idx byte-range)<br/>NCEP Stage IV Polar Stereo (.tar/GRIB2)"]
        P_MUR["mur_sst.py<br/>JPL MUR SST v4.1 (NASA Harmony/CMR)<br/>Exact-day coastal windows"]
        P_MRMS["mrms.py & imerg.py<br/>NOAA MRMS QPE & NASA GPM IMERG"]
        P_INSITU["insitu_federal.py & asos.py<br/>USCRN / SURFRAD / ARS Micronets / ASOS"]
        P_COM["common.py & windows.py<br/>Cropping, QC & regional window defs"]
    end

    subgraph L2["2. Regridding & Distortion Operators (src/terraroute/study/operators/)"]
        O_PROJ["geographic.py & projected.py<br/>Rectilinear, LCC, Polar Stereo, LAEA<br/>Datum & PROJ.4 policy guards"]
        O_VEC["vector.py<br/>Earth-relative wind rotation<br/>(uvRelativeToGrid = 1)"]
        O_SAT["geos.py, parallax.py, swath.py, satellite.py<br/>GOES-18/19 ABI scan angles, CTH parallax,<br/>VIIRS bowtie swath & EWA/KDTree ops"]
        O_DIAG["diagnostics.py<br/>Weight-matrix & conservation diagnostics"]
    end

    subgraph L3["3. Schema 0.8 Sharded Estates & Anti-Leakage Gate"]
        HG["holdout.py & holdout_wave1.py<br/>HoldoutGuard (fail-closed overlap gate)"]
        HM["data/holdout/holdout-wave1.json<br/>Frozen Stage E0 SHA-256 manifest"]
        CONTRACT["data/contract.py<br/>Schema 0.8 reader, 6 quantity classes"]
        EST["study/estates/<br/>writer.py, tier_a_spectral.py, hrrr_stage4_cases.py,<br/>mrms_scaleup.py, mur_sst_cases.py, satellite_swath.py"]
    end

    subgraph L4["4. Pre-Execution Features & Multi-Seed Quantile GBDT"]
        FEAT["study/features/frame.py<br/>Metric-unit pre-execution features<br/>(zero reference/outcome leakage)"]
        GBDT["study/baselines/gradient_boosting.py<br/>QuantileBoostedModel (q10, q50, q90)<br/>Monotonic Chernozhukov rearrangement"]
        PHYS["study/baselines/physics_rule.py<br/>admissible_row_mask, PhysicalConstraints,<br/>score_constrained_choice (H1 regret)"]
        BASE["study/baselines/{additive,cnn,expected_error}.py<br/>GAM, CUDA multi-channel CNN,<br/>scalar geostatistical expected error"]
    end

    subgraph L5["5. Uncertainty, Conformal & Applicability Envelope"]
        CAL["study/calibration/<br/>upper_quantile.py, cqr.py (SplitFamilyCqr),<br/>hierarchical.py (K_g >= 30),<br/>risk_control.py (LTT/RCPS), tolerance_levels.py"]
        ENV["study/envelope/<br/>mahalanobis_ood.py (DeterministicVetoPolicy +<br/>Ledoit-Wolf Mahalanobis)<br/>ensemble_spread.py (ThreePartApplicabilityEnvelope)"]
    end

    subgraph L6["6. Lifecycle MLOps (src/terraroute/lifecycle/)"]
        STORE["store.py<br/>VersionedArtifactStore (SHA-256, non-pickle)"]
        DRIFT["drift.py<br/>DriftMonitor (PSI, KS, Wasserstein,<br/>sliding-window coverage collapse)"]
        RETRAIN["retrain.py<br/>RetrainingHarness (PromotionGates,<br/>atomic promotion & canary rollback)"]
    end

    subgraph L7["7. Operational Cloud Execution & Confirmatory Governance"]
        SPOT["vertex/submit_spot.py & run_job.sh<br/>Vertex AI Spot (aetherisvision-terraroute)"]
        E1["scripts/run_wave1_e1.py<br/>Stage E1 sharded estate generation"]
        E2["scripts/run_wave1_e2_train.py<br/>Stage E2-E4a GBDT + H4 training"]
        E4B["scripts/freeze_wave1_e4b_preregistration.py<br/>Stage E4b one-shot preregistration lock"]
        E5["scripts/run_wave1_e5_confirmatory.py<br/>Stage E5 single confirmatory run<br/>(confirmatory_wave1.py + Holm-Bonferroni)"]
        GCS_DATA[("GCS: av-terraroute-wave1-data<br/>Estates, models & envelopes")]
        GCS_CONF[("GCS: av-terraroute-wave1-confirmatory<br/>Immutable confirmatory record<br/>(ifGenerationMatch=0)")]
    end

    P_HRRR & P_MUR & P_MRMS & P_INSITU --> P_COM
    P_COM --> O_PROJ & O_VEC & O_SAT
    O_PROJ & O_VEC & O_SAT --> O_DIAG
    HM --> HG
    HG -->|"refuses held-out overlap"| EST
    O_DIAG --> EST
    CONTRACT --> EST
    EST -->|"train / val / cal / test shards"| GCS_DATA

    GCS_DATA -->|"train & val only"| FEAT
    FEAT --> GBDT & PHYS & BASE
    PHYS -->|"admissibility mask"| GBDT
    GBDT --> CAL & ENV
    FEAT --> CAL & ENV

    CAL & ENV --> STORE
    STORE --> DRIFT --> RETRAIN
    RETRAIN -->|"validated challenger"| STORE

    SPOT --> E1 & E2 & E5
    E1 --> EST
    E2 --> GBDT & ENV
    E2 --> GCS_DATA
    E4B -->|"locks NRMSE grids & SHA-256s"| E5
    E5 -->|"Phase A: cal / Phase B: test"| GCS_CONF
```

---

## 2. End-to-End Scientific Workflow & Anti-Leakage Process

TerraRoute separates development, exploratory auditing, preregistration freezing, and confirmatory hypothesis testing into sequential, hash-linked stages. No held-out `test` split row is opened before Stage E4b locks all tolerances, model weights, and estate digests.

```mermaid
flowchart LR
    E0["Stage E0<br/>Frozen Holdout Manifest<br/>data/holdout/holdout-wave1.json<br/>(SHA-256 pinned, append-only)"]
    E1["Stage E1<br/>Vertex AI Spot Sharded Estates<br/>Schema 0.8 (&lt; 500 GCS objects/estate)<br/>HoldoutGuard enforced"]
    EDA["EDA & Georeferenced<br/>Orientation Audit Gate<br/>Visual coastline, lat-orientation &amp;<br/>summary stats (train &amp; val ONLY)"]
    E2["Stage E2-E4a<br/>Multi-Seed Quantile GBDT<br/>+ Constrained H1 + 3-Part H4 Envelope<br/>(train &amp; validation splits ONLY)"]
    E4B["Stage E4b<br/>One-Shot Preregistration Lock<br/>Freezes NRMSE grids, K_g &gt;= 30 counts,<br/>estate &amp; model SHA-256s"]
    E5["Stage E5<br/>Single Confirmatory Run<br/>Phase A: split calibration (train+cal)<br/>Phase B: single-shot test (H1-H4, H6a)<br/>Phase C: ifGenerationMatch=0 GCS write"]
    PUB["Issue #19<br/>Unified AMS AIES Manuscript<br/>&amp; Zenodo Archival DOI"]

    E0 --> E1 --> EDA --> E2 --> E4B --> E5 --> PUB
```

### Stage-by-Stage Anti-Leakage Contract

| Stage | Authorized Splits | Fail-Closed Guard | Immutable Artifact Produced |
| --- | --- | --- | --- |
| **Stage E0** | None (manifest definition) | `holdout_wave1.py::load_frozen_wave1`; Study 1 `data/holdout/` remains permanently closed | `data/holdout/holdout-wave1.json` + `.sha256` (`00792478...`) |
| **Stage E1** | All estates tagged by disjoint family splits (`train`, `validation`, `calibration`, `test`) | `HoldoutGuard` refuses any spatial/temporal overlap with forbidden holdout windows or buffers | Sharded Schema `0.8` estates & `manifest.json` under `gs://av-terraroute-wave1-data/estates/wave1/` |
| **EDA & Orientation Audit** | `train` and `validation` only | Zero `test` rows read; verifies coastline alignment, latitude orientation, and wet/dry-flat distributions | Audit figures & summary diagnostics (`docs/audit/wave1-transparency-dashboard.html`) |
| **Stage E2–E4a** | `train` and `validation` only | `assert_strictly_pre_execution` blocks any reference/residual feature; `e2_validation_report.json` records zero `test_rows` | 3-seed `QuantileBoostedModel` ensembles, H4 envelopes, and `train`-anchored `NRMSE` grids under `gs://av-terraroute-wave1-data/models/wave1/` |
| **Stage E4b** | Manifest & validation metadata only | `assert_zero_held_out_leakage`; refuses any estate with `< 30` calibration families; `cross_check_wave1` verifies every digest | Frozen `wave1_aies_preregistration.json` + `.sha256` (`calibration_started = False`) |
| **Stage E5** | Phase A: `train` + `calibration`; Phase B: single-shot `test` | Verifies preregistration & model SHA-256s before loading; `guard_study1_immutability` blocks Study 1 overwrites; rejects family overlap across splits | Canonical sorted-key confirmatory JSON + `.sha256` uploaded via fresh metadata OAuth2 token (`ifGenerationMatch=0`) to `gs://av-terraroute-wave1-confirmatory/` |

---

## 3. Model & Statistical Design Summary

### 3.1 Multi-Seed Quantile GBDT (`q10, q50, q90`)

- **Estimator:** `src/terraroute/study/baselines/gradient_boosting.py::QuantileBoostedModel` fits three independent seeds (`0, 1, 2`, `max_iter=200`) of `HistGradientBoostingRegressor(loss="quantile")` at quantile levels `(0.10, 0.50, 0.90)` strictly on `train` split rows, targeting dimensionless `nrmse` normalized by pre-execution source dispersion (`scale_src`, never reference dispersion).
- **Monotonicity Guarantee:** Independent pinball-loss quantile estimates can occasionally cross in sparse feature regions. `enforce_monotonic_quantiles` applies row-wise Chernozhukov rearrangement (`np.sort(raw, axis=1)`) with lower clipping at zero, guaranteeing $0 \le \hat{q}_{10} \le \hat{q}_{50} \le \hat{q}_{90}$ for every candidate row.
- **Schema `0.8` Feature Hygiene:** `load_ladder_frame(..., include_schema_08_columns=True)` supplies metric-unit spatial resolution, anisotropy, viewing-zenith/parallax risk, spectral/texture slope, and CRS/quantity-class metadata derived exclusively from the source grid and target geometry.

### 3.2 Physics-Prior Admissibility Masking & Constraint-Aware H1 Regret

- **Six-Class Spatial-Support Gating:** All quantities map into six explicit classes (`smooth_intensive`, `flux_extensive`, `cell_total`, `bounded_fraction`, `categorical`, `vector`) in `src/terraroute/data/contract.py::QUANTITY_CLASSES`.
- **Pre-Execution Admissibility Masking:** Before routing selects `argmin q50`, `src/terraroute/study/baselines/physics_rule.py::admissible_row_mask` masks physically invalid candidate rows to $+\infty$—requiring conservative operators on `flux_extensive` and `cell_total` fields, discrete operators on `categorical` fields, monotone operators on `bounded_fraction`, and Earth-relative rotation for grid-relative winds (`uvRelativeToGrid = 1`).
- **Budget-Feasible H1 Regret:** `score_constrained_choice` evaluates routing regret strictly against the budget-feasible oracle $y^*_{\text{feas}}(c)$ and penalizes infeasible choices, preventing non-conservative smoothing from winning on extensive precipitation or flux fields. Head-to-head confirmatory comparisons run across the locked five-rung ablation ladder (`fixed`, `physics_rule`, `geostatistical`, `uncalibrated_ml`, `calibrated_terraroute`) using paired whole-family cluster bootstrap and Holm-Bonferroni familywise control ($\alpha = 0.05$).

### 3.3 Split Family-Level CQR ($K_g \ge 30$) & Strictly One-Sided Scores

- **One-Sided Upper Conformity Scores:** Every Wave-1 conformal bound uses strictly signed upper conformity scores, $S_r^{\text{CQR}} = \log(E_r + \epsilon) - \hat{q}_{1-\alpha}(x_r)$, with deterministic outcome- and unit-specific numerical floors (`OUTCOME_EPSILON`, `UNIT_EPSILON`). Over-predictions yield negative conformity scores rather than inflating the calibrated upper bound.
- **Hierarchical Family Weighting:** Within each coarse physical stratum $g$ containing $K_g$ disjoint calibration families, `src/terraroute/study/calibration/hierarchical.py::family_quantile` assigns exact hierarchical weights $w_{k,j} = \frac{1}{(K_g + 1) N_k}$ and $w_{\infty} = \frac{1}{K_g + 1}$ so every family carries equal weight regardless of cluster size $N_k$.
- **Finite-Sample Stratum Floor ($K_g \ge 30$):** `stratified_family_quantile` enforces `MIN_STRATUM_FAMILIES = 30` (certifying finite-sample coverage $\ge 30/31 \approx 0.9677$). Undersized strata either fail closed to $+\infty$ (*validate first*) or coarsen strictly by ancillary family counts $K_g$—never by observed conformity scores.

### 3.4 LTT/RCPS Family-Level Selective-Risk Control

- **Conditional Selective Risk:** Rather than controlling only joint execute-and-violate probability, `src/terraroute/study/calibration/risk_control.py::select_selective_margin` controls family-level selective risk $\mathbb{P}(\text{violate} \mid \text{execute}) \le \alpha$ over a strictly increasing non-negative margin grid ($\lambda \ge 0$).
- **Exact Clopper-Pearson Bound:** Candidate executions are aggregated to family indicators $A_f(\lambda)$ (executing family) and $B_f(\lambda)$ (violating family), requiring at least `MIN_EXECUTED_FAMILIES = 30` executing families and applying the exact one-sided $(1 - \delta_{\text{test}})$ Clopper-Pearson upper confidence bound `clopper_pearson_upper` with multiple-testing correction across the margin grid.
- **Activity Stratification:** Confirmatory reporting stratifies every estate into `active_wet_frontal` vs. `dry_flat` (`std(coarse) < 1e-6`) regimes (`classify_activity_stratum`) so zero-variance fields never mask active-weather performance.

### 3.5 Three-Part H4 Applicability Envelope

Implemented in `src/terraroute/study/envelope/ensemble_spread.py::ThreePartApplicabilityEnvelope`, a task is admitted (`execute`) only when all three strictly pre-execution checks pass (any failure emits `validate_first` with machine-readable reason codes):

1. **Part 1 — Deterministic Physical, CRS, Datum & Vector-Frame Vetoes (`DeterministicVetoPolicy`):** Vetoes unparseable or unseen `src_crs`/`dst_crs`, unrotated `uvRelativeToGrid = 1` / `grid_relative` vectors, spherical-vs.-WGS-84 datum conflation (`check_proj4_datum_policy`), forbidden quantity/operator pairings, and unseen categorical levels.
2. **Part 2 — Feature-Screened Ledoit-Wolf Shrinkage Mahalanobis Distance (`MahalanobisOODModel`):** Screens constant features (flagging `off_constant_feature:<col>` at inference), deduplicates near-collinear pairs ($|\rho| \ge 0.995$), applies Yeo-Johnson or signed `log1p` normalization fitted on `train`, estimates a strictly positive-definite shrinkage covariance $\hat{\Sigma}_{\text{LW}}$, and calibrates the distance threshold $\tau_M$ by equal-weight family quantile on the disjoint calibration split.
3. **Part 3 — Epistemic Ensemble Spread (`EnsembleSpreadGate`):** Computes unbiased sample standard deviation across the $M \ge 2$ pre-execution ensemble member predictions (optionally paired with pre-execution unresolved variance) and calibrates $\tau_{\text{spread}}$ across $K \ge 30$ calibration families. The total false-alarm budget $\alpha = 0.10$ splits evenly ($1 - \alpha/2 = 0.95$) across Parts 2 and 3.

---

## 4. Module & Provenance Traceability Table

Every core component below links directly to its canonical source module, formal ATBD chapter, automated test suite, and (where applicable) live GCP Storage bucket.

| Subsystem / Layer | Core Source Modules & Entry Points | ATBD Chapter / Specification | Automated Test Suite | Cloud / Provenance Artifact |
| --- | --- | --- | --- | --- |
| **Holdout & Preregistration (Stage E0 / E4b)** | [holdout.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/holdout.py), [holdout_wave1.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/holdout_wave1.py), [preregistration.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/preregistration.py) | [wave1-holdout-prereg.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-holdout-prereg.md) | [test_study_holdout_wave1.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_holdout_wave1.py), [test_study_preregistration_wave1.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_preregistration_wave1.py) | [holdout-wave1.json](https://github.com/aetherisvision/terraroute/blob/main/data/holdout/holdout-wave1.json) |
| **Schema `0.8` Contract & Features** | [contract.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/data/contract.py), [frame.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/features/frame.py), [metrics.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/eval/metrics.py) | [wave1-schema-08.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-schema-08.md) | [test_contract_schema_08.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_contract_schema_08.py), [test_study_features_frame.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_features_frame.py) | [av-terraroute-wave1-data](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-data) |
| **Projected, Vector & Diagnostic Operators** | [geographic.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/operators/geographic.py), [projected.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/operators/projected.py), [vector.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/operators/vector.py), [diagnostics.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/operators/diagnostics.py) | [wave1-operators-projected.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-operators-projected.md) | [test_operators_projected.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_operators_projected.py), [test_operators_vector.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_operators_vector.py), [test_study_operators.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_operators.py) | MIT/GPL isolated pure-Python + conda-forge ESMF/Pyresample |
| **Satellite GEO/LEO & Parallax Operators** | [geos.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/operators/geos.py), [parallax.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/operators/parallax.py), [swath.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/operators/swath.py), [satellite.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/operators/satellite.py) | [operators-satellite.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/operators-satellite.md) | [test_operators_satellite.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_operators_satellite.py), [test_operators_parallax.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_operators_parallax.py), [test_estates_satellite_swath.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_estates_satellite_swath.py) | [av-terraroute-wave1-data](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-data) (`estates/wave1/satellite-swath/`) |
| **Federal & Satellite Product Ingestion** | [hrrr_stage4.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/data/products/hrrr_stage4.py), [mur_sst.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/data/products/mur_sst.py), [mrms.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/data/products/mrms.py), [insitu_federal.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/data/products/insitu_federal.py) | [wave1-estates-tier-a-hrrr-stage4.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-estates-tier-a-hrrr-stage4.md), [wave1-mur-sst.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-mur-sst.md), [wave1-insitu-federal.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-insitu-federal.md) | [test_hrrr_stage4_product.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_hrrr_stage4_product.py), [test_mur_sst_product.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_mur_sst_product.py), [test_mrms_product.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_mrms_product.py), [test_insitu_federal_product.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_insitu_federal_product.py) | [av-terraroute-wave1-data](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-data) |
| **Sharded Estates & Case Builders** | [writer.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/estates/writer.py), [tier_a_spectral.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/estates/tier_a_spectral.py), [hrrr_stage4_cases.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/estates/hrrr_stage4_cases.py), [mrms_scaleup.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/estates/mrms_scaleup.py), [mur_sst_cases.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/estates/mur_sst_cases.py), [satellite_swath.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/estates/satellite_swath.py) | [wave1-estates-tier-a-hrrr-stage4.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-estates-tier-a-hrrr-stage4.md), [wave1-execution-ledger.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-execution-ledger.md) | [test_estates_writer.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_estates_writer.py), [test_estates_tier_a_spectral.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_estates_tier_a_spectral.py), [test_estates_hrrr_stage4.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_estates_hrrr_stage4.py), [test_estates_mrms_scaleup.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_estates_mrms_scaleup.py), [test_estates_mur_sst.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_estates_mur_sst.py) | [av-terraroute-wave1-data](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-data) (`estates/wave1/`) |
| **Model Ladder & Constrained H1 Routing** | [gradient_boosting.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/baselines/gradient_boosting.py), [physics_rule.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/baselines/physics_rule.py), [additive.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/baselines/additive.py), [cnn.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/baselines/cnn.py), [expected_error.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/baselines/expected_error.py) | [wave1-models-ladder.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-models-ladder.md) | [test_study_baselines_gradient_boosting.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_baselines_gradient_boosting.py), [test_study_baselines_physics_rule.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_baselines_physics_rule.py), [test_study_baselines_cnn.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_baselines_cnn.py), [test_study_baselines_expected_error.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_baselines_expected_error.py) | [av-terraroute-wave1-data](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-data) (`models/wave1/`) |
| **Conformal Calibration & H3 Selective Risk** | [upper_quantile.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/calibration/upper_quantile.py), [cqr.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/calibration/cqr.py), [hierarchical.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/calibration/hierarchical.py), [risk_control.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/calibration/risk_control.py), [tolerance_levels.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/calibration/tolerance_levels.py) | [wave1-calibration-h3.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-calibration-h3.md) | [test_study_calibration_cqr.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_calibration_cqr.py), [test_study_calibration_hierarchical.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_calibration_hierarchical.py), [test_study_calibration_risk_control.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_calibration_risk_control.py), [test_study_calibration_tolerance_levels.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_calibration_tolerance_levels.py) | [av-terraroute-wave1-confirmatory](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-confirmatory) |
| **3-Part H4 Envelope & Confirmatory Evaluator** | [mahalanobis_ood.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/envelope/mahalanobis_ood.py), [ensemble_spread.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/envelope/ensemble_spread.py), [confirmatory_wave1.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/study/confirmatory_wave1.py) | [wave1-envelope-ablations.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-envelope-ablations.md) | [test_study_envelope_ood.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_envelope_ood.py), [test_study_confirmatory_wave1.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_study_confirmatory_wave1.py) | [av-terraroute-wave1-confirmatory](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-confirmatory) |
| **Lifecycle MLOps & Structured Logging** | [store.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/lifecycle/store.py), [drift.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/lifecycle/drift.py), [retrain.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/lifecycle/retrain.py), [logging_utils.py](https://github.com/aetherisvision/terraroute/blob/main/src/terraroute/logging_utils.py) | [lifecycle-mlops.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/lifecycle-mlops.md) | [test_lifecycle_store.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_lifecycle_store.py), [test_lifecycle_drift.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_lifecycle_drift.py), [test_lifecycle_retrain.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_lifecycle_retrain.py), [test_logging_utils.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_logging_utils.py) | Local-first SHA-256 artifact store + rotating JSON logs |
| **Operational Cloud Runners (E1 / E2 / E4b / E5)** | [run_wave1_e1.py](https://github.com/aetherisvision/terraroute/blob/main/scripts/run_wave1_e1.py), [run_wave1_e2_train.py](https://github.com/aetherisvision/terraroute/blob/main/scripts/run_wave1_e2_train.py), [freeze_wave1_e4b_preregistration.py](https://github.com/aetherisvision/terraroute/blob/main/scripts/freeze_wave1_e4b_preregistration.py), [run_wave1_e5_confirmatory.py](https://github.com/aetherisvision/terraroute/blob/main/scripts/run_wave1_e5_confirmatory.py), [submit_spot.py](https://github.com/aetherisvision/terraroute/blob/main/vertex/submit_spot.py) | [wave1-execution-ledger.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-execution-ledger.md), [wave1-e4b-e5-confirmatory.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/wave1-e4b-e5-confirmatory.md) | [test_run_wave1_e1.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_run_wave1_e1.py), [test_run_wave1_e2_train.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_run_wave1_e2_train.py), [test_wave1_e4b_preregistration.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_wave1_e4b_preregistration.py), [test_run_wave1_e5_confirmatory.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_run_wave1_e5_confirmatory.py) | [av-terraroute-wave1-data](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-data), [av-terraroute-wave1-confirmatory](https://console.cloud.google.com/storage/browser/av-terraroute-wave1-confirmatory) |
| **ATBD Currency & Citation Audit** | [check_atbd_currency.py](https://github.com/aetherisvision/terraroute/blob/main/scripts/check_atbd_currency.py) | [docs/atbd/README.md](https://github.com/aetherisvision/terraroute/blob/main/docs/atbd/README.md) | [test_check_atbd_currency.py](https://github.com/aetherisvision/terraroute/blob/main/tests/test_check_atbd_currency.py) | Enforced in Cloud Build CI on every PR |
