# TerraRoute ATBD — Lifecycle Artifact Store, Drift Monitoring, and Gated Retraining

## 1. Scope and Module Boundary

The `src/terraroute/lifecycle/` package provides engine-agnostic, local-first lifecycle management for fitted TerraRoute risk-advisor models without cloud-specific orchestration dependencies:

1. **Versioned Artifact Store** (`src/terraroute/lifecycle/store.py::VersionedArtifactStore`): immutable, SHA-256 verified snapshots of dataset manifests, ordered feature schemas (`src/terraroute/lifecycle/store.py::FeatureSchema`), conformal calibration thresholds (`src/terraroute/lifecycle/store.py::ConformalThresholds`), and model weights serialized strictly via safe non-pickle formats (`json`, `npz` with `allow_pickle=False`, or raw `bytes`).
2. **Statistical Drift Monitor** (`src/terraroute/lifecycle/drift.py::DriftMonitor`): deterministic covariate drift detection (PSI, two-sample KS, and 1-D Wasserstein distance) paired with sliding-window conformal coverage collapse alerts (`src/terraroute/lifecycle/drift.py::evaluate_sliding_coverage`).
3. **Gated Champion-Challenger Retraining Harness** (`src/terraroute/lifecycle/retrain.py::RetrainingHarness`): fail-closed shadow evaluation against preregistered accuracy, selective risk, conformal miscoverage, execution-rate, sample-size, and latency gates (`src/terraroute/lifecycle/retrain.py::PromotionGates`) before atomic promotion or rollback.

All lifecycle operations emit structured JSON logs compatible with `src/terraroute/logging_utils.py::configure_structured_logging`.

## 2. Lifecycle Architecture and Promotion Flow

```mermaid
flowchart LR
    Ref["Reference Features & Champion Snapshot"] --> Monitor["DriftMonitor.evaluate"]
    Live["Incoming Features & Miscoverage Flags"] --> Monitor
    Monitor -->|"PSI / KS / Wasserstein or miscoverage > alpha + delta"| Alert["Reproducible DriftAlert (SHA-256 fingerprint)"]
    Alert --> Harness["RetrainingHarness.run_cycle"]
    Harness --> Trainer["CandidateTrainer"]
    Trainer --> Store["VersionedArtifactStore.save_snapshot (SHA-256)"]
    Store --> Eval["CandidateEvaluator (unit-level metrics)"]
    Eval --> Gates{"evaluate_promotion_gates"}
    Gates -->|"Any gate fails"| Reject["Keep Champion Active (status=rejected)"]
    Gates -->|"All gates pass"| Promote["Atomic active.json update"]
    Promote --> Canary{"PostPromotionCheck"}
    Canary -->|"Pass / None"| Done["Champion Updated (status=promoted)"]
    Canary -->|"Fail / Error"| Rollback["VersionedArtifactStore.rollback (status=rolled_back)"]
```

## 3. Mathematical Definitions and Invariants

### 3.1 Provenance and Integrity (`src/terraroute/lifecycle/store.py`)

- Every snapshot directory under `versions/<version_id>/` is staged in a sibling temporary directory and promoted via atomic rename.
- Each artifact (`dataset_manifest.json`, `feature_schema.json`, `conformal_thresholds.json`, and `weights.{json,npz,bin}`) is hashed with SHA-256 and recorded in canonical JSON `snapshot_manifest.json`, accompanied by `snapshot_manifest.json.sha256`.
- `src/terraroute/lifecycle/store.py::VersionedArtifactStore.verify_snapshot` recomputes the manifest digest and every artifact digest and raises `src/terraroute/lifecycle/store.py::ArtifactIntegrityError` on any mismatch or tampering.
- Active champion transitions and rollbacks update `active.json` atomically with an append-only history log.

### 3.2 Covariate Drift and Sliding-Window Coverage Collapse (`src/terraroute/lifecycle/drift.py`)

- **Population Stability Index (PSI)** (`src/terraroute/lifecycle/drift.py::compute_psi`): partitions the reference distribution into quantile bins with $(-\infty, +\infty)$ tails, applies probability floor $\varepsilon > 0$ to prevent $\log(0)$, and evaluates
  $$\mathrm{PSI} = \sum_{b=1}^{B} (p^{\text{cur}}_b - p^{\text{ref}}_b) \ln\!\left(\frac{p^{\text{cur}}_b}{p^{\text{ref}}_b}\right).$$
- **Two-Sample Kolmogorov-Smirnov (KS)** (`src/terraroute/lifecycle/drift.py::compute_ks`): computes the two-sided KS statistic $D$ and p-value, alerting when $D > D_{\max}$ and $p < p_{\min}$.
- **1-D Wasserstein Distance** (`src/terraroute/lifecycle/drift.py::compute_wasserstein`): computes the Earth Mover's Distance $W_1$ in each feature's native physical units.
- **Sliding-Window Conformal Coverage Collapse** (`src/terraroute/lifecycle/drift.py::evaluate_sliding_coverage`): pools boolean miscoverage indicators per unit of exchangeability (`config_id` or `event_id` via logical-OR when `group_ids` is supplied) over the trailing `window_size` units and raises a critical `coverage_collapse` alert when `window_count >= min_window_size` and empirical miscoverage strictly exceeds $\alpha + \delta$.

### 3.3 Preregistered Promotion Gates (`src/terraroute/lifecycle/retrain.py`)

`src/terraroute/lifecycle/retrain.py::evaluate_promotion_gates` enforces all configured bounds before promotion:

1. `min_eval_units`: `challenger.eval_units >= gates.min_eval_units`
2. `max_mae`: `challenger.mae <= gates.max_mae`
3. `selective_risk`: `challenger.selective_risk <= gates.max_selective_risk`
4. `execution_rate`: `challenger.execution_rate >= gates.min_execution_rate`
5. `p95_latency_ms`: `challenger.p95_latency_ms <= gates.max_p95_latency_ms`
6. Optional `miscoverage`: `challenger.miscoverage <= gates.max_miscoverage`
7. Optional `mae_non_regression`: `challenger.mae <= champion.mae * (1 + gates.max_mae_regression_rel)`

## 4. Verification Traceability

- `tests/test_lifecycle_store.py`: round-trip JSON/NPZ/bytes persistence, SHA-256 tamper detection on weights and manifests, invalid/duplicate version rejection, and atomic promotion/rollback history.
- `tests/test_lifecycle_drift.py`: PSI/KS/Wasserstein calibration on identical vs shifted distributions, constant-feature PSI edge case, row vs grouped `config_id` sliding coverage collapse, and deterministic alert fingerprinting.
- `tests/test_lifecycle_retrain.py`: multi-gate pass/fail verification, fail-closed rejection preserving the active champion, automatic rollback on failed post-promotion checks, and end-to-end drift-triggered retraining cycles.
