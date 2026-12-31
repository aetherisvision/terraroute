# Portable `terraroute.advisor.v1` Bundle & Blind External Verification (H6b)

This ATBD chapter documents Wave 2D:

1. The stabilized, zero-pickle `terraroute.advisor.v1` portable bundle exporter,
   pure-NumPy deterministic tree evaluator, and fail-closed SHA-256 verifier in
   `src/terraroute/advisor_bundle.py`.
2. The blind pre-hashed external verification harness (`H6b`) in
   `src/terraroute/study/external_benchmark_h6b.py` for untouched **CERFACS**
   (`10.5281/zenodo.5343166`) and **MIRA** (`10.5281/zenodo.5518065`) ESMF Mesh
   benchmark suites.

## 1. End-to-End Architecture & Verification Pipeline

```mermaid
flowchart LR
    A["Fitted Quantile GBDT<br/>(sklearn GBR / HistGBDT)"] --> B["export_advisor_v1_bundle<br/>(Zero-Pickle JSON + Optional ONNX)"]
    B --> C["AdvisorBundleManifest<br/>(terraroute.advisor.v1 + SHA-256)"]
    C --> D["load_and_verify_advisor_v1_bundle<br/>(Fail-Closed SHA-256 Check)"]
    D -- "Tampered / Malformed" --> X1["BundleIntegrityError (Refuse)"]
    D -- "Verified" --> E["Pure-NumPy Tree Evaluator<br/>+ Chernozhukov CQR + H4 Envelope"]
    E --> F["freeze_blind_predictions<br/>(predictions.parquet + .sha256 + manifest)"]
    F --> G["evaluate_blind_commitment<br/>(Verify SHA-256 BEFORE Reference Join)"]
    G -- "Modified Commitment" --> X2["CommitmentIntegrityError (Refuse)"]
    G -- "Verified" --> H["H6bEvaluationResult<br/>(Routing Skill + Calibrated Coverage)"]
```

## 2. Portable `terraroute.advisor.v1` Specification

### 2.1 Zero-Pickle Tree Ensemble Representation & Bit-Parity

Operational consumers (`omni-gridder`, `esmai`) must execute TerraRoute's calibrated
quantile risk advisor without unpickling Python objects. `src/terraroute/advisor_bundle.py::export_advisor_v1_bundle`
extracts every decision tree into canonical JSON arrays (`children_left`, `children_right`,
`feature`, `threshold`, `value`, `missing_go_to_left`) alongside `init_value`,
`learning_rate`, and `input_dtype`.

For input feature vector $\mathbf{x}_i \in \mathbb{R}^d$ and quantile level $\tau \in \mathcal{Q}$:

$$\hat{q}_{\tau}^{\text{raw}}(\mathbf{x}_i) = f_0^{(\tau)} + \eta^{(\tau)} \sum_{t=1}^{T_\tau} h_t^{(\tau)}(\tilde{\mathbf{x}}_i)$$

where $\tilde{\mathbf{x}}_i$ preserves the training estimator's comparison precision
(`float32` for `GradientBoostingRegressor` and `DecisionTreeRegressor`; `float64` for
`HistGradientBoostingRegressor`), guaranteeing numerical parity within $|\hat{q}_{\text{bundle}} - \hat{q}_{\text{sklearn}}| \le 10^{-12}$.

When `skl2onnx` is installed in the export environment, optional `*.onnx` artifacts are
emitted alongside `model_spec.json` and recorded with individual SHA-256 digests in
`AdvisorBundleManifest.onnx_files`.

### 2.2 Monotone Quantiles, Conformal Upper Bound, and H4 Envelope

Raw quantile predictions are rearranged row-wise via Chernozhukov sorting and clipped
at zero for non-negative error metrics:

$$\hat{q}_{(1)}(\mathbf{x}_i) \le \hat{q}_{(2)}(\mathbf{x}_i) \le \dots \le \hat{q}_{(K)}(\mathbf{x}_i), \qquad \hat{q}_{(k)}(\mathbf{x}_i) \ge 0$$

The conformalized upper bound applies the frozen conformal offset $\delta_{\text{CQR}}$:

$$\hat{u}_{\text{CQR}}(\mathbf{x}_i) = \max\!\left(\hat{q}_{(K)}(\mathbf{x}_i),\; \max\!\left(0,\; \hat{q}_{(K)}(\mathbf{x}_i) + \delta_{\text{CQR}}\right)\right)$$

Applicability (`H4`) is evaluated in pure NumPy via squared Mahalanobis distance against
the training feature distribution $(\boldsymbol{\mu}, \boldsymbol{\Sigma}^{-1}, \chi^2_{\text{crit}})$:

$$d_M^2(\mathbf{x}_i) = (\mathbf{x}_i - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x}_i - \boldsymbol{\mu}) \le \chi^2_{\text{crit}}$$

Non-finite feature rows fail closed (`in_envelope = False`).

### 2.3 Fail-Closed Cryptographic Integrity

`src/terraroute/advisor_bundle.py::load_and_verify_advisor_v1_bundle` enforces:

1. Strict Pydantic validation (`extra="forbid"`, `schema_version == "terraroute.advisor.v1"`)
   via `src/terraroute/advisor_bundle.py::AdvisorBundleManifest`.
2. Constant-time SHA-256 verification (`hmac.compare_digest`) of the canonical manifest
   body against `sha256_digest`.
3. Path-traversal refusal and SHA-256 verification of `model_spec.json` and every declared
   ONNX artifact.
4. Any mismatch raises `src/terraroute/advisor_bundle.py::BundleIntegrityError`.

## 3. Blind Pre-Hashed External Verification Harness (`H6b`)

To eliminate post-hoc selection bias on external ESMF Mesh suites,
`src/terraroute/study/external_benchmark_h6b.py` enforces a two-phase commitment protocol
for the canonical suites registered in `src/terraroute/study/external_benchmark_h6b.py::EXTERNAL_BENCHMARK_SUITES`:

| Suite Key | Benchmark Suite | Zenodo DOI | Topology |
|---|---|---|---|
| `cerfacs` | CERFACS ESMF Mesh Regridding Benchmark Suite | `10.5281/zenodo.5343166` | `esmf_mesh` |
| `mira` | MIRA ESMF Mesh Regridding Benchmark Suite | `10.5281/zenodo.5518065` | `esmf_mesh` |

### 3.1 Phase 1: Blind Commitment Freeze

`src/terraroute/study/external_benchmark_h6b.py::freeze_blind_predictions` refuses any
DataFrame containing reference truth columns (`actual_error`, `actual_nrmse`,
`reference_error`, `true_error`, `observed_error`) and refuses to overwrite an existing
commitment directory. It writes:

- `predictions.parquet` (sorted deterministically by `(case_id, method)`)
- `predictions.sha256` (`<sha256>  predictions.parquet`)
- `commitment_manifest.json` (`schema_version = "terraroute.h6b.commitment.v1"`, bound by `manifest_sha256`)

### 3.2 Phase 2: Fail-Closed Verification & H6b Metrics

`src/terraroute/study/external_benchmark_h6b.py::evaluate_blind_commitment` verifies
`commitment_manifest.json`, `predictions.sha256`, and `predictions.parquet` in constant
time before reading `reference_df`, raising
`src/terraroute/study/external_benchmark_h6b.py::CommitmentIntegrityError` on any tamper.

For $N$ matched cases with candidate methods $\mathcal{M}_c$, let $m^*(c) = \arg\min_{m \in \mathcal{M}_c} \hat{q}_{50}(c, m)$
be the TerraRoute-selected method, $e_{\text{sel}}(c) = e(c, m^*(c))$ its observed error,
$e_{\text{oracle}}(c) = \min_{m \in \mathcal{M}_c} e(c, m)$, and
$e_{\text{base}}(c) = \frac{1}{|\mathcal{M}_c|} \sum_{m \in \mathcal{M}_c} e(c, m)$.
The H6b routing skill and calibrated coverage metrics are:

$$\overline{r} = \frac{1}{N} \sum_{c=1}^{N} \bigl(e_{\text{sel}}(c) - e_{\text{oracle}}(c)\bigr), \qquad S_{\text{route}} = 1 - \frac{\overline{r}}{\overline{e}_{\text{base}} - \overline{e}_{\text{oracle}}}$$

$$\widehat{C}_{\text{CQR}} = \frac{1}{M} \sum_{j=1}^{M} \mathbb{I}\!\left[e_j \le \hat{u}_{\text{CQR}, j}\right], \qquad \widehat{C}_{80} = \frac{1}{M} \sum_{j=1}^{M} \mathbb{I}\!\left[\hat{q}_{10, j} \le e_j \le \hat{q}_{90, j}\right]$$

## 4. Symbol & Test Traceability

- `src/terraroute/advisor_bundle.py::ADVISOR_BUNDLE_SCHEMA_VERSION`
- `src/terraroute/advisor_bundle.py::AdvisorBundleManifest`
- `src/terraroute/advisor_bundle.py::BundleIntegrityError`
- `src/terraroute/advisor_bundle.py::VerifiedAdvisorBundle`
- `src/terraroute/advisor_bundle.py::export_advisor_v1_bundle`
- `src/terraroute/advisor_bundle.py::load_and_verify_advisor_v1_bundle`
- `src/terraroute/study/external_benchmark_h6b.py::EXTERNAL_BENCHMARK_SUITES`
- `src/terraroute/study/external_benchmark_h6b.py::BlindCommitmentManifest`
- `src/terraroute/study/external_benchmark_h6b.py::BlindCommitmentRecord`
- `src/terraroute/study/external_benchmark_h6b.py::CommitmentIntegrityError`
- `src/terraroute/study/external_benchmark_h6b.py::H6bEvaluationResult`
- `src/terraroute/study/external_benchmark_h6b.py::freeze_blind_predictions`
- `src/terraroute/study/external_benchmark_h6b.py::evaluate_blind_commitment`
- `tests/test_advisor_onnx_export.py`
