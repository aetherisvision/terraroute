# TerraRoute <-> omni-gridder Joint Execution Contract (ATBD Chapter)

This chapter documents the cross-repository Side-A contract (`terraroute-og-joint.v1`)
that bridges TerraRoute's pre-execution Wave-1 risk advisor to `omni-gridder`'s
pure-Rust HDF5 + halo-sharded Zarr v3 execution engine and verifies post-execution
accuracy and conservation against TerraRoute's calibrated uncertainty bands.

## 1. Cross-Repository Architecture & Data Flow

```mermaid
flowchart LR
    A["TerraRoute Wave-1 Advisor<br/>(Quantile GBDT + CQR + H4 Envelope)"]
    B["Fail-Closed Admissibility Gate<br/>validate_physical_admissibility"]
    C["JointExecutionRequest<br/>(Method, QuantityClass, Zarr3,<br/>RectShardingSpec, OG_NETCDF_HDF5_BACKEND=rust)"]
    D["omni-gridder Engine<br/>(Pure-Rust HDF5 Decode +<br/>Halo-Sharded Zarr v3 Output)"]
    E["JointVerificationResult<br/>(NRMSE vs [q10, q50, q90] & CQR Upper +<br/>Conservation Defect + SHA-256 Ledger)"]

    A --> B
    B -- "Admissible" --> C
    B -- "Inadmissible / OOD Veto" --> X["JointContractError (Refuse)"]
    C --> D
    D --> E
```

## 2. Wire Schema Alignment with `omni-gridder`

The adapter in `src/terraroute/integrations/omni_gridder.py` pins every wire field to
`omni-gridder`'s closed Rust enums so malformed or drifting requests fail closed before
submission:

| Contract Surface | TerraRoute Source | `omni-gridder` Wire Representation |
|---|---|---|
| Contract ID | `JOINT_CONTRACT_VERSION` | `"terraroute-og-joint.v1"` |
| Output Format | `OMNI_GRIDDER_OUTPUT_FORMATS` | Default `"zarr3"` (`OutputFormat::Zarr3`) |
| HDF5 Backend Pin | `OG_NETCDF_HDF5_BACKEND_ENV` | `OG_NETCDF_HDF5_BACKEND="rust"` (strict pin; overrides refused) |
| Sharding Spec | `RectShardingSpec` | `tile_shape: [rows, cols]` (`> 0`), `dst_halo >= 0`, `max_bytes >= 32` (`extra="forbid"`, rejecting `"halo"`) |
| Quantity Class | `TERRAROUTE_TO_OG_QUANTITY_CLASS` | Closed enum `{"intensive", "extensive", "cell-total", "categorical"}` |
| Method Name | `TERRAROUTE_TO_OG_METHOD` | Closed enum of `ResolvedMethod::wire_name` values |

### 2.1 Quantity Class Mapping

- `smooth_intensive` (and legacy `intensive`) -> `"intensive"`
- `flux_extensive` (and legacy `extensive`) -> `"extensive"`
- `cell_total` -> `"cell-total"`
- `bounded_fraction` -> `"intensive"` (monotone-bounds admissibility enforced pre-translation)
- `categorical` -> `"categorical"`
- `vector` -> `"intensive"` (Earth-relative rotation admissibility enforced pre-translation)

### 2.2 Fail-Closed Physical & Applicability Invariants

`src/terraroute/integrations/omni_gridder.py::validate_physical_admissibility` refuses
execution with `src/terraroute/integrations/omni_gridder.py::JointContractError` when:

1. **H4 OOD Envelope Veto (`ood-envelope-veto`):** `in_envelope=False` without both
   `allow_ood_override=True` and a non-empty `ood_override_reason`.
2. **Extensive Conservation (`inadmissible-non-conservative-flux`):** Any non-conservative
   operator on `flux_extensive` or `cell_total` quantities.
3. **Categorical Discreteness (`inadmissible-non-discrete-categorical`):** Any non-discrete
   operator on `categorical` quantities.
4. **Bounded Fraction Monotonicity (`inadmissible-non-monotone-bounded-fraction`):** Any
   non-monotone operator (e.g., `bicubic`) on `bounded_fraction` quantities.
5. **Vector Wind Rotation (`inadmissible-unrotated-vector`):** Any unrotated scalar operator
   (`unrotated_*`, `scalar_*`, `vector_rotated=False`, or `uv_relative_to_grid=True` without
   explicit rotation) on `vector` quantities.
6. **Rectangular Sharding Scope (`shard-method-not-plan-backed` / `shard-variable-stage-unsupported`):**
   `RectShardingSpec` is admitted only for plan-backed methods (`nearest`, `bilinear`,
   `conservative`) and refused for `ewa` and `cell-total`.

## 3. Post-Execution Verification Ledger

`src/terraroute/integrations/omni_gridder.py::evaluate_omni_gridder_execution_against_prediction`
scores `omni-gridder`'s observed dimensionless `actual_nrmse` and optional
`conservation_defect` against TerraRoute's pre-execution `[q10, q50, q90]` and `cqr_upper`
bounds, returning a frozen `src/terraroute/integrations/omni_gridder.py::JointVerificationResult`
with a deterministic SHA-256 provenance digest.

## 4. Symbol & Test Traceability

- `src/terraroute/integrations/__init__.py`
- `src/terraroute/integrations/omni_gridder.py::AdvisorDecision`
- `src/terraroute/integrations/omni_gridder.py::RectShardingSpec`
- `src/terraroute/integrations/omni_gridder.py::JointExecutionRequest`
- `src/terraroute/integrations/omni_gridder.py::JointVerificationResult`
- `src/terraroute/integrations/omni_gridder.py::JointContractError`
- `src/terraroute/integrations/omni_gridder.py::map_terraroute_method_to_og`
- `src/terraroute/integrations/omni_gridder.py::map_semantics_to_og_quantity_class`
- `src/terraroute/integrations/omni_gridder.py::validate_physical_admissibility`
- `src/terraroute/integrations/omni_gridder.py::translate_advisor_decision_to_og_request`
- `src/terraroute/integrations/omni_gridder.py::evaluate_omni_gridder_execution_against_prediction`
- `scripts/run_joint_og_terraroute_test.py::build_offline_smoke_cases`
- `scripts/run_joint_og_terraroute_test.py::load_regime_model_provenance`
- `scripts/run_joint_og_terraroute_test.py::run_joint_suite`
- `scripts/run_joint_og_terraroute_test.py::main`
- `tests/test_joint_omni_gridder_integration.py`
