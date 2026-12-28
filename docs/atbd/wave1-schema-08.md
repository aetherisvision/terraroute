# TerraRoute ATBD Supplement — Wave 1 Schema 0.8 Contract & Sharded Estates

## 1. Scope and Backward Compatibility

Schema `0.8` extends the TerraRoute sweep-export contract (`src/terraroute/data/contract.py::SUPPORTED_SCHEMA_VERSIONS`) for Wave 1 (AMS *AIES*) without relaxing any Study 1 (`0.2` through `0.7`) invariant:

- `src/terraroute/data/contract.py::LABEL_COLUMNS` remains the exact 35-column Schema `0.4`–`0.7` contract.
- `src/terraroute/data/contract.py::LABEL_COLUMNS_08` appends the 12 Schema `0.8` columns declared in `src/terraroute/data/contract.py::SCHEMA_08_EXTRA_COLUMNS` (`scale_src`, `nrmse`, `wall_time_ms`, `peak_rss_mb`, `src_crs`, `dst_crs`, `src_datum`, `dst_datum`, `operation_direction`, `vector_rmse`, `vector_curl_rmse`, `vector_divergence_rmse`), dispatched through `src/terraroute/data/contract.py::label_columns_for_version` and `src/terraroute/data/contract.py::labels_arrow_schema`.
- Study 1 (`0.2`–`0.7`) exports still require legacy `src/terraroute/data/contract.py::SEMANTICS_VALUES`, `EPSG:4326` pair CRS, and refinement-only/same-shape pair geometries.

---

## 2. Unified Six-Class Quantity Taxonomy

Schema `0.8` enforces the six physical quantity classes in `src/terraroute/data/contract.py::QUANTITY_CLASSES`:

| Quantity Class | Physical Meaning | Study 1 Legacy Mapping |
| --- | --- | --- |
| `smooth_intensive` | Continuous intensive field (temperature, SST, geopotential) | `intensive` |
| `flux_extensive` | Area-normalized flux or depth per unit area (precipitation rate, radiative flux) | `extensive` |
| `cell_total` | Extensive total integrated per grid box (mass/count per cell) | — |
| `bounded_fraction` | Bounded concentration or cover fraction on $[a, b]$ | — |
| `categorical` | Discrete class identifier | `categorical` |
| `vector` | Two-component horizontal vector field $(u, v)$ | — |

Backward-compatible readers map legacy `0.2`–`0.7` semantics onto the unified enum via `src/terraroute/data/contract.py::LEGACY_SEMANTICS_TO_QUANTITY_CLASS` and `src/terraroute/data/contract.py::normalize_quantity_class` (and frame-level helper `src/terraroute/study/features/frame.py::normalize_frame_semantics`). Schema `0.8` exports reject legacy `"intensive"` and `"extensive"` labels at validation time (`src/terraroute/data/contract.py::validate_labels_values`, `src/terraroute/data/contract.py::validate_pair_dataset`).

---

## 3. Coarsening, Non-Nested, Shifted Geometries and Projected CRS

### 3.1 Lifting the Coarsening Ban and `EPSG:4326` Hardcode

- **CRS validation (`src/terraroute/data/contract.py::validate_crs`)**: Schema `0.8` replaces the `EPSG:4326` literal check with `pyproj.CRS.from_user_input` validation on `src_crs`, `dst_crs`, and pair `crs` attributes, accepting EPSG codes (e.g. `EPSG:3411`, `EPSG:5070`), WKT2 definitions, and PROJ strings including spherical GRIB2 datums (`+R=6371229 +nadgrids=@null`).
- **Grid-shape validation (`src/terraroute/data/contract.py::_validate_schema_08_grids`)**: Schema `0.8` lifts the refinement-only constraint so pairs may represent:
  1. `coarsening` (`src` finer than `dst`, including nested `2x`, `4x`, `8x` and unnested CF-bounded coarsening);
  2. `refinement` (`src` coarser than `dst`, nested or unnested CF-bounded, retaining per-source-cell block conservation variables on same-CRS rectilinear refinement);
  3. `same_scale_shift` (`src.shape == dst.shape`, no block variables);
  4. `mixed` or cross-CRS / curvilinear pairs with 1-D or 2-D target coordinates.

### 3.2 Estate Case Construction (`src/terraroute/study/estates/cases.py`)

`src/terraroute/study/estates/cases.py::Geometry` and `src/terraroute/study/estates/cases.py::product_cases` support `shifted`, `reconstruction`, `refinement`, `unnested`, and `coarsening` (`src/terraroute/study/estates/cases.py::COARSENING_FACTORS`, `src/terraroute/study/estates/cases.py::coarsening_geometries`, `src/terraroute/study/estates/cases.py::WAVE1_GEOMETRIES`):

- **Coarsening (`2x`, `4x`, `8x`)**: keeps the native fine field as `source`/`coarse`, coarsens edges by `factor` to build `target`, and computes the exact spherical-box overlap average (`src/terraroute/study/estates/cases.py::spherical_overlap_average`) as `reference`.
- **Shifted vacuity guard**: shifted self-reference cases explicitly populate `vacuous_methods = ("conservative",)` on `src/terraroute/study/estates/cases.py::EstateCase` so `src/terraroute/study/estates/writer.py::EstateWriter` marks shifted first-order conservative rows `accuracy_discrimination = "vacuous-exact-agreement"` and `src/terraroute/study/features/frame.py::load_ladder_frame` excludes them before modeling.

---

## 4. Pre-Execution Source Scaling, Dimensionless NRMSE & Vector Invariants

### 4.1 Pre-Execution Source Scale (`scale_src`) and Dimensionless `nrmse`

To prevent reference leakage while enabling cross-estate, unit-invariant tolerance grids, `src/terraroute/eval/metrics.py::source_scale` (aliased as `src/terraroute/eval/metrics.py::scale_src`) computes the characteristic scale strictly from the source field $s$ over finite valid cells with area weights $w$:

\[
\sigma_{\text{src}} = \sqrt{\frac{\sum_c w_c (s_c - \bar{s}_w)^2}{\sum_c w_c}}
\]

If the source field is spatially constant ($\sigma_{\text{src}} \le 10^{-12}$), `source_scale` falls back to weighted RMS $\sqrt{\sum_c w_c s_c^2 / \sum_c w_c}$ so nonzero constant fields preserve their physical scale; if all valid source cells are zero or empty, it returns $1.0$. Dimensionless normalized RMSE (`src/terraroute/eval/metrics.py::nrmse`) is:

\[
\mathrm{NRMSE} = \frac{\mathrm{RMSE}(\hat{y}, y)}{\mathrm{scale\_src}}, \qquad \mathrm{scale\_src} > 0
\]

Because `scale_src` depends exclusively on `case.coarse` (or `(u_coarse, v_coarse)` for vector cases), mutating the target reference leaves every pre-execution feature in `src/terraroute/study/features/frame.py::SCHEMA_08_NUMERIC_INPUTS` and `src/terraroute/study/features/frame.py::SCHEMA_08_CATEGORICAL_INPUTS` unchanged.

### 4.2 Vector Field Invariants

For two-component vector cases (`semantics = "vector"` with `u_coarse`, `v_coarse`, `u_reference`, `v_reference`), `src/terraroute/eval/metrics.py` defines:

- Pre-execution vector scale (`src/terraroute/eval/metrics.py::vector_source_scale`): weighted dispersion $\sqrt{\mathbb{E}[(u - \bar{u})^2 + (v - \bar{v})^2]}$, falling back to weighted speed RMS and $1.0$.
- Vector RMSE and dimensionless vector NRMSE (`src/terraroute/eval/metrics.py::vector_rmse`, `src/terraroute/eval/metrics.py::vector_nrmse`):

\[
\mathrm{VRMSE} = \sqrt{\frac{\sum_c w_c \bigl((\hat{u}_c - u_c)^2 + (\hat{v}_c - v_c)^2\bigr)}{\sum_c w_c}}, \qquad \mathrm{VNRMSE} = \frac{\mathrm{VRMSE}}{\mathrm{scale\_src}}
\]

- Horizontal divergence and vertical curl (relative vorticity) via centered finite differences on local metric spacings $(\Delta x, \Delta y)$ in metres on the IUGG sphere (`src/terraroute/eval/metrics.py::vector_divergence`, `src/terraroute/eval/metrics.py::vector_curl`, `src/terraroute/eval/metrics.py::vector_divergence_rmse`, `src/terraroute/eval/metrics.py::vector_curl_rmse`, with spacings from `src/terraroute/study/estates/writer.py::_target_metric_spacings_m`):

\[
\nabla \cdot \mathbf{v} = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y}, \qquad (\nabla \times \mathbf{v})_z = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}
\]

---

## 5. Sharded Estate Storage Format & Telemetry

When initialized with `schema_version="0.8"`, `src/terraroute/study/estates/writer.py::EstateWriter` writes sharded estates bounded strictly below `src/terraroute/data/contract.py::MAX_ESTATE_OBJECTS` (`500` total files per estate):

```text
<export_dir>/
  manifest.json            # schema_version="0.8", storage_format, n_label_shards, n_pair_shards
  event_index.json         # per-config metadata, weights_build_s, nearest_tie_fraction
  labels/
    part-00000.parquet     # Snappy-compressed Parquet shards (<= MAX_LABEL_SHARDS = 64)
  pairs/
    index.json             # config_id -> {shard, group, format}
    shard-00000.nc         # grouped HDF5/NetCDF-CF container (<= MAX_PAIR_SHARDS = 256), or optional Zarr ZipStore
```

- **Auto-capped shard sizing**: `EstateWriter` automatically scales `cases_per_shard` and `rows_per_label_shard` against `src/terraroute/study/estates/writer.py::MAX_PAIR_SHARDS` (`256`) and `src/terraroute/study/estates/writer.py::MAX_LABEL_SHARDS` (`64`), and verifies total staged file count is strictly `< 500` before atomic publish.
- **Validation & reading**: `src/terraroute/data/contract.py::read_labels_parquet`, `src/terraroute/data/contract.py::write_labels_parquet`, and `src/terraroute/data/contract.py::SweepExportReader` read and validate both sharded Schema `0.8` estates and legacy Schema `0.2`–`0.7` estates.
- **Telemetry**: each Schema `0.8` row records `wall_time_ms` (median apply wall time in milliseconds) and `peak_rss_mb` (process peak resident set size in MB via `src/terraroute/study/estates/writer.py::_peak_rss_mb`), kept strictly inside `src/terraroute/study/features/frame.py::SCHEMA_08_OUTCOMES` and excluded from pre-execution inputs.

---

## 6. Verification Witnesses

| Invariant | Witness in `tests/` |
| --- | --- |
| Schema `0.8` 6-class enum, legacy mapping, and Study 1 `0.7` strictness | `tests/test_contract_schema_08.py::test_quantity_class_normalization_maps_legacy_and_preserves_native`, `tests/test_contract_schema_08.py::test_schema_08_rejects_legacy_semantics_while_schema_07_rejects_new_classes` |
| Coarsening (`2x`/`4x`/`8x`) and projected CRS (`pyproj` PROJ/WKT) | `tests/test_contract_schema_08.py::test_schema_08_lifts_coarsening_ban_while_schema_07_still_rejects_it`, `tests/test_contract_schema_08.py::test_schema_08_accepts_projected_crs_and_2d_target_coords_while_07_rejects_non_4326` |
| Pre-execution `source_scale`, dimensionless `nrmse`, and analytic vector curl/divergence | `tests/test_metrics.py::test_source_scale_is_offset_invariant_scale_proportional_and_reference_free`, `tests/test_metrics.py::test_vector_curl_and_divergence_match_exact_analytic_identities` |
| Wave-1 coarsening/refinement/unnested/shifted case generation and vacuous marking | `tests/test_estates_cases.py::test_wave1_coarsening_refinement_unnested_and_shifted_product_cases`, `tests/test_estates_cases.py::test_vector_estate_case_validates_component_arrays` |
| Sharded Schema `0.8` estate write/read (`< 500` objects), telemetry, and vector invariants | `tests/test_estates_writer.py::test_writer_writes_sharded_schema_08_export_with_coarsening_and_telemetry`, `tests/test_estates_writer.py::test_writer_schema_08_scores_vector_case_with_curl_divergence_and_projected_crs` |
| Zero reference or temporal leakage into Schema `0.8` feature frames | `tests/test_study_features_frame.py::test_schema_08_frame_loads_sharded_export_without_leaking_reference_or_temporal_markers` |
