# TerraRoute ATBD Supplement — Wave 1 JPL MUR SST v4.1 Coastal/Frontal Estate

## 1. Scope and Product Boundary

This Algorithm Theoretical Basis Document (ATBD) supplement specifies the Wave-1 (AMS *AIES*) smooth-intensive coastal and frontal sea surface temperature (SST) estate built from NASA JPL Multi-scale Ultra-high Resolution SST v4.1 (`MUR-JPL-L4-GLOB-v4.1`, PO.DAAC cloud collection `src/terraroute/data/products/mur_sst.py::COLLECTION_ID`, native rectilinear resolution `0.01 deg`, `src/terraroute/data/products/mur_sst.py::NATIVE_RESOLUTION_DEG`):

- **Physical semantics and units:** `src/terraroute/data/products/mur_sst.py::QUANTITY_CLASS` (`"smooth_intensive"`) and Kelvin (`src/terraroute/data/products/mur_sst.py::UNITS = "K"`).
- **Transformations covered:** `4x` and `8x` coarsening (`0.01 deg -> 0.04 deg / 0.08 deg`) and `4x` and `8x` refinement (`0.04 deg / 0.08 deg -> 0.01 deg`) across `{nearest, bilinear, bicubic/patch, conservative}` (`src/terraroute/study/estates/mur_sst_cases.py::MUR_SST_GEOMETRIES`, `src/terraroute/study/estates/mur_sst_cases.py::MUR_SST_EVAL_METHODS`), with explicit `FRACAREA` versus `DESTAREA` coastal mask evaluation (`src/terraroute/study/estates/mur_sst_cases.py::MUR_SST_MASK_POLICIES`).
- **Wave-2 exclusions:** Deferred products (`CCMP V3.1`, `CERES SYN1deg`, `GOES-18/19 ABI`, `VIIRS`, and `TOA`) remain strictly excluded from Wave-1 scope (`src/terraroute/study/holdout_wave1.py::DEFERRED_WAVE2_PRODUCTS`, `src/terraroute/study/holdout_wave1.py::validate_wave1_product`).

---

## 2. NASA Harmony Regional Subsetting and Global-Pull Refusal

A full global daily `MUR-JPL-L4-GLOB-v4.1` granule spans $17{,}999 \times 36{,}000$ cells ($\approx 6.48 \times 10^8$ pixels, $\approx 2.5\ \mathrm{GB/day}$ uncompressed). Downloading whole global granules for regional coastal blocks is prohibited.

`src/terraroute/data/products/mur_sst.py::normalize_subset_bounds` enforces fail-closed regional bounds before any CMR lookup, token access, or HTTP request:

| Guard Constant | Value | Purpose |
| --- | --- | --- |
| `src/terraroute/data/products/mur_sst.py::MAX_LAT_SPAN_DEG` | `10.0 deg` | Maximum meridional extent of one regional subset |
| `src/terraroute/data/products/mur_sst.py::MAX_LON_SPAN_DEG` | `10.0 deg` | Maximum zonal extent (accounting for antimeridian wrap) |
| `src/terraroute/data/products/mur_sst.py::MAX_SUBSET_AREA_DEG2` | `36.0 deg^2` | Maximum bounding-box area ($\Delta\phi \cdot \Delta\lambda$) |
| `src/terraroute/data/products/mur_sst.py::MAX_ESTIMATED_CELLS` | `400,000` | Maximum estimated native `0.01 deg` cell count |

Any request violating these limits — or any Harmony URL missing explicit `subset=lat(...)` and `subset=lon(...)` query parameters — fails closed with `src/terraroute/data/products/mur_sst.py::RegionalSubsetError` inside `src/terraroute/data/products/mur_sst.py::normalize_subset_bounds` and `src/terraroute/data/products/mur_sst.py::validate_harmony_mur_url`.

Regional subsets are requested via NASA Harmony OGC API Coverages (`src/terraroute/data/products/mur_sst.py::harmony_subset_url`, `src/terraroute/data/products/mur_sst.py::harmony_subset_urls`) selecting only `analysed_sst` and `mask` (`src/terraroute/data/products/mur_sst.py::DEFAULT_VARIABLES`) in NetCDF-4 format after single-granule CMR resolution (`src/terraroute/data/products/mur_sst.py::cmr_search_url`, `src/terraroute/data/products/mur_sst.py::cmr_granule_id`). Authentication uses the NASA Earthdata bearer token from `src/terraroute/data/products/mur_sst.py::EARTHDATA_TOKEN_ENV` (with Vertex Spot `terraroute-ingest` fallback `src/terraroute/data/products/mur_sst.py::TERRAROUTE_INGEST_TOKEN_ENV`) only on cache misses, and payloads are decoded and validated before atomic cache publication (`src/terraroute/data/products/mur_sst.py::fetch_mur_sst_subset`).

---

## 3. Antimeridian Wrap Normalization and Stitching

Coastal regions crossing the $180^\circ$ antimeridian may be specified in `src/terraroute/data/products/mur_sst.py::RegionalBounds` either as explicit `[-180, 180]` wrapping bounds ($\lambda_{\min} > \lambda_{\max}$, e.g. $179.0^\circ\mathrm{E}$ to $-179.0^\circ\mathrm{E}$) or ascending `[0, 360]` bounds ($\lambda_{\min} < 180^\circ < \lambda_{\max}$, e.g. $179.0^\circ$ to $181.0^\circ$).

`src/terraroute/data/products/mur_sst.py::normalize_subset_bounds` returns a `src/terraroute/data/products/mur_sst.py::NormalizedRegionalBounds` object that:

1. Folds pure western-hemisphere `[0, 360]` boxes ($\lambda_{\min} \ge 180^\circ$) cleanly into `[-180, 180]` as a single segment.
2. Splits true antimeridian-crossing boxes into two non-wrapping `[-180, 180]` Harmony subset segments: $[\lambda_{\min}, 180^\circ]$ (`east-hemi`) and $[-180^\circ, \lambda_{\max}^{\text{wrap}}]$ (`west-hemi`).
3. Preserves continuous ascending bounds $[\lambda_{\min,\text{cont}}, \lambda_{\max,\text{cont}}]$ for span/area checks and cropping.

After decoding both segments, `src/terraroute/data/products/mur_sst.py::stitch_antimeridian_subsets` shifts the western-hemisphere longitudes by $+360^\circ$, drops any exact duplicate $180^\circ$ meridian, and concatenates along `lon` into a strictly increasing monotonic longitude axis compatible with `src/terraroute/study/operators/geographic.py::GeoGrid`.

---

## 4. Decoding, Kelvin Unit Preservation, and Explicit Land/Ice Masking

`src/terraroute/data/products/mur_sst.py::decode_mur_sst` decodes HDF5/NetCDF-4 bytes in memory and enforces:

1. **CF fill-before-unpack order:** `_FillValue` and `missing_value` sentinels are masked prior to applying `scale_factor` and `add_offset` (e.g. `int16` packing with `scale_factor = 0.001`, `add_offset = 298.15`).
2. **Kelvin unit integrity:** variable units must belong to the Kelvin unit set (`K`, `kelvin`, `degK`); decoded open-ocean SST values are checked against physical Kelvin bounds (`src/terraroute/data/products/mur_sst.py::VALID_SST_MIN_K = 268.0 K` to `src/terraroute/data/products/mur_sst.py::VALID_SST_MAX_K = 320.0 K`) to reject unscaled integers or mislabelled Celsius fields with `src/terraroute/data/products/mur_sst.py::MurSstDecodeError`.
3. **Explicit GHRSST land/ice/lake mask:** `mask` is mandatory; only open ocean (`src/terraroute/data/products/mur_sst.py::MASK_OPEN_OCEAN = 1`) remains valid. Land (`MASK_LAND = 2`), open lake (`MASK_OPEN_LAKE = 5`), sea ice (`MASK_SEA_ICE = 9`), lake ice (`MASK_LAKE_ICE = 13`), and any pixel with finite `sea_ice_fraction > max_sea_ice_fraction` (default `0.0`) are set to `NaN` and flagged `False` in the attached boolean `ocean_mask` coordinate.

---

## 5. Wave-1 Holdout Gate Enforcement

Every fetch and case build invokes `src/terraroute/data/products/mur_sst.py::check_wave1_guard` before touching cache, credentials, or arrays:

- Verifies `mur_sst` admission under `src/terraroute/study/holdout_wave1.py::Wave1HoldoutGuard.check_product`.
- Checks every normalized spatial segment (carrying the parent region name so held-out names cannot be masked by split suffixes) against `src/terraroute/study/holdout_wave1.py::Wave1HoldoutGuard.check_window`, enforcing $\ge 400\ \mathrm{km}$ exact edge-to-edge geodesic separation from all nine held-out blocks (including `wave1-held-sst-gulf-maine`, `wave1-held-sst-california-bight`, and `wave1-held-sst-florida-straits`).
- Checks UTC day/timestamp spans against `src/terraroute/study/holdout_wave1.py::Wave1HoldoutGuard.check_time`, refusing held-out calendar year `2026` and any instant within its `7`-day boundary buffer.
- `src/terraroute/data/products/mur_sst.py::wave1_mur_sst_development_windows` exposes the three registered E0 coastal MUR SST development blocks (`wave1-dev-sst-norcal-upwelling`, `wave1-dev-sst-mid-atlantic-bight`, and `wave1-dev-sst-northern-gulf`).

---

## 6. Coastal/Frontal Regime Classification and `FRACAREA` vs. `DESTAREA` Evaluation

### 6.1 Pre-Execution Regime Diagnostics

`src/terraroute/study/estates/mur_sst_cases.py::classify_mur_sst_regime` computes pre-execution scene diagnostics strictly on the valid open-ocean source pixels:

- `coastal_boundary_fraction`: fraction of open-ocean cells 4-adjacent to at least one masked land/ice cell.
- Physical SST gradient magnitude $|\nabla T| = \sqrt{(\partial T / \partial x)^2 + (\partial T / \partial y)^2}$ ($\mathrm{K\,km^{-1}}$) computed on IUGG spherical spacings ($\Delta y = R\,\Delta\phi$, $\Delta x = R\cos\phi\,\Delta\lambda$) strictly across adjacent valid ocean pairs so coastal `NaN`s never bias frontal intensity.
- Scenes are tagged `"coastal-frontal"`, `"coastal"`, `"frontal"`, or `"open-ocean"` using `src/terraroute/study/estates/mur_sst_cases.py::COASTAL_LAND_FRACTION_MIN` (`0.01`) and `src/terraroute/study/estates/mur_sst_cases.py::FRONTAL_GRADIENT_P95_K_PER_KM` (`0.05 K/km`).

### 6.2 Masked Spherical Reference and Coastal Policy Comparison

Let $m_s \in \{0, 1\}$ denote the open-ocean source mask, $f_t = \sum_s \omega_{t,s} m_s \in [0, 1]$ the exact spherical-box ocean coverage fraction of target cell $t$, and $N_t = \sum_s \omega_{t,s} m_s T_s$ the ocean-masked overlap sum (`src/terraroute/study/estates/mur_sst_cases.py::masked_spherical_overlap_average`):

\[
\hat{T}^{\mathrm{FRACAREA}}_t = \begin{cases} N_t / f_t & f_t > 0 \\ \mathrm{NaN} & f_t = 0 \end{cases},
\qquad
\hat{T}^{\mathrm{DESTAREA}}_t = \begin{cases} N_t & f_t > 0 \\ \mathrm{NaN} & f_t = 0 \end{cases}
\]

`src/terraroute/study/estates/mur_sst_cases.py::compare_fracarea_vs_destarea` and `src/terraroute/study/estates/mur_sst_cases.py::evaluate_mur_sst_case` quantify the physical tradeoff on `4x` and `8x` coastal coarsening and refinement:

- **`FRACAREA` (`conservative_normed`):** preserves constant coastal SST ($T_s = T_0$) to $< 10^{-11}\ \mathrm{K}$ on every partially covered coastal cell ($0 < f_t < 1$), making it physically appropriate for `smooth_intensive` SST, while inflating the masked extensive integral across partial cells.
- **`DESTAREA` (`conservative`):** conserves the masked extensive integral $\sum_t \hat{T}_t A_t = \sum_{s: m_s = 1} T_s A_s$ (within $< 10^{-5}$ relative against lat-lon spherical-box areas due to ESMF's great-circle polygon edges, and to machine precision against ESMF's own polygon areas), while attenuating partially covered coastal SST by $f_t$ (producing large negative coastal temperature bias on intensive SST).
- **Higher-order interpolation:** `src/terraroute/study/estates/mur_sst_cases.py::evaluate_mur_sst_suite` evaluates `{nearest, bilinear, bicubic, conservative}` (where `bicubic` aliases ESMF higher-order `patch`) with explicit `src_mask`, recording dimensionless `nrmse` normalized by pre-execution `scale_src` alongside `wall_time_ms` and `peak_rss_mb`.

---

## 7. Sharded Schema 0.8 Estate Publication

`src/terraroute/study/estates/mur_sst_cases.py::build_mur_sst_cases` and `src/terraroute/study/estates/mur_sst_cases.py::cases_for_day` construct `src/terraroute/study/estates/cases.py::EstateCase` objects (`estate="mur-sst"`, `semantics="smooth_intensive"`, `units="K"`, `src_crs="EPSG:4326"`, `dst_crs="EPSG:4326"`). `src/terraroute/study/estates/mur_sst_cases.py::write_mur_sst_estate` publishes them through `src/terraroute/study/estates/writer.py::EstateWriter` in sharded Schema `0.8` format (`labels/part-*.parquet`, `pairs/shard-*.nc`, `pairs/index.json`, `manifest.json`, `event_index.json`) plus the companion `mur_sst_extended_eval.parquet` table covering all four methods and both coastal mask policies, enforcing total file count strictly below `src/terraroute/data/contract.py::MAX_ESTATE_OBJECTS` (`500`).

---

## 8. Verification Witnesses

| Invariant | Witness in `tests/` |
| --- | --- |
| Wave-1 scope, `MUR-JPL-L4-GLOB-v4.1` metadata, and Wave-2 exclusion | `tests/test_mur_sst_product.py::test_mur_sst_constants_and_wave1_scope_exclude_wave2_products` |
| Regional degree-span / area cap refusing global 2.5 GB/day requests | `tests/test_mur_sst_product.py::test_regional_subsetting_cap_strictly_refuses_global_and_oversized_bounds`, `tests/test_mur_sst_product.py::test_harmony_url_builder_and_validator_refuse_unbounded_global_urls` |
| Antimeridian wrap normalization, two-segment URL splitting, and longitude stitching | `tests/test_mur_sst_product.py::test_antimeridian_wrap_bounds_normalize_split_and_stitch`, `tests/test_estates_mur_sst.py::test_cases_for_day_handles_antimeridian_wrap_end_to_end` |
| CF unpacking, Kelvin unit preservation, and explicit land/ice/lake masking | `tests/test_mur_sst_product.py::test_decode_mur_sst_preserves_kelvin_smooth_intensive_and_masks_land_ice_lake` |
| Fail-closed `Wave1HoldoutGuard` refusal before network/cache/token access | `tests/test_mur_sst_product.py::test_wave1_holdout_guard_refuses_held_out_regions_proximity_and_temporal_buffer`, `tests/test_mur_sst_product.py::test_fetch_mur_sst_subset_gates_auth_caches_decoded_payload_and_handles_antimeridian` |
| Coastal/frontal regime tagging and `FRACAREA` constant-SST vs. `DESTAREA` masked integral behavior (`4x`/`8x`) | `tests/test_estates_mur_sst.py::test_regime_classifier_distinguishes_coastal_frontal_and_open_ocean`, `tests/test_estates_mur_sst.py::test_fracarea_preserves_constant_coastal_sst_while_destarea_conserves_masked_integral`, `tests/test_estates_mur_sst.py::test_masked_spherical_overlap_average_invariants` |
| `4x`/`8x` coarsening & refinement across `{nearest, bilinear, bicubic, conservative}` and sharded Schema `0.8` round-trip (`< 500` objects) | `tests/test_estates_mur_sst.py::test_mur_sst_4x_8x_coarsening_and_refinement_evaluate_all_methods_and_policies`, `tests/test_estates_mur_sst.py::test_build_mur_sst_cases_enforces_wave1_holdout_guard_and_writes_sharded_schema_08` |
