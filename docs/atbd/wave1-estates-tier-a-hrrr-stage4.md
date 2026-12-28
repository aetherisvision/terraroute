# Wave-1 ATBD Supplement: Tier A v2 Analytic Truth, NOAA HRRR Byte-Range Ingestion, NCEP Stage IV HRAP, and Multi-Year Stratification

## 1. Scope

This Algorithm Theoretical Basis Document (ATBD) supplement specifies the Wave-1 (AMS *AIES*) synthetic and meteorological estate generators implemented for Issue #12:

- **Tier A v2 exact analytic truth** (`src/terraroute/study/estates/tier_a_spectral.py`): 20,000+ deterministic stratified analytic cases (`TIER_A_V2_DEFAULT_TARGET_CASES = 20,160`) spanning geographic lat-lon, Lambert Conformal Conic (LCC), and Polar Stereographic grids across smooth intensive (`smooth_intensive`), intermittent non-negative flux (`flux_extensive`), and rotated 2-D vector wind (`vector`) fields under coarsening (`2x`, `4x`, `8x`), refinement (`2x`, `4x`), non-nested (`4:3`, `5:3`), and half-cell shifted geometries, strictly gated by `src/terraroute/study/holdout_wave1.py::Wave1HoldoutGuard`.
- **NOAA HRRR `.idx` byte-range ingestion & NCEP Stage IV HRAP adapter** (`src/terraroute/data/products/hrrr_stage4.py`): HTTP byte-range fetch planner/client pulling `10 m UGRD`/`10 m VGRD` (`uvRelativeToGrid = 1`) and surface `DSWRF` (`flux_extensive`) at ~5 MB/hr instead of ~150 MB/hr; NCEP Stage IV HRAP Polar Stereographic (`flux_extensive`, `mm`) enforcing `+nadgrids=@null`; stratified multi-year (`2020`–`2025`, `200`–`400` synoptic events) selection; and all-dry/flat QC stratification (`std(coarse) < eps`).
- **Wave-1 estate case builders and sharded Schema 0.8 output** (`src/terraroute/study/estates/hrrr_stage4_cases.py`, `src/terraroute/study/estates/mrms_scaleup.py`, `src/terraroute/study/estates/imerg_harmony.py`): Guard-checked case generation, active vs. all-dry/flat partitioning, sharded Schema 0.8 exports bounded strictly under `src/terraroute/data/contract.py::MAX_ESTATE_OBJECTS` (`500` objects), and NASA CMR calendar-year completeness auditing for `GPM_3IMERGDF.07` (2025).

All Study 1 (`0.2`–`0.7`) Tier A spectral (`src/terraroute/study/estates/tier_a_spectral.py::SpectralGenerator`), MRMS (`src/terraroute/study/estates/mrms_scaleup.py::cases_for_hour`), and IMERG Harmony (`src/terraroute/study/estates/imerg_harmony.py::cases_for_day`) interfaces remain byte-for-byte backward compatible.

---

## 2. Tier A v2 Exact Analytic Truth (`src/terraroute/study/estates/tier_a_spectral.py`)

### 2.1 Stratified Design Matrix ($N \ge 20{,}000$)

`src/terraroute/study/estates/tier_a_spectral.py::TierAV2Generator` stratifies draws deterministically across the 72-cell factorial design formed by:

- **Grid families** (`src/terraroute/study/estates/tier_a_spectral.py::TIER_A_V2_GRID_FAMILIES`): `latlon` (`EPSG:4326`), `lcc` (`TIER_A_V2_LCC_PROJ4`, NCEP sphere $R = 6{,}371{,}229\ \mathrm{m}$, `+nadgrids=@null`), and `polar_stereographic` (`TIER_A_V2_PS_PROJ4`, HRAP sphere $R = 6{,}371{,}200\ \mathrm{m}$, `+nadgrids=@null`).
- **Quantity classes** (`src/terraroute/study/estates/tier_a_spectral.py::TIER_A_V2_QUANTITY_CLASSES`): `smooth_intensive`, `flux_extensive`, and `vector`.
- **Operations** (`src/terraroute/study/estates/tier_a_spectral.py::TIER_A_V2_OPERATIONS`): `coarsening-f2`, `coarsening-f4`, `coarsening-f8`, `refinement-f2`, `refinement-f4`, `unnested-4to3`, `unnested-5to3`, and `shifted`.

At 280 draws per stratum, `src/terraroute/study/estates/tier_a_spectral.py::TIER_A_V2_DEFAULT_TARGET_CASES` equals `20,160` (`>= TIER_A_V2_MIN_TARGET_CASES = 20,000`). Every parameter draw (`src/terraroute/study/estates/tier_a_spectral.py::TierAV2Parameters`) passes `src/terraroute/study/holdout_wave1.py::Wave1HoldoutGuard.check_tier_a_v2` before any field is constructed; held-out extrapolation draws are selected via `src/terraroute/study/estates/tier_a_spectral.py::held_out_ranges_wave1`.

### 2.2 Closed-Form Cell Means and Rotated 2-D Vector Construction

`src/terraroute/study/estates/tier_a_spectral.py::TierAV2Field` evaluates exact cell averages on both spherical `GeoGrid` boxes (`src/terraroute/study/estates/tier_a_spectral.py::_spherical_cell_means_for_modes`) and Cartesian projected boxes (`src/terraroute/study/estates/tier_a_spectral.py::_cartesian_cell_means_for_modes`):

1. **Smooth intensive (`smooth_intensive`)**: full-domain power-law spectral sum $f(u, v) = B + \sum_{i,j=1}^{k_{\max}} a_{ij} \sin(2\pi i u + \phi_{ij}) \cos(2\pi j v + \psi_{ij})$ with $k_{\max} = 8$ (`KMAX_V2`).
2. **Intermittent non-negative flux (`flux_extensive`)**: restricted to support square $R = [u_0, u_0 + \sqrt{w}] \times [v_0, v_0 + \sqrt{w}]$ of fractional area $w = \text{wet\_fraction}$ (`0` outside $R$), with mode amplitudes normalized so $\sum |a_{ij}| \le 0.75 B_{\text{flux}}$ (`BASE_V2_FLUX = 5.0`), guaranteeing $f(u, v) \ge 0$ everywhere without nonlinear clipping so cell integrals remain analytically exact.
3. **Rotated 2-D vector winds (`vector`)**: two independent seeded analytic spectral realizations for Earth-relative $(u_E, v_N)$ (`TierAV2Field.vector_cell_means` and `TierAV2Field.projected_vector_cell_means`). On LCC and Polar Stereographic `ProjectedGrid` instances (`TierAV2Generator.projected_case` returning `src/terraroute/study/estates/tier_a_spectral.py::ProjectedTierAV2Case`), Earth-relative winds are rotated into grid-relative components (`uv_relative_to_grid = True`) via `src/terraroute/study/operators/vector.py::rotate_earth_to_grid` using exact meridian convergence (`ProjectedGrid.meridian_convergence_deg`).

On nested high-wavenumber coarsening (`2x`, `4x`, `8x`), exact integral additivity implies that first-order conservative remapping reproduces the analytic coarse cell mean up to spherical polygon geometry ($\sim 10^{-5}$), whereas bilinear interpolation aliases sub-cell wavenumber energy by sampling only four neighboring centers.

---

## 3. NOAA HRRR `.idx` Byte-Range Ingestion & NCEP Stage IV HRAP (`src/terraroute/data/products/hrrr_stage4.py`)

### 3.1 HRRR `.idx` Inventory Parsing and Byte-Range Planning

Full hourly NOAA HRRR `wrfsfcf` GRIB2 files are $\approx 150\ \mathrm{MB}$ (`HRRR_FULL_FILE_ESTIMATE_BYTES`). To pull only the ~5 MB/hr required for Wave 1:

- `src/terraroute/data/products/hrrr_stage4.py::build_hrrr_urls` constructs the canonical S3 GRIB2 and `.idx` URLs.
- `src/terraroute/data/products/hrrr_stage4.py::parse_hrrr_idx` parses wgrib2 `.idx` lines into byte-bounded `src/terraroute/data/products/hrrr_stage4.py::HRRRIdxRecord` tuples, enforcing monotonic byte offsets and supporting GRIB2 sub-messages (`71.1`, `71.2`) that share an enclosing byte offset.
- `src/terraroute/data/products/hrrr_stage4.py::plan_hrrr_byte_ranges` matches `DEFAULT_HRRR_TARGETS` (`UGRD` at `10 m above ground`, `VGRD` at `10 m above ground`, and `DSWRF` at `surface`), fails closed with `src/terraroute/data/products/hrrr_stage4.py::HRRRIdxParseError` if any target is missing, and coalesces adjacent/nearby messages within `DEFAULT_COALESCE_GAP_BYTES` (`65,536` bytes) into minimal `src/terraroute/data/products/hrrr_stage4.py::ByteRangeRequest` objects (`HRRRByteRangePlan`), cutting transfer volume by $> 95\%$.
- `src/terraroute/data/products/hrrr_stage4.py::fetch_hrrr_subset` fetches only the planned byte ranges via HTTP `Range:` headers (with SHA-256 atomic local caching and injected offline openers), validates GRIB2 `GRIB...7777` message framing, and hands concatenated messages to `src/terraroute/data/products/hrrr_stage4.py::decode_hrrr_grib2_messages` and `src/terraroute/data/products/hrrr_stage4.py::normalize_hrrr_fields`.

Every HRRR wind decode verifies `uvRelativeToGrid = 1` in the GRIB2 header, enforces `+nadgrids=@null` on the 3 km LCC NCEP sphere (`R = 6,371,229 m`) via `src/terraroute/study/operators/projected.py::validate_datum_policy`, rotates `(u_grid, v_grid)` to Earth-relative `(u_east, v_north)` via `src/terraroute/study/operators/vector.py::rotate_grid_to_earth` (raising `src/terraroute/study/operators/vector.py::UnrotatedVectorError` if unrotated processing is requested), and tags `DSWRF` strictly as `flux_extensive` (`W/m^2`).

### 3.2 NCEP Stage IV Polar Stereographic HRAP Adapter

`src/terraroute/data/products/hrrr_stage4.py::build_stage4_url`, `src/terraroute/data/products/hrrr_stage4.py::fetch_stage4`, `src/terraroute/data/products/hrrr_stage4.py::decode_stage4_grib2`, and `src/terraroute/data/products/hrrr_stage4.py::normalize_stage4_field` ingest hourly CONUS Stage IV QPE (`STAGE4_VARIABLE = "APCP_01H"`, `STAGE4_UNITS = "mm"`, `STAGE4_SEMANTICS = "flux_extensive"`) on the 4.7625 km Polar Stereographic HRAP sphere (`R = 6,371,200 m`). Naive sphere-to-WGS-84 transformations (`+towgs84` or omitted `+nadgrids=@null`) fail closed with `src/terraroute/study/operators/projected.py::DatumMismatchError`. Negative or $\ge 9999$ missing sentinels map to `NaN` while exact dry `0.0 mm` values are preserved.

### 3.3 Stratified Multi-Year Event Selection & All-Dry/Flat QC Stratification

- **Stratified selection (`src/terraroute/data/products/hrrr_stage4.py::select_wave1_synoptic_events`)**: Samples `200`–`400` (`WAVE1_MIN_SYNOPTIC_EVENTS` to `WAVE1_MAX_SYNOPTIC_EVENTS`, default `280`) deterministic `SynopticEvent` instants across `2020`–`2025`, balanced across `(year, season, development_region)` and the four synoptic diurnal slots (`00, 06, 12, 18 UTC`), checking every spatial window and UTC timestamp against `src/terraroute/study/holdout_wave1.py::Wave1HoldoutGuard` (honoring the 7-day buffer prior to held-out year 2026).
- **All-dry / flat QC stratification (`src/terraroute/data/products/hrrr_stage4.py::classify_field_activity`, `src/terraroute/data/products/hrrr_stage4.py::classify_vector_activity`)**: Classifies each coarse field into `active`, `all_dry`, or `flat` using `std(coarse) < eps` (`DEFAULT_FLAT_STD_EPS = 1e-6`) and precipitation wetness threshold (`DEFAULT_WET_THRESHOLD_MM = 0.1 mm`), returning a `src/terraroute/data/products/hrrr_stage4.py::FieldQCReport`.

---

## 4. Wave-1 Estate Builders, MRMS Scale-Up, and IMERG 2025 Completeness

- **HRRR & Stage IV Wave-1 case builders (`src/terraroute/study/estates/hrrr_stage4_cases.py`)**: `hrrr_cases_from_bundle`, `hrrr_cases_for_hour`, `stage4_cases_from_field`, and `stage4_cases_for_hour` enforce `Wave1HoldoutGuard` before any fetch, build `HRRR_WAVE1_GEOMETRIES` / `STAGE4_WAVE1_GEOMETRIES` (`shifted`, `coarsening-f2/4/8`, `refinement-f2`, `unnested-4to3`), partition active vs. dry/flat scenes inside `StratifiedEstateBatch`, stamp QC attributes into pair attributes and `event_index.json`, and publish sharded Schema 0.8 estates (`< 500` objects) via `write_wave1_sharded_estate`.
- **MRMS Wave-1 scale-up (`src/terraroute/study/estates/mrms_scaleup.py`)**: Defines `WAVE1_MRMS_STATIONS` (one ASOS station strictly inside each of the 7 Wave-1 land development blocks), `WAVE1_MRMS_GEOMETRIES`, `discover_wave1`, `select_wave1_mrms_events`, and `cases_for_hour_wave1` returning `MRMSWave1Batch` (`flux_extensive`, `mm`) with QC partitioning behind `Wave1HoldoutGuard`.
- **IMERG 2025 archive completeness helper (`src/terraroute/study/estates/imerg_harmony.py`)**: `cmr_year_search_url`, `check_imerg_archive_completeness`, and `check_imerg_2025_completeness` paginate NASA CMR granule JSON feeds for `COLLECTION_ID = "C2723754864-GES_DISC"` and return `ArchiveCompletenessReport` flagging missing days or duplicate dates caused by Final-run publication latency.

---

## 5. Verification Witnesses

| Requirement / Invariant | Offline Test Witness |
| --- | --- |
| Tier A v2 20,000+ balanced draws across 72 strata behind `Wave1HoldoutGuard` | `tests/test_estates_tier_a_spectral.py::test_tier_a_v2_draws_20000_plus_balanced_cases_honoring_wave1_holdout` |
| Deterministic conservative beats bilinear on high-wavenumber coarsening (`4x`, `8x`) | `tests/test_estates_tier_a_spectral.py::test_tier_a_v2_conservative_beats_bilinear_on_high_wavenumber_coarsening` |
| Tier A v2 LCC & Polar Stereo flux conservation, rotated 2-D vectors, and sharded Schema 0.8 round-trip | `tests/test_estates_tier_a_spectral.py::test_tier_a_v2_projected_lcc_and_polar_stereo_rotated_vectors_and_conservation`, `tests/test_estates_tier_a_spectral.py::test_tier_a_v2_cases_round_trip_through_sharded_schema_08_writer` |
| HRRR `.idx` parser, byte-range coalescing (~5 MB vs ~150 MB), `uvRelativeToGrid = 1`, `DSWRF` `flux_extensive`, and unrotated refusal | `tests/test_hrrr_stage4_product.py::test_hrrr_urls_and_idx_parser_handle_ranges_and_submessages`, `tests/test_hrrr_stage4_product.py::test_hrrr_byte_range_planner_coalesces_adjacent_winds_and_saves_bandwidth`, `tests/test_hrrr_stage4_product.py::test_hrrr_byte_range_fetch_decode_rotation_and_cache` |
| NCEP Stage IV HRAP Polar Stereo `flux_extensive`/`mm` and fail-closed `+nadgrids=@null` datum policy | `tests/test_hrrr_stage4_product.py::test_stage4_adapter_enforces_polar_stereo_nadgrids_null_and_flux_extensive` |
| Stratified 2020–2025 synoptic event selection (200–400 events) and all-dry/flat QC (`std(coarse) < eps`) | `tests/test_hrrr_stage4_product.py::test_dry_and_flat_qc_stratification_separates_degenerate_from_active_scenes`, `tests/test_hrrr_stage4_product.py::test_stratified_multi_year_synoptic_selection_honors_wave1_guard` |
| HRRR & Stage IV sharded Schema 0.8 estates (`< 500` objects), dry/flat separation, and `Wave1HoldoutGuard` enforcement | `tests/test_estates_hrrr_stage4.py::test_hrrr_and_stage4_refuse_held_out_blocks_and_buffer_before_fetch`, `tests/test_estates_hrrr_stage4.py::test_hrrr_nighttime_dswrf_and_dry_stage4_are_flagged_separately_from_active`, `tests/test_estates_hrrr_stage4.py::test_hrrr_and_stage4_write_sharded_schema_08_estates_under_500_objects` |
| MRMS Wave-1 stations, 7-day buffer guard, multi-year coarsening/refinement | `tests/test_estates_mrms_scaleup.py::test_wave1_mrms_stations_lie_strictly_inside_development_blocks`, `tests/test_estates_mrms_scaleup.py::test_discover_wave1_enforces_spatial_and_7day_buffer_guards`, `tests/test_estates_mrms_scaleup.py::test_select_wave1_mrms_events_and_cases_for_hour_wave1_coarsening` |
| IMERG 2025 archive completeness check (complete, latency gaps, duplicates, pagination) | `tests/test_estates_imerg_harmony.py::test_imerg_2025_archive_completeness_complete_incomplete_duplicates_and_pagination` |
