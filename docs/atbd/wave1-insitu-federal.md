# Wave-1 Public-Domain Federal In-Situ Sensitivity Checks and Cross-Resolution Coarsening

## 1. Motivation, License Governance, and Exact Scope Limits

Wave 1 (AMS *Artificial Intelligence for the Earth Systems*, AIES) requires every external verification dataset bundled or referenced in the Zenodo reproducibility package to be 100% public-domain and redistributable without Data Use Agreement (DUA) restrictions, and free from circular assimilation leakage.

Accordingly, `src/terraroute/data/products/insitu_federal.py` and `src/terraroute/study/estates/insitu_validation.py` replace restricted state Mesonets and MUR-assimilated ocean buoys with three anonymous, public-domain U.S. federal archives (17 U.S.C. section 105 / CC0) plus public-domain ASOS wet-hour discovery (`src/terraroute/data/products/asos.py`):

1. **USDA ARS Experimental Watershed Micronets (`usda_ars_micronets`):** Dense sub-grid rain-gauge clusters (`little_washita`, `fort_cobb`, `walnut_gulch`, `goodwin_creek`) where multiple co-located gauges fall inside single 4 km Stage IV or MRMS grid cells, enabling direct empirical measurement of intra-cell representativeness variance.
2. **NOAA U.S. Climate Reference Network (`noaa_uscrn`):** NCEI `hourly02` (`CRNH0203`) hourly precipitation (`flux_extensive`, `mm`) and surface air temperature (`smooth_intensive`, `degC`).
3. **NOAA Surface Radiation Budget Network (`noaa_surfrad`):** GML daily `.dat` downwelling shortwave radiative flux (`DSWRF`, `W/m^2`, `flux_extensive`), aggregated to UTC hourly averages for comparison with hourly NWP radiative flux fields (e.g., NOAA HRRR `DSWRF`).
4. **NOAA/NWS ASOS via IEM (`noaa_iem_asos`):** Tagged in `src/terraroute/data/products/asos.py::NETWORK_ID`, `src/terraroute/data/products/asos.py::LICENSE_CLASS`, and `src/terraroute/data/products/asos.py::ZENODO_REDISTRIBUTABLE` for wet-hour discovery while preserving full Study 1 backward compatibility.

### Explicit Non-Goals and Scope Limits

- **Zero restricted state Mesonets:** Oklahoma Mesonet, New York State Mesonet, Kentucky Mesonet, and West Texas Mesonet DUAs prohibit public Zenodo redistribution. `src/terraroute/data/products/insitu_federal.py::RESTRICTED_NETWORKS` and `src/terraroute/data/products/insitu_federal.py::require_public_domain_network` deterministically refuse all state Mesonet identifiers with `src/terraroute/data/products/insitu_federal.py::RestrictedNetworkError`.
- **Zero MUR-assimilated ocean buoys:** NDBC, TAO/TRITON, and GDP drifter observations are assimilated into JPL MUR SST v4.1; validating MUR SST against assimilated buoys is circular. Both `src/terraroute/data/products/insitu_federal.py::require_public_domain_network` and `src/terraroute/study/estates/insitu_validation.py::PROHIBITED_INSITU_GRID_PRODUCTS` fail closed on buoy networks and `mur_sst` in-situ point evaluations.
- **No unidentifiable single-gauge regridding truth claims:** Real Earth-system products and point gauges are bounded physical realism checks, never atmospheric truth. Single-station discrepancies cannot mathematically separate regridding error, sub-grid representativeness variance, and product retrieval/model bias.

---

## 2. Public-Domain Federal Archive Adapters, QC, and Strict UTC Alignment

All network fetches in `src/terraroute/data/products/insitu_federal.py` pass through an injected `url -> bytes` `src/terraroute/data/products/insitu_federal.py::Opener` so all automated tests execute 100% offline against deterministic fixtures.

### 2.1 License Registry

`src/terraroute/data/products/insitu_federal.py::PUBLIC_DOMAIN_NETWORKS` stores an immutable `src/terraroute/data/products/insitu_federal.py::NetworkLicenseRecord` for each admitted federal network enforcing `license_class == "public_domain_federal"` (`src/terraroute/data/products/insitu_federal.py::LICENSE_CLASS_PUBLIC_DOMAIN`), `zenodo_redistributable == True`, and `requires_dua == False`. Any unlisted or denylisted identifier fails closed inside `src/terraroute/data/products/insitu_federal.py::require_public_domain_network` and `src/terraroute/data/products/insitu_federal.py::InSituObservation`.

### 2.2 Strict UTC Timestamp Alignment

- `src/terraroute/data/products/insitu_federal.py::require_utc_timestamp` refuses any naive `datetime` (`tzinfo is None` or `utcoffset() is None`) with `src/terraroute/data/products/insitu_federal.py::FederalInSituDecodeError` and normalizes offset-bearing timestamps to UTC.
- `src/terraroute/data/products/insitu_federal.py::parse_strict_utc_iso` enforces an explicit timezone designator (`Z` or numeric offset) on ISO-8601 inputs.
- `src/terraroute/data/products/insitu_federal.py::align_timestamp_to_utc_hour` aligns aware timestamps to the nearest UTC hour within a bounded tolerance (`[0, 30]` minutes), returning `None` outside tolerance.
- NOAA USCRN's `2400` end-of-day UTC stamp (`src/terraroute/data/products/insitu_federal.py::parse_uscrn_hourly02`) maps deterministically to the following UTC date at `00:00Z`.
- NOAA SURFRAD sub-hourly observations (`src/terraroute/data/products/insitu_federal.py::parse_surfrad_dat`) cross-check day-of-year (`jday`) against calendar `(year, month, day)` and aggregate to hourly UTC flux averages via `src/terraroute/data/products/insitu_federal.py::aggregate_surfrad_hourly` under `hour_convention="trailing_end"` (`[H - 1h, H)` mapped to `H:00Z`, matching hourly NWP trailing radiative fluxes) or `"hour_start"`.

### 2.3 QC Flags, Sentinels, and Missing-Station Handling

- Numeric sentinels (`src/terraroute/data/products/insitu_federal.py::MISSING_SENTINELS`: `-99999.0`, `-9999.9`, `-9999.0`, `-999.9`, `-999.0`, `-99.9`, `-99.0`), string missing markers (`M`, `NA`, `NULL`, empty), non-passing QC flags (outside `src/terraroute/data/products/insitu_federal.py::ARS_PASSING_QC_FLAGS` for ARS Micronets, or non-zero `SOLARAD_FLAG` / `qc_dwsolar` for USCRN/SURFRAD), and out-of-range physical readings produce `InSituObservation(..., value=None, qc_passed=False)` rather than silently coercing missing observations to zero.
- `src/terraroute/data/products/insitu_federal.py::filter_valid_observations` retains only `qc_passed=True` finite readings.
- `src/terraroute/data/products/insitu_federal.py::load_ars_micronet_cluster` supports partial station outages (`allow_missing_stations=True`), recording offline or header-only stations in a returned `missing_stations` list while raising `src/terraroute/data/products/insitu_federal.py::FederalInSituFetchError` if every requested station is missing or if `allow_missing_stations=False`.

---

## 3. Sensitivity Evaluators and Mathematical Formulations

Every evaluator in `src/terraroute/study/estates/insitu_validation.py` calls `src/terraroute/study/holdout_wave1.py::Wave1HoldoutGuard.check_window` and `src/terraroute/study/holdout_wave1.py::Wave1HoldoutGuard.check_time` before scoring, ensuring Stage E0 spatial ($\ge 400\ \text{km}$) and temporal ($\ge 7\ \text{day}$ + full held-out calendar year) isolation is never bypassed.

Grid-to-point cell lookup (`src/terraroute/study/estates/insitu_validation.py::locate_cell_for_point` and `src/terraroute/study/estates/insitu_validation.py::extract_grid_value_at_point`) handles both rectilinear `src/terraroute/study/operators/geographic.py::GeoGrid` (normalizing `-180..180` vs. `0..360` longitude conventions) and `src/terraroute/study/operators/projected.py::ProjectedGrid` (projecting through `grid.geographic_crs -> grid.crs` under NCEP `+nadgrids=@null` policy).

### 3.1 Dense USDA ARS Micronet Cluster Evaluator (`support_matched_dense_cluster`)

In `src/terraroute/study/estates/insitu_validation.py::evaluate_dense_micronet_cluster`, co-located gauges falling inside grid cell $c = (i_y, i_x)$ with $n_c \ge \text{min\_gauges\_per\_cell} \ge 2$ QC-passed observations $\{y_{c,1}, \dots, y_{c,n_c}\}$ yield a `src/terraroute/study/estates/insitu_validation.py::CellClusterSummary`:

\[
\bar{y}_c = \frac{1}{n_c}\sum_{i=1}^{n_c} y_{c,i}, \qquad
s_c^2 = \frac{1}{n_c - 1}\sum_{i=1}^{n_c} (y_{c,i} - \bar{y}_c)^2, \qquad
\operatorname{SE}_c = \frac{s_c}{\sqrt{n_c}}, \qquad
e_c = \hat{g}_c - \bar{y}_c
\]

where $\hat{g}_c$ is the gridded value in cell $c$, $s_c^2$ directly measures empirical intra-cell representativeness variance, and $\operatorname{SE}_c$ quantifies finite-sample gauge-mean uncertainty. Across $M$ evaluated cells (`src/terraroute/study/estates/insitu_validation.py::DenseClusterSensitivityResult`, stamped with `src/terraroute/study/estates/insitu_validation.py::SENSITIVITY_DENSE_CLUSTER`):

\[
s_{\text{pooled}} = \sqrt{\frac{\sum_{c=1}^{M} (n_c - 1) s_c^2}{\sum_{c=1}^{M} (n_c - 1)}}, \qquad
\operatorname{RMSE}_{\text{excess}} = \sqrt{\max\!\left(0,\; \frac{1}{M}\sum_{c=1}^{M} e_c^2 - \frac{1}{M}\sum_{c=1}^{M} \frac{s_c^2}{n_c}\right)}.
\]

### 3.2 Single-Station USCRN / SURFRAD Check (`confounded_upper_bound`)

For one gauge inside a grid cell, the observed discrepancy decomposes as

\[
\hat{g}_c - y_{\text{point}} = \underbrace{(\hat{g}_c - g_c^{\text{native}})}_{\text{regridding error}} + \underbrace{(g_c^{\text{native}} - \mu_c)}_{\text{product / retrieval bias}} + \underbrace{(\mu_c - y_{\text{point}})}_{\text{sub-grid representativeness}}
\]

where $\mu_c$ is the unobserved true cell mean. Because the three terms cannot be identified separately from a single station per cell, `src/terraroute/study/estates/insitu_validation.py::evaluate_single_station_sensitivity` returns `src/terraroute/study/estates/insitu_validation.py::SingleStationSensitivityResult` and `src/terraroute/study/estates/insitu_validation.py::StationComparisonRecord` instances explicitly locked to:

- `sensitivity_class = "confounded_upper_bound"` (`src/terraroute/study/estates/insitu_validation.py::SENSITIVITY_CONFOUNDED_UPPER_BOUND`)
- `identifies_regridding_truth = False`
- `variance_decomposition_identifiable = False`

### 3.3 Cross-Resolution Coarsening (`1 km MRMS -> 4 km Stage IV`)

`src/terraroute/study/estates/insitu_validation.py::evaluate_mrms_to_stage4_coarsening` compares fine `1 km` MRMS precipitation coarsened onto the `4 km` NCEP Stage IV Polar Stereographic HRAP target grid via `src/terraroute/study/operators/projected.py::regrid_projected_timed` directly at matched target cell support (`src/terraroute/study/estates/insitu_validation.py::CrossResolutionCoarseningResult`, `src/terraroute/study/estates/insitu_validation.py::CrossResolutionMethodSummary`, `src/terraroute/study/estates/insitu_validation.py::SENSITIVITY_CROSS_RESOLUTION`).

- Requires strict coarsening: target median cell scale $\sqrt{A_{\text{dst}}} > \sqrt{A_{\text{src}}}$.
- Computes pre-execution source scale `scale_src` strictly from the fine `mrms_values` input via `src/terraroute/eval/metrics.py::source_scale` without inspecting `stage4_values`.
- Reports both pure operator transformation discrepancy against first-order area-conservative coarsening (`vs_conservative_rmse`, `vs_conservative_nrmse`, `conservation_defect_rel`) and support-matched cross-product discrepancy against Stage IV (`vs_stage4_rmse`, `vs_stage4_mae`, `vs_stage4_bias`, `total_volume_ratio_vs_stage4`, `wet_fraction_coarsened`, `wet_fraction_stage4`), avoiding point-to-grid double-penalty bias while keeping Stage IV explicitly labeled as an independent operational QPE cross-check rather than atmospheric truth.

---

## 4. Automated Verification Witnesses

| Invariant | Witness in `tests/` |
| --- | --- |
| License registry admits only `public_domain_federal` Zenodo-redistributable networks; refuses OK/NY/KY/WTX Mesonets & NDBC/TAO/GDP buoys | `tests/test_insitu_federal_product.py::test_public_domain_registry_admits_only_zenodo_redistributable_federal_networks`, `tests/test_insitu_federal_product.py::test_restricted_state_mesonets_and_assimilated_buoys_are_deterministically_refused` |
| Strict UTC timestamp alignment refuses naive timestamps and normalizes offsets | `tests/test_insitu_federal_product.py::test_require_utc_timestamp_refuses_naive_and_normalizes_offsets`, `tests/test_insitu_federal_product.py::test_parse_strict_utc_iso_refuses_naive_iso_strings`, `tests/test_insitu_federal_product.py::test_align_timestamp_to_utc_hour_enforces_tolerance_and_refuses_naive` |
| ARS Micronets QC flags, sentinels, range checks, naive refusal, and missing-station handling | `tests/test_insitu_federal_product.py::test_parse_ars_micronet_csv_handles_qc_sentinels_offsets_and_range_failures`, `tests/test_insitu_federal_product.py::test_parse_ars_micronet_csv_refuses_naive_timestamps_and_restricted_watersheds`, `tests/test_insitu_federal_product.py::test_load_ars_micronet_cluster_handles_missing_and_header_only_stations` |
| USCRN `hourly02` (`2400` UTC rollover, sentinels, `SOLARAD_FLAG`) and SURFRAD `DSWRF` (`flux_extensive`, `jday`, hourly binning) | `tests/test_insitu_federal_product.py::test_uscrn_url_fetch_and_parse_precip_temp_and_solarad`, `tests/test_insitu_federal_product.py::test_surfrad_url_fetch_parse_and_hourly_aggregation`, `tests/test_insitu_federal_product.py::test_surfrad_parse_rejects_jday_mismatch_and_naive_observation_init` |
| ASOS backward compatibility and public-domain federal provenance tags | `tests/test_asos.py::test_asos_declares_public_domain_federal_provenance` |
| Dense ARS Micronet cluster exact intra-cell sample variance on `GeoGrid` and Stage IV Polar Stereographic `ProjectedGrid` | `tests/test_estates_insitu.py::test_dense_micronet_cluster_computes_exact_intra_cell_variance_on_geogrid`, `tests/test_estates_insitu.py::test_dense_micronet_cluster_works_on_stage4_polar_stereographic_grid`, `tests/test_estates_insitu.py::test_dense_micronet_cluster_enforces_guard_min_gauges_and_utc` |
| Single-station USCRN/SURFRAD explicitly flagged `confounded_upper_bound`; refuses restricted networks and `mur_sst` | `tests/test_estates_insitu.py::test_single_station_uscrn_and_surfrad_flag_confounded_upper_bound`, `tests/test_estates_insitu.py::test_single_station_refuses_restricted_mesonets_buoys_and_mur_sst` |
| Cross-resolution coarsening (`1 km MRMS -> 4 km Stage IV`) at matched support, zero reference leakage, and `Wave1HoldoutGuard` enforcement | `tests/test_estates_insitu.py::test_mrms_to_stage4_coarsening_compares_at_matched_4km_support`, `tests/test_estates_insitu.py::test_mrms_to_stage4_coarsening_refuses_non_coarsening_and_held_out_data` |
