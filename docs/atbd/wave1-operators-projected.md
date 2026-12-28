# Wave-1 ATBD Supplement: Projected Grids, Mask Normalization, Higher-Order Patch, and Vector Wind Rotation

## 1. Scope

This Algorithm Theoretical Basis Document (ATBD) supplement documents the Wave-1 horizontal operator extensions implemented under `src/terraroute/study/operators/`:

- Extended geographic operators (`src/terraroute/study/operators/geographic.py`) adding ESMF higher-order `patch` / `bicubic` recovery alongside `nearest`, `bilinear`, and `conservative`, plus explicit `FRACAREA` vs. `DESTAREA` normalization and `src_mask` / `dst_mask` support.
- `pyproj`-backed projected grids (`src/terraroute/study/operators/projected.py`) for NOAA HRRR 3 km Lambert Conformal Conic (LCC) and NCEP Stage IV HRAP ~4.7625 km Polar Stereographic projections enforcing the NCEP GRIB2 spherical-Earth `+nadgrids=@null` datum policy and failing closed on naive sphere-to-WGS-84 datum conflation.
- Earth-relative vector wind rotation and 3-D Cartesian tangent-plane transport (`src/terraroute/study/operators/vector.py`) for grid-relative winds (`uvRelativeToGrid = 1`), deterministically refusing unrotated scalar averaging.
- Vector error, dynamical, distortion, and runtime/memory diagnostics (`src/terraroute/study/operators/diagnostics.py`).

Geostationary ABI fixed-grid and VIIRS swath/parallax operators remain out of scope here and are deferred to Wave 2.

---

## 2. Extended Operators, `bicubic`/`patch`, and `FRACAREA` vs. `DESTAREA` Mask Policies

### 2.1 Higher-Order `patch` / `bicubic` Operator

`src/terraroute/study/operators/geographic.py::EXTENDED_METHODS` extends the Phase-1 baseline trio (`src/terraroute/study/operators/geographic.py::METHODS`) with `patch` and its taxonomy alias `bicubic`, both mapped in `src/terraroute/study/operators/geographic.py::ESMF_METHODS` to ESMF's second-order polynomial patch recovery (`ESMF_REGRIDMETHOD_PATCH`, exposed through `src/terraroute/study/operators/geographic.py::patch_regrid` and `src/terraroute/study/operators/geographic.py::bicubic_regrid`). Patch recovery fits least-squares bicubic patches over neighboring source stencils and preserves constants to $10^{-12}$ while strictly reducing RMSE relative to bilinear interpolation on smooth geophysical fields (e.g., SST). Boundary policy matches bilinear (`unmapped_to_nan=True`, `extrap_method=None`, `periodic=source.periodic`).

### 2.2 Explicit `FRACAREA` vs. `DESTAREA` Mask Policies

Let $m_s \in \{0, 1\}$ denote the source validity mask (`src_mask`), $m_t \in \{0, 1\}$ the target validity mask (`dst_mask`), $\Omega_{t,s}$ the ESMF spherical polygon overlap area between target cell $t$ and valid source cell $s$ ($m_s = 1$), and $A_t$ the ESMF polygon area of target cell $t$. `src/terraroute/study/operators/geographic.py::MASK_POLICIES` exposes two explicit conservative normalization policies via `src/terraroute/study/operators/geographic.py::conservative_regrid`, `src/terraroute/study/operators/geographic.py::regrid_timed`, and `src/terraroute/study/operators/projected.py::regrid_projected_timed`:

1. **`FRACAREA` (`mask_policy="fracarea"`, ESMF `conservative_normed`, default):**
   $$w^{\mathrm{frac}}_{t,s} = \frac{m_t \, m_s \, \Omega_{t,s}}{\sum_{s'} m_{s'} \, \Omega_{t,s'}}$$
   Dividing by the valid source-covered area of target cell $t$ ensures any constant masked field (such as coastal SST $T_s = 295\ \mathrm{K}$ on ocean cells) maps to $295\ \mathrm{K}$ within $10^{-12}$ on every partially or fully covered coastal target cell, while completely unmapped or `dst_mask`-excluded cells return `NaN`. Because partially covered cells are normalized up to full cell area, `FRACAREA` does **not** conserve the masked extensive integral $\sum_t \hat{f}_t A_t$.

2. **`DESTAREA` (`mask_policy="destarea"`, ESMF `conservative`):**
   $$w^{\mathrm{dest}}_{t,s} = \frac{m_t \, m_s \, \Omega_{t,s}}{A_t}$$
   Normalizing by full target cell area $A_t$ scales partially covered coastal cells by their valid overlap fraction $f_{\mathrm{cov},t} = (\sum_{s'} m_{s'} \Omega_{t,s'}) / A_t$, preserving the masked extensive integral:
   $$\sum_{t:\, \text{mapped}} \hat{f}_t A_t = \sum_{s:\, m_s = 1} f_s A_s$$
   to machine precision ($< 10^{-12}$ relative) whenever the target domain covers the valid source support.

---

## 3. Projected Grids and NCEP GRIB2 Spherical-Earth Datum Policy

### 3.1 `ProjectedGrid` Definitions

`src/terraroute/study/operators/projected.py::ProjectedGrid` represents regular 1-D metre cell-edge grids in a `pyproj`-backed CRS and converts 2-D cell centres (`ProjectedGrid.lon_lat_centers`) and cell corners (`ProjectedGrid.lon_lat_corners`) into curvilinear ESMF/xESMF datasets (`ProjectedGrid.to_dataset`):

- **NOAA HRRR 3 km LCC** (`src/terraroute/study/operators/projected.py::ProjectedGrid.hrrr_lcc`): NCEP GRIB2 Grid Definition Template 3.30, tangent Lambert Conformal Conic with $\phi_1 = \phi_2 = \phi_0 = 38.5^\circ\mathrm{N}$, $\lambda_0 = -97.5^\circ\mathrm{E}$, $\Delta x = \Delta y = 3000\ \mathrm{m}$, SW cell centre $(\phi_{1,\mathrm{sw}}, \lambda_{1,\mathrm{sw}}) = (21.138123^\circ\mathrm{N}, -122.719528^\circ\mathrm{E})$, spherical Earth radius `NCEP_SPHERE_RADIUS_M = 6371229.0 m` (Code Table 3.2 value 6), and `uv_relative_to_grid=True`.
- **NCEP Stage IV HRAP Polar Stereographic** (`src/terraroute/study/operators/projected.py::ProjectedGrid.stage4_polar_stereographic`): NCEP GRIB2 Grid Definition Template 3.20, North Polar Stereographic with $\phi_0 = 90^\circ\mathrm{N}$, true-scale latitude $\phi_{\mathrm{ts}} = 60^\circ\mathrm{N}$, orienting meridian $\lambda_0 = -105^\circ\mathrm{E}$, $\Delta x = \Delta y = 4762.5\ \mathrm{m}$ at $60^\circ\mathrm{N}$, SW cell centre $(23.117^\circ\mathrm{N}, -119.023^\circ\mathrm{E})$, spherical Earth radius `HRAP_SPHERE_RADIUS_M = 6371200.0 m` (Code Table 3.2 value 1; also supports `6371229.0 m`), and `uv_relative_to_grid=True`.

True Earth cell areas (`ProjectedGrid.cell_areas_km2`) divide the projected map cell area $\Delta x \Delta y$ by `pyproj`'s exact Jacobian areal scale factor $J = dA_{\mathrm{map}} / dA_{\mathrm{earth}}$ (`ProjectedGrid.areal_scale_factors`).

### 3.2 `+nadgrids=@null` Datum Policy and ~18 km Shift Detection

NCEP GRIB2 operational grids define geographic coordinates directly on a spherical Earth ($a = b = R$). If spherical coordinates are passed through a naive 3-D geocentric sphere-to-WGS-84 ellipsoid transformation (e.g., `+towgs84=0,0,0` or `+proj=cart +a=R +b=R -> +inv +proj=cart +ellps=WGS84`), geocentric spherical latitude $\phi_c$ is converted to geodetic WGS-84 latitude $\phi_g$, producing a systematic latitude error of approximately $0.166^\circ$ ($\approx 18.5\ \mathrm{km}$) at $60^\circ\mathrm{N}$ and $0.192^\circ$ ($\approx 21.4\ \mathrm{km}$) at $45^\circ\mathrm{N}$.

TerraRoute enforces the NCEP `+nadgrids=@null` datum policy in `src/terraroute/study/operators/projected.py::check_proj4_datum_policy` and `src/terraroute/study/operators/projected.py::validate_datum_policy`:

- All spherical projections under `datum_policy="nadgrids_null"` (default) must explicitly carry `+nadgrids=@null` and must not carry `+towgs84` or `+datum=WGS84` / `+ellps=WGS84`; violations raise `src/terraroute/study/operators/projected.py::DatumMismatchError` unless `datum_policy="explicit_transform"` is explicitly authorized.
- `src/terraroute/study/operators/projected.py::detect_sphere_wgs84_datum_shift` quantifies the exact great-circle displacement (metres and degrees) between `+nadgrids=@null` spherical coordinates and naive `+towgs84=0,0,0` geocentric conversion, flagging shifts above `SPHERE_TO_WGS84_SHIFT_THRESHOLD_M = 1000.0 m`.
- Against independent closed-form Snyder (1987) spherical LCC and Polar Stereographic equations, `+nadgrids=@null` coordinates agree to $< 10^{-5}\ \mathrm{m}$ (well inside the `DEFAULT_DATUM_TOLERANCE_M = 1.0 m` requirement).

---

## 4. Earth-Relative Vector Wind Rotation (`uvRelativeToGrid = 1`)

### 4.1 Meridian Convergence and Orthogonal Frame Rotation

On a conformal projection, let $\theta(\lambda, \phi)$ denote the meridian convergence angle (positive counterclockwise from grid $+x$ to local true East, matching `pyproj.Proj.get_factors(...).meridian_convergence`):

- **Lambert Conformal Conic** (`src/terraroute/study/operators/vector.py::lcc_meridian_convergence_deg`):
  $$\theta = n \cdot \mathrm{wrap}_{(-180^\circ, 180^\circ]}(\lambda - \lambda_0), \qquad n = \begin{cases}\sin\phi_1 & \phi_1 = \phi_2 \\ \dfrac{\ln(\cos\phi_1 / \cos\phi_2)}{\ln\!\bigl(\tan(\pi/4 + \phi_2/2) / \tan(\pi/4 + \phi_1/2)\bigr)} & \phi_1 \ne \phi_2\end{cases}$$
- **Polar Stereographic** (`src/terraroute/study/operators/vector.py::polar_stereographic_meridian_convergence_deg`):
  $$\theta = \mathrm{sign}(\phi_0) \cdot \mathrm{wrap}_{(-180^\circ, 180^\circ]}(\lambda - \lambda_0)$$

The orthogonal rotation between grid-relative $(u_g, v_g)$ and Earth-relative $(u_E, v_N)$ implemented in `src/terraroute/study/operators/vector.py::rotate_grid_to_earth` and `src/terraroute/study/operators/vector.py::rotate_earth_to_grid` is:

$$\begin{pmatrix} u_E \\ v_N \end{pmatrix} = \begin{pmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} u_g \\ v_g \end{pmatrix}, \qquad \begin{pmatrix} u_g \\ v_g \end{pmatrix} = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix} \begin{pmatrix} u_E \\ v_N \end{pmatrix}$$

### 4.2 3-D Cartesian Tangent-Plane Transport and Unrotated Refusal

To avoid polar and curved-meridian coordinate discontinuities during scalar weight application, `src/terraroute/study/operators/vector.py::regrid_vector_timed` maps rotated Earth-relative winds $(u_E, v_N)$ onto 3-D ECEF Cartesian vectors (`src/terraroute/study/operators/vector.py::earth_to_cartesian_3d`), applies the chosen ESMF scalar operator to $(V_x, V_y, V_z)$, and projects back onto the target grid's local tangent basis (`src/terraroute/study/operators/vector.py::cartesian_3d_to_earth`):

$$\begin{aligned}
V_x &= -u_E \sin\lambda - v_N \sin\phi \cos\lambda, \\
V_y &= u_E \cos\lambda - v_N \sin\phi \sin\lambda, \\
V_z &= v_N \cos\phi
\end{aligned}$$

`src/terraroute/study/operators/vector.py::refuse_unrotated_vector_average`, `src/terraroute/study/operators/vector.py::scalar_average_vector`, `src/terraroute/study/operators/vector.py::VectorField`, and `src/terraroute/study/operators/vector.py::regrid_vector_timed` deterministically raise `src/terraroute/study/operators/vector.py::UnrotatedVectorError` whenever a caller attempts unrotated scalar averaging (`rotate=False`) or supplies contradictory metadata (`uv_relative_to_grid=True` paired with `frame="earth_relative"`).

---

## 5. Vector Diagnostics and Runtime/Memory Telemetry

`src/terraroute/study/operators/diagnostics.py::compute_vector_diagnostics` and `src/terraroute/study/operators/diagnostics.py::evaluate_vector_regrid` report the complete `src/terraroute/study/operators/diagnostics.py::VectorDiagnostics` record:

| Metric | Symbol / Function | Mathematical Definition & Units |
| --- | --- | --- |
| Vector RMSE | `src/terraroute/study/operators/diagnostics.py::vector_rmse` | $\sqrt{\sum_c w_c \|\mathbf{V}_{\mathrm{pred},c} - \mathbf{V}_{\mathrm{ref},c}\|^2 / \sum_c w_c}$ ($\mathrm{m\,s^{-1}}$) |
| Speed bias | `src/terraroute/study/operators/diagnostics.py::speed_bias` | $\sum_c w_c (\|\mathbf{V}_{\mathrm{pred},c}\| - \|\mathbf{V}_{\mathrm{ref},c}\|) / \sum_c w_c$ ($\mathrm{m\,s^{-1}}$) |
| Circular angular error | `src/terraroute/study/operators/diagnostics.py::circular_angular_error_deg` | Area-weighted mean and RMSE of $|\operatorname{atan2}(u_r v_p - v_r u_p,\ u_r u_p + v_r v_p)|$ in degrees, masked strictly to cells with $\|\mathbf{V}_{\mathrm{ref}}\| > 1.0\ \mathrm{m\,s^{-1}}$ (`DEFAULT_ANGLE_SPEED_THRESHOLD_MS`) |
| Vorticity & divergence RMSE | `src/terraroute/study/operators/diagnostics.py::vorticity_and_divergence`, `src/terraroute/study/operators/diagnostics.py::vorticity_divergence_rmse` | Spherical metric derivatives on `GeoGrid` and exact conformal map-factor identities $\zeta = m^2(\partial_x(v_g/m) - \partial_y(u_g/m))$, $\delta = m^2(\partial_x(u_g/m) + \partial_y(v_g/m))$ on `ProjectedGrid` ($\mathrm{s}^{-1}$) |
| Kinetic energy ratio | `src/terraroute/study/operators/diagnostics.py::kinetic_energy_ratio` | $\sum_c w_c \|\mathbf{V}_{\mathrm{pred},c}\|^2 / \sum_c w_c \|\mathbf{V}_{\mathrm{ref},c}\|^2$ (dimensionless) |
| Jacobian distortion | `src/terraroute/study/operators/diagnostics.py::jacobian_distortion` | Quantiles (`min`, `p50`, `p95`, `max`), `ratio_max_min`, and $\max|\ln J|$ of areal Jacobian $J = dA_{\mathrm{map}}/dA_{\mathrm{earth}}$ |
| Execution telemetry | `src/terraroute/study/operators/diagnostics.py::measure_execution`, `src/terraroute/study/operators/diagnostics.py::current_peak_rss_mb` | Wall-clock duration `wall_time_ms` (ms) and cross-platform process peak RSS `peak_rss_mb` (MB from `resource.getrusage`) |

---

## 6. Verification Witnesses

| Invariant / Requirement | Test Witness |
| --- | --- |
| `patch` / `bicubic` constant preservation ($10^{-12}$) and smooth-field accuracy vs. `bilinear` | `tests/test_study_operators.py::test_patch_and_bicubic_preserve_constants_and_beat_bilinear_on_smooth_sst` |
| Coastal constant-SST preservation ($10^{-12}$) under `FRACAREA` and masked integral conservation ($< 10^{-12}$) under `DESTAREA` | `tests/test_study_operators.py::test_coastal_mask_fracarea_preserves_constant_sst_and_destarea_conserves_integral`, `tests/test_operators_projected.py::test_projected_coastal_masks_separate_fracarea_and_destarea` |
| HRRR 3 km LCC and Stage IV Polar Stereographic match Snyder spherical references within $< 1\ \mathrm{m}$ under `+nadgrids=@null` | `tests/test_operators_projected.py::test_hrrr_lcc_matches_ncep_spherical_reference_within_one_meter`, `tests/test_operators_projected.py::test_stage4_polar_stereographic_matches_reference_within_one_meter` |
| Naive sphere-to-WGS-84 ~18 km shift detection and fail-closed `DatumMismatchError` refusal | `tests/test_operators_projected.py::test_naive_sphere_to_wgs84_triggers_18km_shift_detection_and_refusal` |
| Exact meridian convergence, deterministic refusal of unrotated `uvRelativeToGrid = 1`, pure-zonal & solid-body rotation recovery, and vector diagnostics | `tests/test_operators_vector.py::test_meridian_convergence_matches_pyproj_for_lcc_and_polar_stereographic`, `tests/test_operators_vector.py::test_unrotated_scalar_averaging_of_grid_relative_winds_is_refused`, `tests/test_operators_vector.py::test_pure_zonal_wind_rotation_eliminates_grid_convergence_error`, `tests/test_operators_vector.py::test_solid_body_rotation_wind_on_hrrr_and_stage4_preserves_dynamics`, `tests/test_operators_vector.py::test_vorticity_and_divergence_match_analytic_solid_body_on_geo_and_projected`, `tests/test_operators_vector.py::test_vector_diagnostics_metrics_calm_mask_branch_cut_jacobian_and_telemetry` |

---

## 7. References

- Haltiner, G. J., & Williams, R. T. (1980). *Numerical Prediction and Dynamic Meteorology* (2nd ed.). Wiley.
- Snyder, J. P. (1987). *Map Projections—A Working Manual*. U.S. Geological Survey Professional Paper 1395. https://doi.org/10.3133/pp1395
- Williamson, D. L., Drake, J. B., Hack, J. J., Jakob, R., & Swarztrauber, P. N. (1992). A standard test set for numerical approximations to the shallow water equations in spherical geometry. *Journal of Computational Physics*, 102(1), 211–224. https://doi.org/10.1016/S0021-9991(05)80016-6
