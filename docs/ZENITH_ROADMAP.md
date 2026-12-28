# TerraRoute Zenith Roadmap: Omni-Parity Across Projections, Satellites, Data Types, and Regridding Techniques

**Status:** Wave 1 hardened across 10 active GitHub issues (`#8`–`#10`, `#12`–`#17`, `#19`); `#11` & `#18` deferred to Wave 2 (*GMD*); baseline Study 1 holdout frozen  
**Target Venues:** *Artificial Intelligence for the Earth Systems* (AIES, AMS) & *Geoscientific Model Development* (GMD, EGU)  
**Downstream Integration Target:** Engine-agnostic `terraroute.advisor.v1` contract for production regridding engines such as Omni Gridder  
**Updated:** December 27, 2026 (10:40 AM CST)

---

## 1. Executive Objective & Three-Wave Publication + Engine Architecture

TerraRoute's December 3, 2026 baseline confirmatory study (`4e6b94e`, 72,616 held-out cases across 12,188 families) proved learned pre-execution routing skill (**H1**, Holm $p = 0.0015$) and calibrated 90% upper error bound coverage (**H2**, Holm $p = 0.020$), while exposing three decisive gaps before peer-reviewed publication and downstream production integration:

1. **H3 vacuity on synthetic fields:** Strict Tier A RMSE tolerances (`0.02`, `0.05`, `0.10`) sat below achievable Conformal Quantile Regression (CQR) bounds (validation median `0.451`), causing safe *validate first* abstention on `98%`–`100%` of Tier A cases and leaving composite H3 inconclusive (`Holm p = 1.0`).
2. **No operational applicability envelope (H4):** Coverage dropped to `79.30%`–`84.15%` on out-of-range Tier A designs 2, 4, and 5, confirming that split-conformal guarantees weaken under covariate shift when no pre-execution applicability gate is enforced.
3. **Narrow geometric, sensor, and operator coverage:** The baseline study evaluated only three operators (`nearest`, `bilinear`, first-order `conservative`) on scalar rectilinear lat-lon grids, deferring coarsening, non-nested/shifted complete-case routing, map projections, polar and geostationary satellite swaths, parallax distortion, spherical equal-area / unstructured meshes, scattered observations, bounded fractions, cell totals, categories, and rotated vector winds.

To resolve these gaps without losing statistical rigor or blurring study boundaries, the Zenith expansion follows a disciplined **Three-Wave + Frozen Baseline** architecture:

- **Frozen Study 1 Baseline (December 3, 2026):** `data/holdout/` (`holdout-manifest.json` and `holdout-manifest.2.json`) and `data/confirmatory/` stay permanently intact and closed for confirmatory re-testing. Every new confirmatory study freezes a fresh append-only held-out manifest before data generation or model fitting.
- **Wave 1 — Paper 1 (AMS *Artificial Intelligence for the Earth Systems*, AIES):** Focused 4-regime core (`Tier A v2` analytic truth on lat-lon/LCC/Polar Stereo + rotated vectors; `MRMS` & `NCEP Stage IV` Polar Stereo precip; `NOAA HRRR` 3 km LCC 10-m Earth-rotated winds `uvRelativeToGrid = 1` + `DSWRF`; `JPL MUR SST v4.1` coastal `FRACAREA`/`DESTAREA`), covering **coarsening (`2x, 4x, 8x`) and refinement** across `{nearest, bilinear, bicubic/patch, conservative}`, constraint-aware H1 regret, split family-level CQR + LTT/RCPS selective risk (**H3**), Ledoit-Wolf Mahalanobis + ensemble-spread applicability envelope (**H4**), and public-domain federal sensitivity checks (`USDA ARS Micronets`, `NOAA USCRN`, `NOAA SURFRAD`). (`GOES-18/19 ABI` parallax, `VIIRS`, `CCMP V3.1`, `CERES SYN1deg`, restricted state Mesonets, and `terraroute.lifecycle` are deferred to Wave 2.)
- **Wave 2 — Paper 2 (EGU *Geoscientific Model Development*, GMD — *TerraRoute v1.0* Model Description Paper + Zenodo DOI):** Complete horizontal **Omni-Parity** across all 6 physical quantity classes (**H5**), all 6 grid topologies and 10 map projections, HEALPix, unstructured meshes, spherical harmonics, scattered `PointList` analysis, exact Ullrich & Taylor (2015, 2016) linear weight-matrix diagnostics, blind pre-hashed **CERFACS** and **MIRA** external benchmarks (**H6b**), operational p50/p95/p99 latency/memory benchmarks, and stabilized **`terraroute.advisor.v1`**. Paper 1 and Paper 2 cross-cite and disclose their scopes cleanly with zero overlapping confirmatory test sets.
- **Wave 3 — *TerraRoute v2.0* (Post-GMD 4D Horizon):** Forward-compatible seams reserved now and activated post-v1.0 for vertical column remapping, temporal axis resampling/aggregation, and multi-satellite GEO/LEO compositing + parallax uncertainty fusion.

```mermaid
flowchart TD
    M0["M0: Fresh Holdout Freeze v2, Schema 0.8/1.0 & ATBD v2.0"] --> M1["M1: Projected, Higher-Order, Categorical, Monotone & Vector Operators"]
    M1 --> M2["M2: Satellite Swath, GEOS Fixed-Grid & CTH Parallax Subsystem"]
    M2 --> M3["M3: HEALPix, Unstructured ESMF Mesh, Spectral & Scattered PointList"]
    M3 --> M4["M4: Six-Class + Satellite + Multi-Projection Dataset Estates"]
    M4 --> M5["M5: Extended Model Ladder, Spectral Comparator & H4 Envelope"]
    M5 --> M6["M6: Preregistration v2, Blind CERFACS/MIRA Hash & Single Confirmatory Run (H1–H6)"]
    M6 --> M7["M7: AIES Paper 1, GMD Paper 2 (+ Zenodo DOI), terraroute.advisor.v1 & v2.0 4D Seams"]
```

---

## 2. Deep Codebase Audit: Current Bottlenecks & MIT/GPL License Fence

Inspecting the current package highlights four architectural constraints that the Omni-Parity upgrade replaces cleanly:

| Module | Current Limitation | Omni-Parity Upgrade |
|---|---|---|
| `src/terraroute/study/operators/geographic.py` | `GeoGrid` only accepts 1-D geographic `lon_edges`/`lat_edges`; `METHODS = ("nearest", "bilinear", "conservative")` maps only to `nearest_s2d`, `bilinear`, and `conservative_normed`. | Polymorphic `GridSpec` supporting 6 topologies and 10 CRS families; multi-backend operator registry (~22 techniques) exposing `FRACAREA`/`DESTAREA`, `src_mask`/`dst_mask`, 2nd-order conservative, EWA, KD-tree, bucket, HEALPix, mesh, spectral, and scattered operators. |
| `src/terraroute/data/contract.py` | Schema `0.7` restricts `SEMANTICS_VALUES` to `("intensive", "extensive", "categorical")` and lacks `cell_total`, `bounded_fraction`, `vector`, CRS/datum metadata, bounds provenance, viewing geometry, and parallax diagnostics. | Advance to **Schema `0.8` / `1.0` Omni Contract** while preserving fail-closed backward read compatibility with `0.2`–`0.7` frozen exports. |
| `src/terraroute/study/features/frame.py` | `_inputs()` computes ground cell spacing strictly from scalar `src_res_deg`/`dst_res_deg` multiplied by `KM_PER_DEG * cos(lat_mid)`, which breaks on projected metres, curved satellite swaths, HEALPix pixels, unstructured polygons, and scattered stations. | Replace degree-scalar formulas with a **4-block topology-agnostic, metric-unit feature extractor** driven directly by source coordinates, Jacobian/chordal cell sizes in km, neighbor-graph gradients, and viewing geometry. |
| `src/terraroute/applicability.py` | Single-stage standardized Euclidean k-NN envelope with a categorical unseen-level veto; lacks physics-based extrapolated-variance dominance and unseen topology/CRS/datum vetoes. | Two-stage pre-execution gate combining robust feature-space OOD detection with physics-based extrapolated-variance dominance plus deterministic CRS/datum/topology admissibility vetoes. |

### MIT / GPL License Boundary (Hard Project Invariant)

TerraRoute ships under the **MIT License**. Core package modules (`src/terraroute/`) may import only MIT/BSD/Apache/LGPL-compatible runtime dependencies (`esmpy`/`xESMF`, `pyresample` LGPL-3.0, `pyproj` MIT, `cdshealpix` Apache-2.0/MIT, `rasterio` BSD, `scipy` BSD, `scikit-learn` BSD, `torch`, `onnxruntime`). **GPL packages (such as CDO or `healpy`) must never be imported or linked into core TerraRoute code**; when used as external reference oracles during verification, they run strictly as isolated subprocesses in separate benchmark environments.

---

## 3. Full Omni Regridding Technique Taxonomy

TerraRoute expands from 3 rectilinear operators to ~22 peer-reviewed horizontal and scattered techniques across four horizontal families, plus declared Wave 3 (v2.0) seams for 4D remapping.

### Family A — Rectilinear & Projected Horizontal Operators (8 Techniques)

| Technique | Mathematical Basis & Policy | Physical Invariants & Failure Modes | Backend / License | Wave |
|---|---|---|---|---|
| `nearest` | Nearest source cell center (`nearest_s2d` / `nearest_d2s`), explicit distance-tie tracking | Preserves exact class codes and bounds; block-aliasing and tie ambiguity at 2:1 / half-cell shifts | `esmpy` / `xESMF` (MIT/UoI) | Baseline + 1 |
| `bilinear` | 4-point C0 tensor-product interpolation; unmapped outside convex hull (`unmapped_to_nan=True`) | Smooth fields, continuous values; non-conservative, unmapped along boundaries/downscaling | `esmpy` / `xESMF` | Baseline + 1 |
| `bicubic` / `patch` | Higher-order polynomial recovery (`esmpy` `patch`) or spline cubic interpolation | Superior RMSE on smooth SST/geopotential fields; Gibbs overshoot on sharp fronts and bounded fractions | `esmpy` / `scipy` | 1–2 |
| `conservative` | 1st-order area-weighted spherical/planar overlap with explicit `FRACAREA` vs. `DESTAREA` + `src_mask`/`dst_mask` | Exact integral conservation on smooth/intermittent totals; step-staircase error on coarse-to-fine downscaling | `esmpy` / `xESMF` | Baseline + 1 |
| `conservative2` | Jones (1999) / `esmpy` `conservative2nd` gradient-corrected 2nd-order conservative | Sharp RMSE reduction vs. 1st-order on smooth fluxes; not guaranteed monotone without limiting | `esmpy` / `xESMF` | 2 |
| `mode` / `largest_area_fraction` | Exact overlap-weighted modal class selection over polygon intersections | Physically sound upscaling/transfer of categorical land cover without numeric averaging artifacts | Exact polygon + `esmpy` | 2 |
| `monotone_conservative` | Bounds-preserving clip-and-assured-sum (CAAS-class) post-limiter on conservative weights | Enforces $[a, b]$ bounds (e.g., `0–100%` sea ice) while preserving domain integral mass | `esmpy` + linear limiter | 2 |
| `vector_regrid` | Earth-relative tangent-plane rotation $(u, v)_{\text{grid}} \to (u_E, v_N) \to \mathbf{R}^3$ prior to scalar remap | Prevents catastrophic directional corruption across curved projected meridians and polar seams | `pyproj` + tangent rotation + `esmpy` | 1–2 |

### Family B — Satellite Swath & Curvilinear Operators (5 Techniques)

| Technique | Mathematical Basis & Policy | Physical Invariants & Failure Modes | Backend / License | Wave |
|---|---|---|---|---|
| `ewa` | Elliptical Weighted Averaging (`ll2cr` + `fornav`) modeling along-scan and cross-scan sensor footprints | Respects anisotropic swath/limb elliptical footprints; non-conservative and parameter-sensitive | `pyresample` (LGPL-3.0) | 1 |
| `bucket_average` | Forward bin-averaging of valid swath pixels landing inside each destination cell | Fast, honest swath coarsening; zero-fill holes when target cells finer than scan spacing | `pyresample.bucket` (LGPL-3.0) | 1 |
| `kdtree_nearest` | Spherical KD-tree nearest swath neighbor within explicit `radius_of_influence_km` | Fast, preserves raw radiances/categories; gaps or duplicate streaking on stretched bow-tie edges | `pyresample.kd_tree` | 1 |
| `kdtree_gauss` | Gaussian-weighted KD-tree swath resampling with configurable `roi_km` and `sigma_km` | Smooth noise suppression across irregular/post-parallax swath points; sensitivity to `roi`/`sigma` tuning | `pyresample.kd_tree` | 1 |
| `curvilinear_conservative` | Area-weighted overlap from 2-D corner polygons (`file_supplied` vs. `reconstructed`) | Preserves integral flux across swath edges; degrades rapidly if reconstructed bounds misrepresent corners or parallax folds | `esmpy` (curvilinear `Grid` w/ corners) | 1–2 |

### Family C — Spherical Equal-Area, Unstructured Meshes & Spectral (5 Techniques)

| Technique | Mathematical Basis & Policy | Physical Invariants & Failure Modes | Backend / License | Wave |
|---|---|---|---|---|
| `ud_grade` | Exact HEALPix `NESTED` $4^k$ hierarchical child mean / exact parent replication (`RING`↔`NESTED` relabeling) | Exact nested conservation and constant-time hierarchy; restricted to $2^k$ `nside` ratios on HEALPix pairs | `cdshealpix` / vectorized NumPy (Apache-2.0/MIT) | 2 |
| `bilinear_healpix` | Two-ring 4-pixel HEALPix angular interpolation onto arbitrary `PointList`, rectilinear, or HEALPix targets | High-accuracy smooth sampling without polar singularities; non-conservative | `cdshealpix` + NumPy weights | 2 |
| `healpix_conservative` | 4-vertex chordal quad vs. exact boundary-densified spherical polygon conservative remap | Measures and warns on chordal pixel-shape defect (up to `19.9%` at `nside=1`, asymptoting to `~10%` on polar-cap corners) | `cdshealpix` boundary densifier + `esmpy` | 2 |
| `mesh_regrid` | `esmpy.Mesh` bilinear, `patch`, 1st-order & 2nd-order conservative over UGRID CSR connectivity | Handles FV3 cubed-sphere, MPAS Voronoi, ICON triangular, and FESOM/SCHISM coastal meshes | `esmpy.Mesh` | 2 |
| `spherical_harmonic` | Spectral transform ($Y_\ell^m$) on full/reduced Gaussian grids (truncation $T_{\max}$) | Spectral accuracy on planetary vorticity/geopotential; Gibbs ringing on localized sharp precipitation | `scipy` / `shtns`-compatible interface | 2 |

### Family D — Scattered & Point-List Analysis (`Grid <-> PointList`, 5 Techniques)

| Direction | Technique | Mathematical Basis & Policy | Key Error & Uncertainty Signal | Backend | Wave |
|---|---|---|---|---|---|
| `Grid -> PointList` | `nearest`, `bilinear`, `bilinear_healpix`, `kdtree_nearest`, `kdtree_gauss` | Station/buoy/flight-track extraction from model or satellite grids | Representativeness gap vs. grid box scale (`variogram_range_km` vs. `ds_km`) | `esmpy` / `pyresample` / `cdshealpix` | 2 |
| `PointList -> Grid` | `idw` | Inverse-distance weighting ($\sum d_i^{-p} z_i / \sum d_i^{-p}$) with radius/neighbor cutoff | Bullseye artifacts and clustering bias on uneven mesonet spacing | Pure vectorized NumPy / `scipy` | 2 |
| `PointList -> Grid` | `cressman` | Iterative successive-correction objective analysis over shrinking influence radii | Sensitivity to first-guess background and radius schedule | Pure NumPy / `scipy` | 2 |
| `PointList -> Grid` | `barnes` | Multi-pass Gaussian distance-weighted objective analysis ($\kappa, \gamma$) | Spectral response attenuation at unresolved station spacing | Pure NumPy / `scipy` | 2 |
| `PointList -> Grid` | `ordinary_kriging` | BLUE variogram-based linear estimator with native kriging variance $\sigma_k^2$ | Directly supplies physics-informed uncertainty when variogram stationarity holds | `scipy` / linear algebra solver | 2 |
| `PointList -> Grid` | `rbf` | Thin-plate spline, multiquadric, or Gaussian radial basis functions with smoothing nugget | Extrapolation blow-up outside station convex hull | `scipy.interpolate.RBFInterpolator` | 2 |

### Family E — Wave 3 (`TerraRoute v2.0`) 4D Multi-Axis Seams (Reserved in Schema)

| Axis | Planned Methods & Constraints | Wave |
|---|---|---|
| **Vertical Column** | `linear_log_pressure`, `linear_pressure`, `linear_height`, `nearest_vertical`, `vertical_conservative_fv` across pressure, hybrid sigma-pressure ($p_k = a_k p_0 + b_k p_s$), ICAO flight levels, and isentropic $\theta$ levels; strict closed-hull policy (refuse surface/top extrapolation). | 3 (v2.0) |
| **Temporal Axis** | `nearest_time`, `linear_time`, `cubic_hermite`, `akima`, `window_mean`, `window_sum` over shared and per-pixel satellite observation clocks with `max_gap_secs` gap refusal. | 3 (v2.0) |
| **Multi-Sensor Compositing** | GEO ring & GEO+LEO precedence fusion (`min_zenith`, `latest`, `windowed_min_zenith`) coupled with parallax-shift uncertainty budgets. | 3 (v2.0) |

---

## 4. Full Map Projection, Grid Topology & Datum/CRS Trap Matrix

TerraRoute explicitly represents grid topology separately from Coordinate Reference System (CRS) projection and Earth datum metadata:

### 4.1 Six Supported Grid Topologies

1. **`rectilinear`** — separable 1-D axes in geographic degrees or projected metres (`[y, x]`), global periodic or regional bounded.
2. **`curvilinear`** — 2-D auxiliary `lat(y, x)` / `lon(y, x)` arrays covering polar-orbiting swaths, geostationary fixed grids converted to 2-D coordinates, rotated-pole atmospheric grids, and tripolar ocean meshes (ORCA/MOM/POP).
3. **`healpix`** — Hierarchical Equal Area isoLatitude Pixelation in `RING` or `NESTED` ordering (`nside = 2^k`).
4. **`unstructured`** — UGRID CSR node/face/connectivity meshes covering cubed-sphere (FV3), icosahedral/centroidal Voronoi (MPAS, ICON), and triangular/mixed finite-element coastal grids (FESOM, SCHISM).
5. **`reduced_gaussian`** — latitude bands with variable longitudinal point count (ECMWF `O96` / `TCo` native carriers).
6. **`point_list`** — unstructured point observations, surface mesonet stations, radiosonde columns, and flight/buoy tracks.

### 4.2 Ten Map Projection Families

| CRS Family | Representative Products / Standards | Geometric Distortion Character |
|---|---|---|
| Geographic (`EPSG:4326`) | GPM IMERG, MRMS, MUR SST, CCMP | Longitudinal convergence $\cos\phi$, periodic `0/360` seam, polar singularity |
| Lambert Conformal Conic (LCC) | NOAA HRRR (3 km), RTMA/URMA (2.5 km) | Shape/angle preserving; rotated grid meridians (`uvRelativeToGrid`) |
| Polar Stereographic | NCEP Stage IV (HRAP ~4 km), AMSR2 ASI, NSIDC CDR (`EPSG:3411`/`3031`) | Area inflation away from standard latitude; pole-centered distortion |
| Albers Equal-Area (`EPSG:5070`) | Annual NLCD CONUS (30 m) | Equal cell area; angular shear off central meridian |
| Lambert Azimuthal Equal-Area (`EPSG:3035`) | Copernicus / European regional domains | Equal cell area; radial azimuth distortion |
| Geostationary Fixed Grid (`+proj=geos`) | GOES-18/19 ABI, Himawari-9 AHI, Meteosat MTG FCI | Oblique limb stretching ($\propto \sec\theta_v$), off-disk mask edges |
| Rotated Pole | CORDEX regional climate ensembles (`EUR-11`) | Shifted pole/equator coordinates requiring rotated-frame alignment |
| Sinusoidal | MODIS Land Tiles (`MOD09GA` / `MCD12Q1`) | Equal-area horizontal parallels; severe diagonal shear near high latitudes |
| Equal-Earth (`EPSG:8857`) | Global thematic / land-surface syntheses | Equal-area pseudo-cylindrical global mapping |
| EASE-Grid 2.0 (`EPSG:6933`) | NASA SMAP L3 soil moisture (36 km / 9 km) | Equal-area cylindrical/azimuthal projection |

### 4.3 Five Deterministic CRS, Datum & Mask Traps

1. **Earth-Model / Datum Sphere Trap:** Meteorological GRIB2 products frequently define coordinates on a spherical Earth (`R = 6,371,229 m`, Code Table 3.2 value 6), whereas satellite and GIS products use WGS-84 (`EPSG:4326`). Silent datum conflation creates a systematic **`0.1669°` (~18.5 km) geodetic-versus-geocentric latitude shift near 60°N**. TerraRoute records `src_datum`/`dst_datum` and enforces an explicit `datum_policy` (`transform`, `assume_same`, or deterministic `refuse`).
2. **Grid-Relative Vector Trap (`uvRelativeToGrid = 1`):** Native HRRR/RTMA LCC and Polar Stereographic winds store components along projected $(x, y)$ axes rather than true east/north. TerraRoute requires rotating vectors to earth-relative east/north via convergence angle before coarsening or scalar interpolation.
3. **Raster Pixel-Interpretation Trap:** Distinguishes `PixelIsArea` (center-shifted by half a pixel relative to UL corner) from `PixelIsPoint` in GeoTIFF/COG metadata.
4. **Coastal & Partial-Coverage Mask Trap:** Explicitly separates `FRACAREA` (mean over covered valid fraction — preserves constant fields at coasts) from `DESTAREA` (scales partial boundary cells down — preserves domain integral against total cell area), plus `src_mask`/`dst_mask` NaN bleed along coastlines and swath edges.
5. **Cell-Bounds Provenance Trap:** Separates `file_supplied` exact corner arrays (`lon_b`/`lat_b`, `bounds`) from `reconstructed` mid-point or `+proj=geos`-derived corners, feeding bounds uncertainty directly into the risk predictor.

---

## 5. Dedicated Satellite & Swath Subsystem (GEO + LEO + Parallax Physics)

Satellite Earth observation is a first-class scientific regime in TerraRoute, not an afterthought:

1. **Geostationary Imagers (`GOES-18/19 ABI L1b/L2`, `Himawari-9 AHI HSD`, `Meteosat MTG FCI`):**
   - Navigates 1-D fixed-grid scan-angle coordinates (`x`, `y` radians) through `+proj=geos` (`pyproj`), applying CF `int16` `scale_factor`/`add_offset` unpacking prior to geolocation and flagging off-disk lines of sight as `NaN` rather than clipping.
   - Quantifies oblique limb pixel growth ($\theta_v \to 70^\circ+$) where footprint area expands severalfold relative to nadir.
2. **Polar-Orbiting Swaths (`VIIRS L1B/L2P`, `MODIS MOD021KM`/`MOD03` & Sinusoidal `MOD09GA`, `AMSR2`, `GPM`, `SMAP`, `Sentinel-2 COG`):**
   - Models 2-D `lat(y, x)`/`lon(y, x)` scan geometry, bow-tie scan-edge overlap/stretching, missing scan lines, and elliptical footprint anisotropy.
   - **Answers the central swath routing gap:** Given viewing zenith, scan anisotropy, spatial smoothness, resolution ratio, and conservation requirements, should an engine select **`ewa`**, **`bucket_average`**, **`kdtree_nearest`**, **`kdtree_gauss`**, or **`curvilinear_conservative`**?
3. **Cloud-Top-Height (CTH) Satellite Parallax Geometry & Routing Impact:**
   - Under oblique satellite viewing zenith $\theta_v$ and azimuth $\phi_v$, an elevated cloud top at height $h$ projects radially away from nadir onto apparent ground coordinates shifted by physical distance $\Delta s \approx h \tan\theta_v$ (modeled exactly via WGS-84 ellipsoid/line-of-sight intersection $Q(q) = P + q\,\hat{u}$). For a 12 km anvil viewed at $\theta_v = 60^\circ$, parallax displacement exceeds **20 km**—ten times larger than raw ABI interpolation RMSE.
   - **Why parallax changes regridding routing fundamentally:** Once pixels are shifted to true cloud-top coordinates $(\lambda_{\text{true}}, \phi_{\text{true}})$, an initially ordered GEO fixed grid becomes an **irregular, non-monotone point cloud** exhibiting occlusions (empty holes behind tall convective towers) and overlapping coordinate folds. Standard ordered `bilinear` breaks or interpolates across gaps, shifting optimal routing toward **`ewa`**, **`kdtree_gauss`**, or **`bucket_average`**.
   - TerraRoute computes explicit pre-execution parallax risk features (`vza_p50_deg`, `vza_p95_deg`, estimated `parallax_shift_p95_km` when CTH or IR $T_b$ + profile height is present, `cth_source`, `parallax_corrected_flag`, `post_parallax_hole_fraction`, `coordinate_fold_fraction`) so the advisor warns when uncorrected parallax dominates transformation error or invalidates ordered-grid assumptions.

---

## 6. Six-Class Physical Quantity & Spatial-Support Taxonomy

TerraRoute upgrades Schema `0.8` / `1.0` from three quantity semantics to **six explicit physical classes** paired with orthogonal `mask_policy`, `normalization`, `frame`, and `bounds_provenance`:

| Physical Quantity Class | Examples & Units | Fundamental Invariant | Deterministic Operator Admissibility |
|---|---|---|---|
| `smooth_intensive` | Air temperature (K), SST ($^\circ$C), brightness temperature (K), SLP (hPa) | Point/cell local value accuracy & gradient fidelity; no integral conservation required | `bilinear`, `bicubic`/`patch`, `bilinear_healpix`, `ewa`, `kdtree_gauss`, `ordinary_kriging`, `rbf`, `spherical_harmonic`, `nearest` (if tolerance permits) |
| `flux_extensive` | Precipitation rate (`mm/h`, `kg m^-2 s^-1`), radiative flux (`W/m^2`), 1-h rainfall depth | Area integral $\int f\,dA$ preserved across variable cell areas | `conservative`, `conservative2`, `curvilinear_conservative`, `healpix_conservative`, `ud_grade`, `bucket_average` |
| `cell_total` | Mass per grid box (`kg/cell`), emission count, population count per cell | Sum over cells $\sum X_i$ preserved directly (converting by cell area $X_i / A_i \to \text{remapped density} \times A_j$); **explicitly distinct from `flux_extensive`** | `conservative` / `conservative2` / `ud_grade` / `healpix_conservative` under explicit total-mass scaling; **hard refusal** of unweighted density/bilinear averaging |
| `bounded_fraction` | Sea-ice concentration (`0–100%`), soil moisture (`0–0.6 m^3/m^3`), cloud mask fraction (`0–1`) | Physical bounds $[a, b]$ + domain mean/integral preservation; zero artificial overshoot above `100%` or below `0%` | `conservative`, `monotone_conservative`, `bilinear` (only where non-overshooting), `nearest`, `ewa`, `bucket_average`; **hard flag/refuse** unconstrained `bicubic`/`patch`/`conservative2` when bound overshoot violates user limit |
| `categorical` | Land cover class (NLCD/WorldCover), cloud phase flag, surface mask | Discrete integer class membership; class-share distribution fidelity | `nearest`, `kdtree_nearest`, `mode` / `largest_area_fraction`; **hard refusal** of any numeric linear/polynomial averaging (`bilinear`, `bicubic`, `ewa`, `kriging`) |
| `vector` | 10-m wind $(u, v)$, ocean current velocity ($\text{m/s}$) | Frame covariance ($u, v$ rotated earth-relative before remap), kinetic energy, peak wind, and angular direction | `vector_regrid` (bilinear/conservative/patch in Earth-relative or tangent $\mathbf{R}^3$ frame); **hard refusal** of unrotated scalar `uvRelativeToGrid = 1` component averaging |

---

## 7. Topology-Agnostic, Metric-Unit Pre-Execution Feature Contract (Schema `0.8 / 1.0`)

Every predictor feature is computed **strictly from source inputs and pre-apply operator/grid geometry** (never from reference fields) across four normalized feature blocks:

1. **Metric & Distortion Geometry:** Physical cell-scale quantiles in kilometres (`src_ds_km_p10`, `p50`, `p90`; `dst_ds_km_p10`, `p50`, `p90`), cell aspect anisotropy (`p50`, `p95`), Jacobian area-distortion ratio, effective resolution ratio quantiles (`dst_ds / src_ds`), `operation_direction` (`refinement`, `coarsening`, `same_scale_shift`, `mixed_swath`), `src_geometry_class`, `dst_geometry_class`, `src_crs_family`, `dst_crs_family`, `bounds_provenance` (`file_supplied`, `reconstructed`, `none`), `datum_mismatch_flag`, `periodic_seam_flag`, `pole_crossing_flag`, `grid_relative_vector_flag`.
2. **Satellite & Viewing Geometry:** Viewing zenith quantiles (`vza_p50_deg`, `vza_p95_deg`, `vza_max_deg`), limb Jacobian stretch factor ($\sec\theta_v$), off-disk/outside-swath fraction, bow-tie scan-edge overlap ratio, `parallax_corrected_flag`, `cth_source` (`none`, `l2_product`, `ir_profile_est`, `fixture`), `parallax_shift_p95_km`, `post_parallax_hole_fraction`, `coordinate_fold_fraction` (zero with validity flag on non-satellite grids).
3. **Field Texture, Spectral & Support:** `mask_fraction`, coastal/NaN-boundary adjacency fraction, `zero_fraction`, `value_discreteness`, bound-proximity fraction (share within `5%` of $[a, b]$), neighbor-graph gradient quantiles (`grad_p50`, `grad_p95` normalized per km), empirical `variogram_range_km`, isotropic 2-D spectral slope $\beta$ & Skamarock effective resolution ratio (computed where domain spans $\ge 64$ valid cells), and `remapping_provenance` (`native_obs`, `native_model`, `already_remapped`).
4. **Pre-Apply Operator & Weight Diagnostics:** Exact Ullrich & Taylor (2015, 2016) linear-operator diagnostics computed directly from sparse weights prior to data application—row-sum consistency defect $\max|1 - \sum_j W_{ij}|$, area-weighted column conservation defect, negative-weight fraction and magnitude, stencil cardinality quantiles, unmapped destination fraction, distance-tie fraction, HEALPix chordal area defect—paired with direct-method parameters (`ewa_weight_distance_max`, `kdtree_roi_km`, `kdtree_sigma_km`, spectral $T_{\max}$, scattered neighbor count).

---

## 8. Formal Confirmatory Hypothesis Suite (H1–H6, Fresh Preregistered Holdout)

All six hypotheses are evaluated once on a freshly frozen, append-only held-out manifest using whole-family cluster bootstrap resamples and Holm-Bonferroni familywise error control ($\alpha = 0.05$).

| ID | Hypothesis | Core Estimator & Comparators | Formal Confirmatory Pass Criteria | Target Wave / Venue |
|---|---|---|---|---|
| **H1** | **Learned Routing Skill** | Extended-budget (`>60`-epoch) multi-seed CNNs, GBDT, and multi-scale/spectral fusion vs. strongest validation-chosen fixed rule **and** physics-informed baselines (**variogram estimation variance** + **spectral extrapolation** Blu & Unser / RainFARM) | Strictly positive mean excess skill ($> 0$ lower RMSE/MAE/skill loss) against *both* fixed rules and physics baselines across refinement, coarsening, non-nested, and shifted complete-case configurations; Holm-adjusted $p \le 0.05$ | Wave 1 (AIES) & Wave 2 (GMD) |
| **H2** | **Calibrated Upper Error Bounds** | Heteroscedastic 90% conformal bounds (CQR vs. locally weighted vs. family-level hierarchical conformal per Lee et al. 2026) | Marginal coverage exceeds the `85%` confirmatory floor (`1 - alpha - 0.05`) across unseen regions, unseen years, projections, satellite families, and quantity classes; family-level ($K \ge 10$) and difficulty-decile coverage reported alongside | Wave 1 (AIES) & Wave 2 (GMD) |
| **H3** | **Non-Vacuous Conformal Risk Control** | Conformal Risk Control (Angelopoulos et al. 2024) over **domain-scaled tolerance grids** anchored to achievable validation error scales + conservation, bound, class-drift, and wind tolerances | Joint execute-and-violate risk `< 15%` (target `10%`) **and** non-vacuous execution share (`>= 5%` floor) on *every* estate including Tier A | Wave 1 (AIES) & Wave 2 (GMD) |
| **H4** | **Operational Applicability Envelope & Covariate-Shift Selectivity** *(NEW)* | Two-stage pre-execution gate fitted strictly on train/validation: (a) feature-space OOD boundary (Mahalanobis / k-NN over source, grid & viewing features) + (b) physics-based extrapolated-variance dominance + deterministic CRS/datum/topology vetoes | (i) In-envelope 90% coverage remains `> 85%` even under out-of-range covariate shifts (remediating Tier A designs 4–5); (ii) flagged OOD inputs exhibit strictly higher coverage shortfall or error without collapsing in-distribution execution share | Wave 1 (AIES primary) & Wave 2 (GMD) |
| **H5** | **Six-Class Spatial-Support Gating & Physical Refusal Integrity** *(NEW)* | Support-gated routing and operator-specific scoring across `smooth_intensive`, `flux_extensive`, `cell_total`, `bounded_fraction`, `categorical`, and `vector` (`uvRelativeToGrid = 1`) | 100% deterministic refusal of physically invalid pairs (averaging categoricals, unrotated `grid_relative` vectors, unweighted `cell_total` averaging, uncompensated datum mismatch) **and** `< 15%` multi-metric risk violation where valid trade-offs exist | Wave 1 (winds/fluxes) & Wave 2 (full 6-class GMD) |
| **H6** | **Omni Topology, Satellite Swath & Blind External Transfer** *(NEW)* | **H6a (Cross-Projection & Swath):** Metric-unit + viewing-geometry router choosing across `ewa`, `bucket_average`, `kdtree_nearest`, `kdtree_gauss`, `curvilinear_conservative`, `bilinear`, `conservative2`, `ud_grade`, and scattered methods vs. geometry-only static lookup tables.<br>**H6b (Blind External):** Zero-shot pre-hashed predictions on untouched **CERFACS** (`10.5281/zenodo.5343166`) & **MIRA** (`10.5281/zenodo.5518065`) ESMF `Mesh` suites + HEALPix/scattered estates. | **H6a:** Significant positive routing skill and calibrated `> 85%` coverage across held-out projections, GEO ABI/AHI/FCI, and LEO VIIRS swaths (including parallax-affected cases).<br>**H6b:** Pre-hashed predictions locked before opening external reference tables achieve positive routing skill and calibrated `> 85%` coverage. | Wave 1 (H6a scalar/wind/flux/swath in AIES) & Wave 2 (Full H6a+H6b in GMD) |

---

## 9. Expanded Multi-Domain Dataset, Projection & Satellite Matrix

Every dataset enters under strict `HoldoutGuard` spatial, temporal, and parameter isolation, preserving explicit `reference_provenance` separation (`analytic-cell-average` vs. `product-self-reference`).

| Source / Estate | Quantity Class | Native Topology & CRS | Regridding & Routing Challenges Covered | Required Handling & Metrics | Wave |
|---|---|---|---|---|---|
| **Tier A v2 (Spectral & Mesh Analytic)** | `flux_extensive`, `smooth_intensive`, `cell_total`, `bounded_fraction` | Spherical lat-lon, HEALPix, synthetic swath, cubed-sphere | $\beta > 5$, anisotropy, coarsening & refinement, non-nested/shifted pairs, parallax displacement fields | Closed-form cell means & exact totals; domain-scaled H3 tolerances | 1–2 |
| **NOAA MRMS v12** | `flux_extensive` (1-h QPE, mm) | Lat-lon `0.01 deg`, hourly | Unseen windows + post-Aug 2026 months, ASOS wet-hour discovery, coarsening | Linear conservation defect; wet-fraction shift, wet-day mean ratio, P95/P99 | 1 |
| **NCEP Stage IV** | `flux_extensive` (1-h / 6-h QPE) | Polar Stereographic HRAP (~4 km) | Cross-projection precip transfer vs. MRMS; datum/projection check | Polar Stereographic geometry; conservation + extreme quantile preservation | 1 |
| **NASA GPM IMERG V07B Final** | `flux_extensive` (mm/h, mm/day) | Lat-lon `0.1 deg` (Harmony subsets) | Non-nested and shifted complete-case H1 comparisons; seam/pole checks | Harmony spatial subsetting; strict seam/pole guard | 1 |
| **GOES-18 / GOES-19 ABI (L1b & L2 CTH)** | `smooth_intensive` ($T_b$, Rad) | Geostationary fixed grid (`+proj=geos`, ~2 km) | Fixed-grid scan-angle navigation, CF packing, off-disk edges, limb stretch, CTH parallax shifts | `+proj=geos` navigation, CTH parallax displacement & post-parallax hole/fold diagnostics (`ewa` vs. `kdtree_gauss` vs. `bilinear`) | 2 |
| **Himawari-9 AHI / Meteosat MTG FCI** | `smooth_intensive` ($T_b$, Rad) | Geostationary fixed grids (`+proj=geos`, `eumetsat_space_view`) | Cross-sensor satellite transfer testing (GOES-trained models evaluated unseen on Himawari/Meteosat sectors) | Limb viewing-zenith generalization across longitude sectors | 2 |
| **VIIRS L1B / L2P SST & Cloud** | `smooth_intensive`, `categorical` | LEO Curvilinear swath (`lat_2d`, `lon_2d`, ~750 m) | Bow-tie scan distortion, swath gaps, `ewa` vs. `bucket_average` vs. `kdtree` vs. `curvilinear_conservative` | Anisotropic swath footprint sizing, `bounds_provenance`, viewing azimuth (>52° POE geometry thresholds) | 2 |
| **MODIS `MOD021KM`/`MOD03` & `MOD09GA`** | `smooth_intensive`, `bounded_fraction` | LEO Swath (1 km) & Sinusoidal tiles (500 m) | Swath-to-projected transfer + severe Sinusoidal diagonal grid shear | Swath vs. projected Sinusoidal Jacobian distortion | 2 |
| **MUR SST v4.1** | `smooth_intensive` (SST, K) | Lat-lon `0.01 deg`, daily | Smooth geophysical spectrum ($k^{-4}$–$k^{-5}$), `4x`/`8x` coarsening & refinement, complex coastlines | `FRACAREA` vs. `DESTAREA` coastal masks, `bicubic`/`patch` vs. `bilinear` vs. `conservative` | 1–2 |
| **NOAA RTMA / URMA** | `smooth_intensive`, `vector`, `bounded_fraction` | Lambert Conformal Conic (2.5 km) | Multi-variable unified analysis (`2 m T`, `Td`, `10 m u/v`, cloud cover) + datum check | LCC `uvRelativeToGrid`, multi-variable risk comparison | 2 |
| **AMSR2 ASI / NSIDC Sea Ice CDR V6** | `bounded_fraction` (`0–100%`) | Polar Stereographic (`3.125 km` / `25 km`) | Bounds overshoot (`bicubic`/`conservative2` overshoot vs. `monotone_conservative`) + coast masks | Overshoot count, max exceedance, `FRACAREA`/`DESTAREA` coastal check | 2 |
| **SMAP L3 SPL3SMP V9** | `bounded_fraction` ($\text{m}^3/\text{m}^3$) | EASE-Grid 2.0 (`EPSG:6933`, 36 km) | Cylindrical equal-area bounds preservation across soil-moisture extremes | EASE-Grid 2.0 coordinates + bounded mass checks | 2 |
| **Annual NLCD & ESA WorldCover** | `categorical` (land cover classes) | Albers Equal-Area (`EPSG:5070`, 30 m) & `EPSG:4326` (10 m) | `nearest` vs. `mode`/`largest_area_fraction` upscaling; hard refusal of numeric averaging | Class-share drift, pixel accuracy, deterministic averaging refusal | 2 |
| **NASA CERES SYN1deg (Wave 2) & HRRR `DSWRF` (Wave 1)** | `flux_extensive` ($\text{W/m}^2$ radiative fluxes) | Lat-lon `1 deg` (`EPSG:4326`, Wave 2) & LCC (`3 km`, GRIB2 sphere datum, Wave 1) | Continuous cloud-modulated energy fluxes vs. intermittent zero-inflated precipitation under strict area-integral energy conservation | Linear energy-integral conservation defect, daytime/cloud-edge sharpness vs. smoothness, GRIB2 datum transform check | 1 (`HRRR`) / 2 (`CERES`) |
| **NOAA HRRR (Wave 1) & CCMP V3.1 (Wave 2)** | `vector` ($u, v$ m/s) & `flux_extensive` (`DSWRF`) | LCC (`3 km`, `uvRelativeToGrid = 1`, Wave 1) & `0.25 deg` lat-lon (Wave 2) | Grid-relative wind rotation prior to coarsening; vorticity/divergence & peak wind vs. calm eye; LCC radiative flux | Vector RMSE, peak speed ratio, masked circular angular error, `GridRelative` guard, surface energy conservation | 1 (`HRRR`) / 2 (`CCMP`) |
| **CORDEX / LAEA / Equal-Earth** | `smooth_intensive`, `flux_extensive` | Rotated Pole (`EUR-11`), LAEA (`EPSG:3035`), Equal-Earth (`EPSG:8857`) | Cross-projection regional climate and European grid distortion tests | Projection Jacobian, datum-sphere vs. WGS-84 mismatch tests | 2 |
| **HEALPix Estates (`RING` / `NESTED`)** | `smooth_intensive`, `flux_extensive`, `cell_total` | HEALPix (`nside` 16–512) | `ud_grade` vs. `bilinear_healpix` vs. chordal & boundary-densified `healpix_conservative` | Chordal area defect ($\sim 10\%$ polar cap) vs. densified convergence | 2 |
| **Public-Domain Federal In-Situ Networks (`USDA ARS Micronets`, `NOAA USCRN`, `NOAA SURFRAD`)** | `smooth_intensive`, `flux_extensive`, `vector` | `PointList` (public-domain redistributable federal stations & dense sub-grid clusters) | Point-extraction sensitivity checks + `1 km MRMS -> 4 km Stage IV` cross-resolution coarsening | Dense ARS Micronets quantify intra-cell variance directly; strictly support-matched / upper-bound checks compatible with public Zenodo archiving (restricted state Mesonets deferred) | 1–2 |
| **Cell-Total Grids (EDGAR-style / Analytic)** | `cell_total` (mass/emissions per cell) | Multi-resolution rectilinear & projected | Verifies mass sum conservation $\sum X_i$ and deterministic refusal of unweighted density averaging | Global & local total-mass conservation error | 2 |
| **CERFACS & MIRA (External Blind)** | Scalar & Flux benchmarks | Spherical, FV3 cubed-sphere, MPAS/ICON icosahedral | Zero-shot blind external transfer across community ESMF/SCRIP/UGRID benchmarks | ESMF `Mesh` operators; predictions SHA-256-hashed **before** opening external tables | 2 |

---

## 10. Engine-Agnostic Advisor & Forecast-Ledger Contract (`terraroute.advisor.v1`)

TerraRoute separates risk estimation cleanly from execution licensing so downstream engines retain strict safety authority:

- **Architectural Invariant — Advisor Ranks, Host Engine Licenses:** Given an `AdvisoryRequest`, TerraRoute returns a ranked list of `AdvisoryProposal` records (or explicit `validate_first` abstention). The downstream host engine's own method registry remains the sole gate admitting or refusing execution operators; TerraRoute never forces an unlicensed method through a host engine.
- **`AdvisoryRequest` Inputs (Strictly Pre-Execution):**
  - Source and destination grid topology descriptors, CRS/datum metadata, vector frames, and `bounds_provenance`.
  - Source `QuantityClass` (`smooth_intensive`, `flux_extensive`, `cell_total`, `bounded_fraction`, `categorical`, `vector`) and valid domain bounds.
  - Complete **4-block pre-execution features** (Metric Geometry, Satellite/Viewing Geometry, Texture/Spectral/Support, Pre-Apply Weight Diagnostics) plus optional coarse-field array + valid mask for CNN inference.
  - Candidate methods and explicit user budgets/tolerances (RMSE/MAE, conservation defect, bound violation limit, class-share drift, vector speed/direction tolerances).
- **`AdvisoryProposal` & `AdvisorResponse` Outputs:**
  - Ranked candidates carrying `method`, structured `params` (e.g., `normalization`, `kdtree_roi_km`, `radius_of_influence`, `densify_n`), `predicted_error`, `upper_bound_90`, calibrated exceedance probability `predicted_risk in [0, 1]`, exact pre-computed weight diagnostics (consistency/conservation/negative-weight/chordal defects), and `extrapolated_variance_share`.
  - `applicability_status` (`in_envelope` vs. `out_of_envelope`) with structured `applicability_reasons` (including deterministic physical/CRS/datum refusals).
  - Top-level `decision`: lowest-risk/cheapest supported candidate method meeting all tolerances, or `"validate_first"` abstention.
- **Immutable Forecast-Before-Score Ledger:** Every `AdvisorResponse` emits a tamper-evident forecast entry (`job_id`, `field`, `advisor_id`, `advisor_version`, `method`, `predicted_risk in [0, 1]`, `model_sha256`, `calibration_record_sha256`, timestamp) designed to be persisted *before* execution or verification scoring, eliminating post-hoc threshold tuning in operations.
- **Shared Estimation-Variance Kernel:** TerraRoute's $W \Sigma W^{\mathsf{T}}$ single-field diagonal variance propagation matches the closed-form sparse operator algebra used in modern CF uncertainty propagation pipelines (`standard_error` ancillary outputs).
- **Portable Deployment:** Stabilized in Python with deterministic ONNX/JSON model-artifact exports for low-overhead integration inside compiled multi-language regridding servers.

---

## 11. Data Storage, Model Drift Monitoring & Continuous Retraining Lifecycle

To operate TerraRoute as a continually reliable preflight advisor across expanding projections, satellite fleets, and shifting seasons—without sacrificing the statistical integrity of held-out verification—TerraRoute pairs the frozen study pipeline with a modular MLOps lifecycle subsystem (`terraroute.lifecycle`):

1. **Versioned Append-Only Data Store (`terraroute.lifecycle.store`):**
   - Stores ingested benchmark estates and newly labeled runs as content-addressed **Parquet shards** paired with SHA-256 checksums and immutable **snapshot manifests** (`parent_snapshot_id`, `snapshot_sha256`, deduplication keyed on `(config_id, method)` with `"skip"`, `"replace"`, or `"error"` policies, and deterministic family-grouped `train`/`validation`/`calibration` splitting via `assign_split`).
   - Enforces **fail-closed `HoldoutGuard` checks on every append**: confirmatory-stamped exports, `"test"` split rows, or held-out region/time overlaps are rejected unconditionally before any shard is written.
   - Supports pluggable local storage plus a cloud object-storage sync adapter (`gs://` via `gcloud storage rsync`), decoupling the reusable package from any retired project bucket.
2. **Multi-Signal Model Drift Monitor (`terraroute.lifecycle.drift`):**
   - **Pre-execution covariate & OOD drift:** Tracks per-feature Population Stability Index (PSI), two-sample Kolmogorov–Smirnov statistics, IQR-normalized Wasserstein-1 distance, rolling out-of-envelope (`validate_first`) rate, and unseen projection/topology/category rates against frozen `ReferenceStats`.
   - **Post-execution calibration & concept drift:** Tracks empirical 90% conformal coverage with an exact binomial lower-tail check against the `85%` floor, execute-and-violate risk against the `15%` ceiling, RMSE/residual ratio degradation, and `ForecastLedger` JSONL Brier/bias drift (enforcing `measured_at >= predicted_at` and `[0, 1]` bounds).
   - Emits deterministic action triage separating **conformal recalibration only** (`recalibrate_conformal_only` when coverage drifts while covariates and point RMSE remain nominal), **full retraining** (`full_retrain`), and emergency **`validate_first_fallback`** when risk surges (`>= 25%`) or coverage collapses (`< 75%`).
3. **Reproducible Training/Retraining Harness & Champion/Challenger Registry (`terraroute.lifecycle.harness`, `registry`):**
   - Provides a one-command `terraroute-lifecycle` harness supporting **live data updates during training** (ingesting new labeled exports/frames into a new store snapshot before fitting), `"full_retrain"` vs. `"recalibrate_conformal_only"` modes, domain-scaled validation tolerance anchoring, and SHA-256 verified immutable version bundles (`pins.json`, `lineage.json`, `calibration.json`, `reference_stats.json`).
   - Guards promotions via a fail-closed **Champion-vs-Challenger gate** (coverage `>= 85%`, risk `<= 15%`, non-vacuous execution `>= 5%`, and non-degrading RMSE vs. incumbent champion), supports **shadow challenger staging** without displacing production routing, and preserves instant atomic **rollback** after verifying target bundle checksums.

---

## 12. Sequenced Milestones (M0–M7) & Disjoint Agent-Fleet Architecture

> **Issue Authoring Status (Updated Dec 27, 2026):** Wave 1 (AMS *AIES*) is hardened around a **4-regime core across 10 active GitHub issues (`#8`–`#10`, `#12`–`#17`, `#19`)**, while satellite parallax (`#11`) and lifecycle MLOps (`#18`) are deferred to Wave 2 (*GMD*). `terraroute` stays off the unattended Cloud Run fleet; CI and heavy workloads run on isolated Cloud Build and Vertex AI Spot compute in `aetherisvision-terraroute`.

### Wave-1 AIES Methodological Safeguards (Hardened Dec 27, 2026)

1. **Public-Domain Federal Sensitivity Checks (`#14`):** Replaces restricted state Mesonets and MUR-assimilated buoys with redistributable `USDA ARS Micronets` (dense sub-grid gauge clusters measuring intra-cell variance directly), `NOAA USCRN`, `NOAA SURFRAD` (`DSWRF`), and cross-resolution coarsening (`1 km MRMS -> 4 km Stage IV`).
2. **Valid Split Conformal & Selective Risk (`#15`):** Replaces impossible Tier-A absolute tolerances and cross-fitted CRC with pre-execution `NRMSE` tolerances, strictly one-sided upper scores, split family-level CQR (`K_g >= 30` families/stratum), and LTT/RCPS Clopper-Pearson upper bounds (`lambda >= 0`).
3. **Two-Stage Anti-Leakage Freeze (`#8`):** Freezes E0 holdout blocks (`>= 400 km`, `>= 7-day` gap) prior to fetch; freezes E4b preregistration tolerances strictly after dev/validation tuning.
4. **Regularized H4 OOD Gating (`#17`):** Replaces undefined Energy OOD and singular raw covariance with deterministic CRS/datum/vector vetoes, Ledoit-Wolf shrinkage Mahalanobis distance on transformed non-constant physical features, and epistemic ensemble-spread gating.
5. **Coarsening + `bicubic`/`patch` + Constraint-Aware H1 (`#9`, `#10`, `#16`):** Lifts the coarsening ban (`2x, 4x, 8x`), unifies Schema `0.8` quantity classes (`smooth_intensive`, `flux_extensive`, `cell_total`, `bounded_fraction`, `categorical`, `vector`), and uses budget-feasible H1 regret.
6. **Datum, Compute & Sharded Storage Discipline (`#9`, `#10`, `#12`, `#13`):** Enforces `+nadgrids=@null` (`< 1 m` on NCEP spherical grids), records `wall_time_ms` and `peak_rss_mb`, and writes sharded Zarr/Parquet estates (<500 GCS objects).
7. **Head-to-Head Ablation Benchmarks (`#17`):** Compares Fixed vs. Physics Rule vs. Geostatistical vs. Uncalibrated ML vs. Calibrated TerraRoute under paired family-cluster bootstrap + Holm-Bonferroni tests.

| Milestone | Scope & Exit Gate | Primary Workstream Families |
|---|---|---|
| **M0 — Fresh Holdout Freeze, Schema `0.8/1.0` & ATBD v2.0** | Freeze fresh append-only held-out manifest (post-Aug 2026 dates, unseen domains, projection/satellite holds, CERFACS/MIRA DOIs); upgrade data contract to six quantity classes and CRS/datum metadata; synchronize `docs/ATBD.md` | `holdout-prereg`, `features-contract`, `docs-manuscript` |
| **M1 — Projected, Higher-Order, Monotone, Categorical & Vector Operators** | Add `GeoGrid` → polymorphic `GridSpec`, projected transforms (`pyproj`), `FRACAREA`/`DESTAREA`, `src_mask`/`dst_mask`, `bicubic`/`patch`, `conservative2`, `mode`, `monotone_conservative`, earth-relative vector rotation (`uvRelativeToGrid = 1`), and Ullrich & Taylor weight diagnostics | `operators-projected`, `features-contract` |
| **M2 — Satellite Swath, GEOS Fixed-Grid & CTH Parallax Subsystem** | Implement `+proj=geos` navigation w/ CF unpacking, `pyresample` `ewa`/`bucket_average`/`kdtree_nearest`/`kdtree_gauss`, curvilinear corners (`file_supplied` vs. `reconstructed`), viewing-zenith diagnostics, and CTH parallax displacement + post-parallax irregularity features | `operators-satellite`, `features-contract` |
| **M3 — HEALPix, Unstructured ESMF `Mesh`, Spectral & Scattered `PointList`** | Implement `ud_grade`, `bilinear_healpix`, chordal vs. densified `healpix_conservative`, `esmpy.Mesh` operators, spherical harmonics, and `Grid <-> PointList` (`idw`, `cressman`, `barnes`, `ordinary_kriging`, `rbf`) | `operators-spherical-scattered` |
| **M4 — Six-Class + Satellite + Multi-Projection Dataset Estates** | Build & SHA-256-hash Stage IV, GOES-18/19 ABI, Himawari/MTG cross-sensor, VIIRS, MODIS, MUR SST, RTMA/URMA, AMSR2/NSIDC sea ice, SMAP, NLCD/WorldCover, HRRR, CCMP, CORDEX, HEALPix, Mesonet, and `cell_total` estates under `HoldoutGuard` | `estates-ingest`, `features-contract` |
| **M5 — Extended Model Ladder, Spectral Comparator & H4 Envelope** | Train `>60`-epoch multi-seed CNNs & GBDT on 4-block metric features, add spectral-extrapolation comparator, fit two-stage H4 applicability envelope & domain-scaled validation H3 tolerances | `models-calibration`, `envelope-benchmarks` |
| **M6 — Preregistration v2, Blind Hashing, Single Confirmatory Run (H1–H6) & Profiling** | Freeze Preregistration v2 (`H1–H6`), pre-hash blind CERFACS & MIRA forecasts before opening target metrics, execute single confirmatory run on fresh holdout + standalone p50/p95/p99 latency/RAM benchmark | `holdout-prereg`, `models-calibration`, `envelope-benchmarks` |
| **M7 — Paper 1 (AIES), Paper 2 (GMD + Zenodo DOI), `terraroute.advisor.v1` & v2.0 4D Seams** | Export pinned `terraroute v1.0` + `terraroute.advisor.v1` ONNX/JSON bundle with immutable forecast-ledger schema, mint Zenodo DOIs, submit Paper 1 (AIES) & Paper 2 (GMD), and define Wave 3 v2.0 4D seams | `advisor-seam`, `docs-manuscript` |

### Planned Disjoint Agent-Fleet Path Families (11 Non-Overlapping Lanes)

| Family Name | Owned Source & Data Paths | Companion Test Paths |
|---|---|---|
| `holdout-prereg` | `data/holdout/**`, `data/preregistration/**`, `src/terraroute/study/holdout.py`, `src/terraroute/study/preregistration.py` | `tests/test_study_holdout*.py`, `tests/test_study_preregistration*.py` |
| `operators-projected` | `src/terraroute/study/operators/geographic.py`, `src/terraroute/study/operators/projected.py`, `src/terraroute/study/operators/vector.py`, `src/terraroute/study/operators/diagnostics.py`, `src/terraroute/study/operators/__init__.py` | `tests/test_study_operators.py`, `tests/test_operators_projected*.py`, `tests/test_operators_vector*.py` |
| `operators-satellite` | `src/terraroute/study/operators/satellite.py`, `src/terraroute/study/operators/geos.py`, `src/terraroute/study/operators/parallax.py`, `src/terraroute/study/operators/swath.py` | `tests/test_operators_satellite*.py`, `tests/test_operators_parallax*.py` |
| `operators-spherical-scattered` | `src/terraroute/study/operators/healpix.py`, `src/terraroute/study/operators/mesh.py`, `src/terraroute/study/operators/spectral.py`, `src/terraroute/study/operators/scattered.py` | `tests/test_operators_healpix*.py`, `tests/test_operators_mesh*.py`, `tests/test_operators_scattered*.py` |
| `features-contract` | `src/terraroute/study/features/**`, `src/terraroute/eval/**`, `src/terraroute/data/contract.py`, `src/terraroute/data/grid_ops.py` | `tests/test_study_features*.py`, `tests/test_contract*.py`, `tests/test_metrics.py` |
| `estates-ingest` | `src/terraroute/study/estates/**`, `src/terraroute/data/products/**` | `tests/test_estates*.py`, `tests/test_*_product.py` |
| `models-calibration` | `src/terraroute/study/baselines/**`, `src/terraroute/study/calibration/**` | `tests/test_study_baselines*.py`, `tests/test_study_calibration*.py` |
| `envelope-benchmarks` | `src/terraroute/study/envelope/**`, `src/terraroute/study/benchmarks/**`, `src/terraroute/study/confirmatory*.py` | `tests/test_study_envelope*.py`, `tests/test_study_benchmarks*.py`, `tests/test_study_confirmatory*.py` |
| `lifecycle-mlops` | `src/terraroute/lifecycle/**` | `tests/test_lifecycle*.py` |
| `advisor-seam` | `src/terraroute/advisor/**` | `tests/test_advisor*.py` |
| `docs-manuscript` | `docs/**`, `README.md`, `AGENTS.md`, `notes/**` | — |
