# ATBD Supplement: Geostationary Satellite (GOES-18/19 ABI), Cloud-Top Parallax, and Polar Swath (VIIRS) Operators

## 1. Scope & Architecture

This Algorithm Theoretical Basis Document (ATBD) supplement specifies the satellite regridding operators and pre-execution geometric distortion diagnostics implemented under `src/terraroute/study/operators/`:

- **Geostationary fixed-grid ABI operators** (`src/terraroute/study/operators/geos.py`): GOES-18/19 ABI fixed-grid scan-angle transforms on the GRS80 ellipsoid, off-disk space-pixel masking, viewing zenith angle (VZA) limb stretching, and footprint elongation covariates.
- **Cloud-top parallax displacement helper** (`src/terraroute/study/operators/parallax.py`): exact 3-D ellipsoidal ray-to-expanded-ellipsoid intersection quantifying horizontal geolocation shift and occlusion-fold risk under configurable cloud-top height assumptions.
- **Polar-orbiting VIIRS swath operators** (`src/terraroute/study/operators/swath.py`): irregular curvilinear 2-D `(along_track, across_track)` swath geometry diagnostics (antimeridian-safe geodesic pixel spacing, off-nadir widening, and bowtie overlap/deletion) and `pyresample` KD-tree resampling.
- **Unified satellite facade** (`src/terraroute/study/operators/satellite.py`): single typed entrypoint (`regrid_satellite`) and pre-execution covariate extractor (`satellite_distortion_covariates`) tying GOES, parallax, and VIIRS together without duplicating coordinate or resampling logic.

```mermaid
flowchart LR
    subgraph Sources["Satellite Source Geometries"]
        GEOS["GeosGrid<br/>(GOES-18/19 ABI fixed grid)"]
        SWATH["SwathGrid<br/>(VIIRS curvilinear 2-D swath)"]
    end

    subgraph Geometry["Exact Geometry & Pre-Execution Covariates"]
        VG["compute_geos_viewing_geometry<br/>(on_disk, VZA, VAA, elongation, limb stretch)"]
        PLX["compute_geos_parallax<br/>(3-D GRS80 ray intersection,<br/>shift_m, occlusion_fold_risk)"]
        SGD["analyze_swath_geometry<br/>(geodesic dx/dy, widening,<br/>bowtie_overlap_mask)"]
    end

    subgraph Resample["Curvilinear Resampling"]
        PR["_resample_curvilinear_pyresample<br/>(pyresample KD-tree: nearest / gaussian / idw)"]
    end

    subgraph Facade["Unified Entrypoint"]
        SAT["regrid_satellite /<br/>satellite_distortion_covariates"]
        OUT["SatelliteOperatorReport<br/>(RegridResult + distortion telemetry)"]
    end

    GEOS --> VG
    GEOS --> PLX
    SWATH --> SGD
    VG --> PR
    PLX --> PR
    SGD --> PR
    GEOS --> SAT
    SWATH --> SAT
    PR --> SAT
    SAT --> OUT
```

Note on publication scope: TerraRoute's primary publication venue is AMS *AIES*, where the focused Wave-1 confirmatory study evaluates rectilinear and projected regimes. Because oblique cloud-top parallax introduces non-invertible occlusion folds where no exact gridded self-reference truth exists, the geostationary and polar-swath operators documented here provide deterministic, offline-testable operator foundations and pre-execution distortion covariates for extended satellite workflows.

---

## 2. GOES-18/19 ABI Fixed-Grid Projection & Limb Covariates

`src/terraroute/study/operators/geos.py::geos_rad_to_lonlat` and `src/terraroute/study/operators/geos.py::lonlat_to_geos_rad` implement the GOES-R Series Product Definition and Users' Guide (PUG) Volume 3, Section 5.1.2.8 equations on the GRS80 ellipsoid (`GRS80_SEMI_MAJOR_M = 6,378,137.0 m`, `GRS80_SEMI_MINOR_M = 6,356,752.31414 m`, `GOES_PERSPECTIVE_HEIGHT_M = 35,786,023.0 m`, orbital radius $H = r_{\mathrm{eq}} + h = 42,164,160.0\ \mathrm{m}$):

- **GOES-19 East** (`GOES_19_EAST_LON_DEG = -75.0 deg`) and **GOES-18 West** (`GOES_18_WEST_LON_DEG = -137.0 deg`) are constructed via `src/terraroute/study/operators/geos.py::GeosGrid.goes19_east`, `src/terraroute/study/operators/geos.py::GeosGrid.goes18_west`, and `src/terraroute/study/operators/geos.py::GeosGrid.abi_sector`.
- **Off-disk space masking:** Pixels whose ray discriminant $b^2 - 4ac < 0$ (or $r_s \le 0$) receive `on_disk = False` and `NaN` in `lon_deg`, `lat_deg`, and all viewing covariates. In the inverse transform, back-of-Earth points failing the exact ellipsoidal visibility criterion $H X' \ge r_{\mathrm{eq}}^2$ return `visible = False` and `NaN`.
- **Viewing zenith angle & limb stretching** (`src/terraroute/study/operators/geos.py::compute_geos_viewing_geometry`, returning `src/terraroute/study/operators/geos.py::GeosViewingGeometry`):
  - $\mathrm{VZA} = \arccos(\hat{n} \cdot \hat{v})$, where $\hat{n}$ is the outward GRS80 geodetic surface normal and $\hat{v}$ is the unit line-of-sight vector toward the satellite.
  - Radial footprint elongation $E = 1 / \cos(\mathrm{VZA})$ and areal limb stretching $S_A = (r_s / h)^2 / \cos(\mathrm{VZA})$, both equal to $1.0$ at nadir ($\mathrm{VZA} = 0^\circ$) and diverging smoothly as $\mathrm{VZA} \to 90^\circ$.
- **Regridding** (`src/terraroute/study/operators/geos.py::regrid_geos`): masks off-disk pixels and optional extreme-limb pixels (`vza_max_deg`) prior to KD-tree resampling onto `GeoGrid` or `ProjectedGrid`.

---

## 3. Cloud-Top Parallax Displacement & Occlusion-Fold Risk

`src/terraroute/study/operators/parallax.py::compute_parallax_displacement` (and `src/terraroute/study/operators/parallax.py::compute_geos_parallax`) quantifies horizontal geolocation displacement for an elevated cloud top at height $z_{\mathrm{ct}} \ge 0\ \mathrm{m}$ above the GRS80 ellipsoid:

1. From the apparent ellipsoid-navigated ground point $\vec{G}_{\mathrm{app}}$, trace backward along the unit line-of-sight vector $\hat{u} = (\vec{S} - \vec{G}_{\mathrm{app}}) / \|\vec{S} - \vec{G}_{\mathrm{app}}\|$ to intersect the expanded ellipsoid $(a + z_{\mathrm{ct}}, b + z_{\mathrm{ct}})$ at $\vec{C} = \vec{G}_{\mathrm{app}} + t \hat{u}$ ($t \ge 0$).
2. Project $\vec{C}$ orthogonally onto the reference ellipsoid via Bowring's formula to obtain the true sub-cloud location $(\lambda_{\mathrm{true}}, \phi_{\mathrm{true}})$.
3. Return `src/terraroute/study/operators/parallax.py::ParallaxDisplacement` containing local East/North correction components (pointing toward the sub-satellite point), geodesic `horizontal_shift_m` (matching $z_{\mathrm{ct}} \tan(\mathrm{VZA})$ to first order, and exact $0\ \mathrm{m}$ when $z_{\mathrm{ct}} = 0$ or at nadir $\mathrm{VZA} = 0^\circ$), and `occlusion_fold_risk` flagging adjacent pixels where parallax shift jumps exceed local ground pixel spacing or invert local quad orientation.
4. `src/terraroute/study/operators/parallax.py::apply_parallax_shift_to_grid` compares uncorrected and parallax-corrected regridded outputs on any target grid.

---

## 4. Polar-Orbiting VIIRS Swath Geometry & Resampling

`src/terraroute/study/operators/swath.py::SwathGrid` represents irregular curvilinear 2-D `(along_track, across_track)` polar-orbiting swaths (nominal VIIRS altitude `VIIRS_ORBITAL_ALTITUDE_M = 824,000.0 m`, 16 M-band detectors per scan, scan angle $\pm 56.28^\circ$), including an offline closed-form generator `src/terraroute/study/operators/swath.py::SwathGrid.synthetic_viirs_swath` with optional two-zone onboard bowtie deletion (`VIIRS_BOWTIE_ZONE1_SCAN_DEG = 31.72 deg`, `VIIRS_BOWTIE_ZONE2_SCAN_DEG = 44.86 deg`).

- `src/terraroute/study/operators/swath.py::analyze_swath_geometry` returns `src/terraroute/study/operators/swath.py::SwathGeometryDiagnostics` using local great-circle haversine distances (antimeridian-safe across $\pm 180^\circ$): across-track and along-track spacing (km), local footprint area ($\mathrm{km}^2$), off-nadir widening ratio, spacing coefficient of variation, and `bowtie_overlap_mask` without ever assuming uniform rectangular spacing.
- `src/terraroute/study/operators/swath.py::regrid_swath` and `src/terraroute/study/operators/swath.py::regrid_swath_timed` filter `NaN` / bowtie-deleted pixels prior to `pyresample` KD-tree resampling (`nearest`, `gaussian`, `idw`) onto any `GeoGrid` or `ProjectedGrid`.
- `src/terraroute/study/operators/satellite.py::regrid_satellite`, `src/terraroute/study/operators/satellite.py::satellite_distortion_covariates`, and `src/terraroute/study/operators/satellite.py::satellite_engine_versions` expose the unified satellite API and `src/terraroute/study/operators/satellite.py::SatelliteOperatorReport`.

---

## 5. Real NOAA GOES-16/18 ABI & NOAA-20 VIIRS Satellite-Swath Estate (`satellite-swath`)

`src/terraroute/study/estates/satellite_swath.py::ingest_satellite_swath_cases` and `src/terraroute/study/estates/satellite_swath.py::write_satellite_swath_estate` ingest real public-domain NOAA satellite observations directly from NOAA Open Data Dissemination (NODD) HTTPS S3 buckets (zero synthetic harmonic fields, zero credentials required) into a sharded Schema `0.8` estate (`< 500` GCS objects):

- **GOES-16 / GOES-18 ABI (`ABI-L2-CMIPC`, Band 13 Clean IR 10.3 µm `M6C13`, 2 km CONUS):** `https://noaa-goes16.s3.amazonaws.com` (2020–early 2025) and `https://noaa-goes18.s3.amazonaws.com` (2023–2025), decoded via `src/terraroute/study/estates/satellite_swath.py::decode_goes_abi_cmi` (`CMI`, `x`, `y`, `goes_imager_projection`, CF `scale_factor`/`add_offset`/`_FillValue`/`valid_range`) and built into `64x64`–`128x128` coastal/CONUS cases via `src/terraroute/study/estates/satellite_swath.py::build_goes_abi_cases`.
- **NOAA-20 VIIRS (`VIIRS-I5-SDR` + `VIIRS-IMG-GEO-TC`, 375 m 11.45 µm IR):** `https://noaa-nesdis-n20-pds.s3.amazonaws.com` (2021–2025), paired by orbital granule stem via `src/terraroute/study/estates/satellite_swath.py::discover_viirs_pairs_for_day`, decoded via `src/terraroute/study/estates/satellite_swath.py::decode_viirs_i5_pair` (`BrightnessTemperature`, `BrightnessTemperatureFactors`, `Latitude`, `Longitude`, `SatelliteZenithAngle`, filtering fill values `< -900` and `>= 65528`), and built into `64x64`–`128x128` coastal cases via `src/terraroute/study/estates/satellite_swath.py::build_viirs_swath_cases`.
- **Holdout Guard & Monthly Family Splits:** Every `(window, timestamp)` is verified fail-closed through `src/terraroute/study/estates/satellite_swath.py::check_satellite_holdout_guard` (enforcing `Wave1HoldoutGuard` `>= 400 km` spatial block separation and the 2026 + 7-day temporal embargo without modifying `data/holdout/holdout-wave1.json`), scheduled by `src/terraroute/study/estates/satellite_swath.py::build_satellite_swath_schedule` across 2020–2025, and grouped via `src/terraroute/study/estates/mrms_scaleup.py::wave1_monthly_family` + `assign_split` (`train`/`validation`/`calibration` only, `>= 40` validation families, `>= 30` calibration families, zero held-out `test` rows in E1–E4a).

---

## 6. Verification Traceability

- `tests/test_operators_satellite.py` verifies GOES-18/19 ABI nadir identity, forward/inverse round-trip ($< 10^{-10}\ \mathrm{rad}$), off-disk space masking, back-of-Earth occlusion, limb VZA/elongation divergence, `vza_max_deg` filtering, VIIRS off-nadir widening and bowtie overlap, antimeridian spacing safety, constant/smooth swath resampling, and unified `regrid_satellite` workflows on `GeoGrid` and `ProjectedGrid`.
- `tests/test_operators_parallax.py` verifies zero-height identity, nadir zero-shift identity, southward/sub-satellite shift direction and $z_{\mathrm{ct}} \tan(\mathrm{VZA})$ magnitude scaling, occlusion-fold risk detection under steep cloud-top height gradients, off-disk `NaN` propagation, and GOES brightness-temperature centroid shift under `apply_parallax_shift_to_grid`.
- `tests/test_estates_satellite_swath.py` verifies offline GOES-16/18 ABI and NOAA-20 VIIRS NetCDF/HDF5 decoding, `64x64`–`128x128` grid construction, fail-closed `Wave1HoldoutGuard` enforcement, Schema `0.8` sharded round-trip (`< 500` objects), and `>= 40` validation / `>= 30` calibration family counts.
