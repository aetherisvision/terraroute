# HEALPix Spherical Indexing & Regridding Operators (Wave 2A ATBD Chapter)

This chapter documents TerraRoute's pure MIT/Apache vectorized spherical HEALPix
indexing, regridding, topology feature extraction, and `omni-gridder` Zarr v3
bridge implemented for Wave 2A (`#55`). No GPL code (`healpy`) is imported or
linked anywhere inside `src/terraroute/`.

## 1. Architecture & Operator Data Flow

```mermaid
flowchart LR
    A["HEALPix Input Field<br/>(nside = 2^k, RING or NESTED)"]
    B["Index & Geometry Core<br/>ring_to_nest / nest_to_ring<br/>pix2ang / ang2pix"]
    C["ud_grade<br/>Exact 4^k Coarsen / Refine"]
    D["bilinear_healpix<br/>Two-Ring 4-Pixel Iso-Latitude"]
    E["healpix_conservative<br/>Densified Spherical Polygon Overlap"]
    F["extract_healpix_topology_features<br/>Metric Area, Spacing, Polar Chordal Defect"]
    G["omni_gridder Joint Bridge<br/>src_grid_kind / dst_grid_kind = healpix<br/>OutputFormat::Zarr3"]

    A --> B
    B --> C
    B --> D
    B --> E
    B --> F
    F --> G
    C --> G
    D --> G
    E --> G
```

## 2. Exact HEALPix Geometry & `RING` <-> `NESTED` Bijection

Following Górski et al. (2005, *ApJ* 622, 759) and Calabretta & Roukema (2007,
*MNRAS* 381, 865), a HEALPix tessellation of resolution $N = \mathrm{nside} = 2^k$
($k \ge 0$) partitions the unit sphere $S^2$ into exactly

$$N_{\mathrm{pix}} = 12 N^2$$

equal-area quadrilateral cells with exact solid angle and spherical area

$$\Omega_{\mathrm{cell}} = \frac{4\pi}{N_{\mathrm{pix}}} = \frac{\pi}{3 N^2} \;\text{sr},
\qquad
A_{\mathrm{cell}} = \Omega_{\mathrm{cell}} R_{\oplus}^2 \;\text{km}^2,
\qquad
\Delta s_{\mathrm{nom}} = \sqrt{A_{\mathrm{cell}}} \;\text{km},$$

where $R_{\oplus} = 6371.0088\;\text{km}$ (`src/terraroute/study/operators/geographic.py::EARTH_RADIUS_KM`).
Non-power-of-two, non-positive, or non-integer `nside` values fail closed in
`src/terraroute/study/operators/healpix.py::validate_nside`.

### 2.1 Exact Index Bijection

Each base face $f \in \{0, \dots, 11\}$ carries local coordinates
$(i_x, i_y) \in \{0, \dots, N-1\}^2$.

- **`NESTED` ordering:** Morton (Z-order) bit interleaving maps $(f, i_x, i_y)$
  bijectively to $p_{\mathrm{nest}} = f N^2 + \mathrm{interleave}(i_x, i_y)$.
- **`RING` ordering:** Iso-latitude ring index
  $j_r = \mathrm{jrll}[f] N - i_x - i_y - 1 \in \{1, \dots, 4N-1\}$ and 1-based
  azimuthal index $j_p = \lfloor(\mathrm{jpll}[f] n_r + i_x - i_y + 1 + k_{\mathrm{shift}}) / 2\rfloor$
  define the forward map `src/terraroute/study/operators/healpix.py::nest_to_ring`.
  Its exact closed-form inverse across the north polar cap ($j_r < N$),
  equatorial belt ($N \le j_r \le 3N$), and south polar cap ($j_r > 3N$) is
  implemented in `src/terraroute/study/operators/healpix.py::ring_to_nest`.

### 2.2 Pixel Centers (`pix2ang` / `ang2pix`)

Pixel centers $(\lambda, \varphi)$ in degrees (`lon_deg` $\in [0, 360)$, `lat_deg` $\in [-90, 90]$)
are computed in `src/terraroute/study/operators/healpix.py::pix2ang` with
$z = \sin\varphi$:

- **North polar cap ($j_r < N$):** $z = 1 - j_r^2 / (3N^2)$, $\phi = \frac{\pi}{2 j_r}(i_\phi - \tfrac{1}{2})$.
- **Equatorial belt ($N \le j_r \le 3N$):** $z = \frac{4}{3} - \frac{2 j_r}{3N}$, $\phi = \frac{\pi}{2N}(i_\phi - \tfrac{1}{2}(1 + k_{\mathrm{shift}}))$.
- **South polar cap ($j_r > 3N$):** $n_r = 4N - j_r$, $z = -1 + n_r^2 / (3N^2)$, $\phi = \frac{\pi}{2 n_r}(i_\phi - \tfrac{1}{2})$.

The inverse `src/terraroute/study/operators/healpix.py::ang2pix` uses the
half-angle identity $1 - |\sin\varphi| = 2\sin^2((\pi/2 - |\varphi|)/2)$ on the
polar caps to prevent catastrophic cancellation near $\pm 90^\circ$.

## 3. Regridding Operators

### 3.1 Hierarchical `ud_grade` (`src/terraroute/study/operators/healpix.py::ud_grade`)

For power-of-two resolutions $N_{\mathrm{in}}, N_{\mathrm{out}}$ with child
multiplicity $r = (N_{\mathrm{in}} / N_{\mathrm{out}})^2 = 4^k$ (coarsening) or
$r = (N_{\mathrm{out}} / N_{\mathrm{in}})^2 = 4^k$ (refinement) in `NESTED`
ordering:

- **Intensive (`extensive=False`):**
  - Coarsening: parent value is the arithmetic mean of finite children (NaN if
    all children are NaN).
  - Refinement: each child replicates its parent value.
  - Conserves the global area-weighted integral $\sum_p v_p \Omega_{\mathrm{cell}}$
    to machine precision ($\le 10^{-12}$).
- **Extensive (`extensive=True`, cell totals):**
  - Coarsening: parent value is the sum of finite children (NaN if all children
    are NaN).
  - Refinement: each child receives $v_{\mathrm{parent}} / 4^k$.
  - Conserves the global sum $\sum_p v_p$ to machine precision ($\le 10^{-12}$).

### 3.2 Two-Ring Iso-Latitude Bilinear (`src/terraroute/study/operators/healpix.py::bilinear_healpix`)

For any target colatitude $\theta \in [\theta_1, \theta_{4N-1}]$ bracketed by
adjacent iso-latitude rings $r_1, r_2$, `bilinear_healpix` forms the 4-pixel
angular bilinear stencil with vertical weight
$w_\theta = (\theta - \theta_{r_1}) / (\theta_{r_2} - \theta_{r_1})$ and
periodic azimuthal linear weights on each ring. Above ring 1 ($\theta < \theta_1$)
or below ring $4N-1$ ($\theta > \theta_{4N-1}$), it blends linearly toward the
4-pixel polar-cap ring mean $\bar{v}_{\mathrm{pole}}$, eliminating polar
singularities and guaranteeing azimuth-invariant values at $\varphi = \pm 90^\circ$.
Finite stencil weights are renormalized when partial NaNs occur; fully masked
stencils return `NaN`.

### 3.3 Spherical Polygon Conservative Remap & Polar Chordal Defect (`src/terraroute/study/operators/healpix.py::healpix_conservative`)

Each HEALPix pixel boundary on base face $f$ is sampled with `densify_steps` $= S \ge 1$
segments per edge ($4S$ unit-sphere vertices $\mathbf{v}_0, \dots, \mathbf{v}_{4S-1}$).
Exact spherical polygon solid angle is computed via the van Oosterom & Strackee
(1983) triangle-fan formula from each pixel's unit center $\mathbf{c}$:

$$\Omega_{\mathrm{poly}}(p;\, S) = \left|\sum_{i=0}^{4S-1} 2 \arctan2\!\left(\mathbf{c}\cdot(\mathbf{v}_i \times \mathbf{v}_{i+1}),\; 1 + \mathbf{c}\cdot\mathbf{v}_i + \mathbf{c}\cdot\mathbf{v}_{i+1} + \mathbf{v}_i\cdot\mathbf{v}_{i+1}\right)\right|.$$

On the 4 polar-cap pixels touching each pole, true HEALPix boundaries curve
strongly in $(z, \phi)$. A 4-vertex chordal spherical quad ($S = 1$) incurs an
analytical area defect of

$$\delta_{\mathrm{chordal}} = 1 - \frac{2\sqrt{2}}{\pi} \approx 0.09968 \quad (\approx 10\%),$$

whereas boundary densification ($S = 8$) reduces `chordal_area_defect_frac` by
$> 40\times$ (to $< 0.0025$) and reduces `conservation_defect_rel` on polar-weighted
fields accordingly. Results are returned in
`src/terraroute/study/operators/healpix.py::HealpixConservativeResult`.

## 4. Metric Topology Features & `omni-gridder` Joint Contract

- `src/terraroute/study/operators/healpix.py::extract_healpix_topology_features`
  emits pre-execution metric features (`nside`, `npix`, `ordering`,
  `cell_area_km2`, `nominal_spacing_km`, `polar_chordal_defect_frac`).
- `src/terraroute/integrations/omni_gridder.py::JointExecutionRequest` and
  `src/terraroute/integrations/omni_gridder.py::translate_advisor_decision_to_omni_gridder`
  (alias of `src/terraroute/integrations/omni_gridder.py::translate_advisor_decision_to_og_request`)
  explicitly validate `src_grid_kind="healpix"` / `dst_grid_kind="healpix"`,
  power-of-two `healpix_nside`, `healpix_ordering`, and Zarr v3 output
  (`output_format="zarr3"`, matching `OutputFormat::Zarr3`), while failing
  closed on non-power-of-two `healpix_nside` or incompatible rectangular
  `RectShardingSpec` requests.

## 5. Symbol & Test Traceability

- `src/terraroute/study/operators/healpix.py::HealpixConservativeResult`
- `src/terraroute/study/operators/healpix.py::validate_nside`
- `src/terraroute/study/operators/healpix.py::normalize_ordering`
- `src/terraroute/study/operators/healpix.py::nside2npix`
- `src/terraroute/study/operators/healpix.py::cell_area_sr`
- `src/terraroute/study/operators/healpix.py::cell_area_km2`
- `src/terraroute/study/operators/healpix.py::ring_to_nest`
- `src/terraroute/study/operators/healpix.py::nest_to_ring`
- `src/terraroute/study/operators/healpix.py::pix2ang`
- `src/terraroute/study/operators/healpix.py::ang2pix`
- `src/terraroute/study/operators/healpix.py::pixel_polygon_areas_sr`
- `src/terraroute/study/operators/healpix.py::ud_grade`
- `src/terraroute/study/operators/healpix.py::bilinear_healpix`
- `src/terraroute/study/operators/healpix.py::healpix_conservative`
- `src/terraroute/study/operators/healpix.py::extract_healpix_topology_features`
- `src/terraroute/integrations/omni_gridder.py::JointExecutionRequest`
- `src/terraroute/integrations/omni_gridder.py::translate_advisor_decision_to_omni_gridder`
- `src/terraroute/integrations/omni_gridder.py::translate_advisor_decision_to_og_request`
- `tests/test_operators_healpix.py`
- `tests/test_joint_omni_gridder_integration.py`
- `tests/test_wave2_healpix_experiment.py`
- `scripts/run_wave2_healpix_experiment.py`
- `data/confirmatory/wave2_healpix_record.json`
- `docs/audit/figures/eda_map_healpix.png`

## 6. Wave 2A HEALPix Confirmatory Addendum

The Wave 2A HEALPix confirmatory study (`scripts/run_wave2_healpix_experiment.py`)
evaluates a 300-family pure-MIT/Apache spherical HEALPix estate across strictly
disjoint family splits (`150` train, `50` validation, `40` calibration, `60`
held-out confirmatory), spanning `nside_in in (8, 16, 32)` to
`nside_out in (4, 8, 16)` (both coarsening and refinement, `NESTED` and `RING`),
three physical classes (`smooth_intensive`, `flux_extensive`, `sharp_front`),
and all four operator policies (`ud_grade`, `bilinear_healpix`,
`healpix_conservative` with `densify_steps=1`, and `healpix_conservative` with
`densify_steps=8`).

A 3-seed scikit-learn `GradientBoostingRegressor` quantile ensemble
(`q10, q50, q90`) is fit strictly on `train`, calibrated with one-sided Split
CQR (`alpha = 0.10`, `0.85` floor) strictly on `calibration`, and exported as a
zero-pickle SHA-256-verified `terraroute.advisor.v1` bundle
(`src/terraroute/advisor_bundle.py::export_advisor_v1_bundle`,
`src/terraroute/advisor_bundle.py::load_and_verify_advisor_v1_bundle`) with
pure-NumPy reload parity `2.78e-17`.

### Locked Confirmatory Results (`data/confirmatory/wave2_healpix_record.json`)

- **Record SHA-256:** `cede0063f52afc25894b414e8ade565f0a3d599a478e00c236feb6052273cb9e`
- **H1 Routing Gain (60 held-out families, 2,000-resample family-clustered block bootstrap):**
  - Advisor mean NRMSE: `0.02503` (selecting `healpix_conservative_densified` on 45, `bilinear_healpix` on 14, and `ud_grade` on 1 family).
  - vs. fixed `ud_grade` (`0.04256`): gain `+0.01753` (`+41.19%`, 95% CI `[0.00957, 0.02614]`, one-sided `p = 0.00050`).
  - vs. fixed `bilinear_healpix` (`0.04065`): gain `+0.01562` (`+38.42%`, 95% CI `[0.00486, 0.02624]`, one-sided `p = 0.00300`).
- **H2 Split CQR Empirical Coverage (`alpha = 0.10`, `0.85` floor):**
  - Overall held-out empirical coverage: `0.9458` (95% CI `[0.8875, 0.9917]`, passes `0.85` floor; `flux_extensive = 0.8875`, `smooth_intensive = 0.9500`, `sharp_front = 1.0000`; verified bundle coverage `0.9458`).
- **Polar-Cap Chordal vs. Boundary-Densified Area Defect:**
  - `densify_steps=1` max area defect: `0.09952` (~`9.95%`, analytic `9.97%`).
  - `densify_steps=8` max area defect: `0.00186` (`53.42x` reduction).
- **Publication Figure:** `docs/audit/figures/eda_map_healpix.png`
- **Locked GCS URIs:**
  - Estate & verified advisor bundle: `gs://av-terraroute-wave1-data/estates/wave2-healpix/`
  - Confirmatory record & checksum: `gs://av-terraroute-wave1-confirmatory/wave2-healpix/`
