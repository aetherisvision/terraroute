# Scattered PointList <-> Grid Operators (ATBD Chapter)

This chapter specifies TerraRoute's pure MIT/BSD NumPy/SciPy operators for
transforming between rectilinear geographic grids and irregular station, buoy,
or flight-track point lists (`src/terraroute/study/operators/scattered.py`).

## 1. Architecture & Data Flow

```mermaid
flowchart LR
    subgraph G2P["Grid -> PointList Extraction"]
        G["Rectilinear Grid<br/>(grid_values, lat, lon)"]
        E["extract_grid_to_pointlist<br/>(bilinear | nearest)"]
        P["PointList Samples<br/>(NaN & Out-of-Domain Masked)"]
        G --> E --> P
    end

    subgraph P2G["PointList -> Grid Objective Analysis"]
        O["Raw Observations<br/>(obs_values, obs_lat, obs_lon)"]
        F["Fail-Closed Validation &<br/>NaN Filtering"]
        H["Local Tangent Plane +<br/>Delaunay Convex-Hull Check"]
        S["Objective Analysis Solver<br/>idw | cressman | barnes |<br/>ordinary_kriging | rbf"]
        R["ScatteredRemapResult<br/>(values, kriging_variance,<br/>outside_hull_frac, nan_count,<br/>diagnostics + JSON Log)"]
        O --> F --> H --> S --> R
        F -- "Invalid / Empty" --> X["ScatteredOperatorError"]
    end
```

## 2. Coordinate & Distance Geometry

All inputs use WGS-84 geographic degrees (EPSG:4326) with mean spherical Earth
radius $R_E = 6371.0088\text{ km}$ (`src/terraroute/study/operators/geographic.py::EARTH_RADIUS_KM`):

1. **Spherical great-circle distance** (`idw`, `cressman`, `barnes`):
   $$d_{\mathrm{gc}}(\phi_1, \lambda_1; \phi_2, \lambda_2) = 2 R_E \arcsin\!\sqrt{\sin^2\!\left(\frac{\Delta\phi}{2}\right) + \cos\phi_1\cos\phi_2\sin^2\!\left(\frac{\Delta\lambda}{2}\right)}$$
   This formulation is antimeridian-safe across $\pm 180^\circ$.
2. **3-D chordal distance** (`ordinary_kriging`):
   $$d_{\mathrm{ch}}(\mathbf{u}_1, \mathbf{u}_2) = R_E \|\mathbf{u}_1 - \mathbf{u}_2\|_2, \qquad \mathbf{u}(\phi,\lambda) = (\cos\phi\cos\lambda,\; \cos\phi\sin\lambda,\; \sin\phi)$$
   Because $d_{\mathrm{ch}}$ embeds strictly in $\mathbb{R}^3$, spherical and
   exponential covariance matrices remain strictly positive definite globally
   while avoiding antimeridian and polar discontinuities.
3. **Local tangent plane** (`rbf` and convex-hull membership):
   Coordinates are projected into local $(x, y)$ kilometres about the circular
   mean observation longitude and mean latitude, and convex-hull membership is
   tested via `scipy.spatial.Delaunay` to report `outside_hull_frac`.

## 3. `Grid -> PointList` Extraction

`src/terraroute/study/operators/scattered.py::extract_grid_to_pointlist` extracts
values at arbitrary `(point_lats_deg, point_lons_deg)` locations from a 2-D
rectilinear grid with strictly monotonic (ascending or descending) axes:

- **Out-of-domain masking:** Any point outside $[\min(\phi_g), \max(\phi_g)] \times [\min(\lambda_g), \max(\lambda_g)]$ or with non-finite coordinates returns `NaN`.
- **`nearest`:** Selects the nearest latitude and longitude grid indices independently via binary search.
- **`bilinear`:** Evaluates the four enclosing cell corners with normalized fractional offsets $w_y, w_x \in [0, 1]$:
  $$\hat{z} = (1-w_y)(1-w_x)z_{00} + (1-w_y)w_x z_{01} + w_y(1-w_x)z_{10} + w_y w_x z_{11}$$
  Any corner carrying positive weight ($w_{ab} > 0$) that is non-finite forces $\hat{z} = \text{NaN}$; zero-weight corners on exact grid lines or nodes do not propagate spurious `NaN` values.

## 4. `PointList -> Grid` Objective Analysis Estimators

`src/terraroute/study/operators/scattered.py::pointlist_to_grid` validates
observation arrays, drops non-finite entries, and dispatches to one of five
closed-enum estimators in `src/terraroute/study/operators/scattered.py::OBJECTIVE_ANALYSIS_METHODS`:

### 4.1 Inverse-Distance Weighting (`idw`)

For power $p > 0$, optional search radius $R_{\max}$ (`radius_km`), and optional
neighbor cap $k$ (`k_neighbors`):

$$w_i(x_0) = d_i(x_0)^{-p}, \qquad \hat{z}(x_0) = \frac{\sum_{i \in \mathcal{N}(x_0)} w_i(x_0) z_i}{\sum_{i \in \mathcal{N}(x_0)} w_i(x_0)}$$

Exact observation hits ($d_i \le 10^{-9}\text{ km}$) return the arithmetic mean
of co-located observations without division by zero. Cells with no observations
inside `radius_km` return `NaN`. The bullseye diagnostic (`bullseye_ratio`)
records the fraction of valid target cells whose maximum normalized weight
exceeds $0.75$.

### 4.2 Multi-Pass Cressman Analysis (`cressman`)

Initialized from a uniform background $g^{(0)} = b^{(0)}$ (defaulting to the
mean of valid observations), each pass $k = 1, \dots, K$ with shrinking
influence radius $R_k$ (`radii_km`) applies the Cressman (1959) weight:

$$W(d, R_k) = \max\!\left(0,\; \frac{R_k^2 - d^2}{R_k^2 + d^2}\right)$$

$$g^{(k)}(x_0) = g^{(k-1)}(x_0) + \frac{\sum_i W(d_{0i}, R_k)\,\bigl(z_i - b_i^{(k-1)}\bigr)}{\sum_i W(d_{0i}, R_k)}$$

Station estimates $b_j^{(k)}$ are updated identically on each pass so successive
passes reduce residual innovation at observation locations.

### 4.3 Multi-Pass Barnes Gaussian Analysis (`barnes`)

Pass 1 forms a Gaussian-weighted initial field with scale parameter
$\kappa > 0$ (`kappa_km2`), and passes $k = 2, \dots, n_{\text{passes}}$ refine
innovations with shrunken scale $\kappa_k = \gamma^{k-1}\kappa$ ($0 < \gamma \le 1$):

$$w_{0i}^{(k)} = \frac{\exp\!\bigl(-d_{0i}^2 / \kappa_k\bigr)}{\sum_j \exp\!\bigl(-d_{0j}^2 / \kappa_k\bigr)}, \qquad g^{(k)} = g^{(k-1)} + \sum_i w_{0i}^{(k)}\bigl(z_i - b_i^{(k-1)}\bigr)$$

Row-wise log-sum-exp shifting prevents floating-point underflow at large
separations.

### 4.4 Ordinary Kriging (`ordinary_kriging`)

Ordinary Kriging solves the augmented Best Linear Unbiased Estimator (BLUE)
system using either a `spherical` or `exponential` isotropic variogram with
nugget $c_0 \ge 0$, partial sill $c_1 > 0$, and range $a > 0$:

$$\gamma_{\mathrm{sph}}(h) = c_0 + c_1\!\left(\frac{3h}{2a} - \frac{h^3}{2a^3}\right)\mathbf{1}_{h < a} + c_1\mathbf{1}_{h \ge a}, \qquad \gamma_{\mathrm{exp}}(h) = c_0 + c_1\!\left(1 - e^{-3h/a}\right)$$

With covariance $C(h) = (c_0 + c_1) - \gamma(h)$ and $C(0) = c_0 + c_1$:

$$\begin{bmatrix} \mathbf{C} & \mathbf{1} \\ \mathbf{1}^T & 0 \end{bmatrix} \begin{bmatrix} \mathbf{w}(x_0) \\ \mu(x_0) \end{bmatrix} = \begin{bmatrix} \mathbf{c}(x_0) \\ 1 \end{bmatrix}$$

$$\hat{z}(x_0) = \mathbf{w}(x_0)^T \mathbf{z}, \qquad \sigma_k^2(x_0) = \max\!\Bigl(0,\; C(0) - \mathbf{w}(x_0)^T\mathbf{c}(x_0) - \mu(x_0)\Bigr)$$

When $c_0 = 0$, $\hat{z}(x_i) = z_i$ and $\sigma_k^2(x_i) = 0$ at exact
observation sites, and $\sigma_k^2(x_0)$ grows monotonically away from stations.
If co-located stations produce a singular matrix, the solver falls back to
minimum-norm least squares (`numpy.linalg.lstsq`).

### 4.5 Radial Basis Function Interpolation (`rbf`)

Uses `scipy.interpolate.RBFInterpolator` on local tangent-plane coordinates with
`kernel` in `{"thin_plate_spline", "multiquadric", "gaussian"}` and optional
`smoothing` nugget $\lambda \ge 0$. For `multiquadric` and `gaussian` kernels,
if `epsilon` is omitted it defaults to $1 / \mathrm{median}(d_{ij})$. Setting
`mask_outside_hull=True` masks cells outside the station convex hull to `NaN`
and records `extrapolated_count` in `diagnostics`.

## 5. Failure Modes & Structured Logging

- Invalid method names, empty or all-NaN observations, non-monotonic grid axes,
  out-of-range latitudes, or invalid hyperparameters fail closed with
  `src/terraroute/study/operators/scattered.py::ScatteredOperatorError`.
- Each call emits a structured JSON log event (`scattered.extract_grid_to_pointlist`
  or `scattered.pointlist_to_grid`) carrying scalar telemetry only (method,
  counts, `outside_hull_frac`, `nan_count`, `elapsed_ms`) compatible with
  `src/terraroute/logging_utils.py::configure_structured_logging`.

## 6. Symbol & Test Traceability

- `src/terraroute/study/operators/scattered.py::EXTRACT_METHODS`
- `src/terraroute/study/operators/scattered.py::OBJECTIVE_ANALYSIS_METHODS`
- `src/terraroute/study/operators/scattered.py::VARIOGRAM_MODELS`
- `src/terraroute/study/operators/scattered.py::RBF_KERNELS`
- `src/terraroute/study/operators/scattered.py::ScatteredOperatorError`
- `src/terraroute/study/operators/scattered.py::ScatteredRemapResult`
- `src/terraroute/study/operators/scattered.py::extract_grid_to_pointlist`
- `src/terraroute/study/operators/scattered.py::pointlist_to_grid`
- `tests/test_operators_scattered.py`
