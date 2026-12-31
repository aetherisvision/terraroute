# Unstructured UGRID Mesh and Spherical Harmonic Spectral Operators (ATBD Chapter)

This chapter specifies the mathematical formulation, fail-closed validation
invariants, and diagnostic contracts for TerraRoute's pure MIT/BSD NumPy/SciPy
unstructured spherical mesh operators (`src/terraroute/study/operators/mesh.py`)
and real spherical harmonic spectral truncation operators
(`src/terraroute/study/operators/spectral.py`).

## 1. Architecture and Data Flow

```mermaid
flowchart LR
    subgraph Mesh["Unstructured UGRID CSR Mesh Operators"]
        M1["UgridMeshSpec<br/>(node_lon_deg, node_lat_deg,<br/>CSR / padded connectivity, topology)"]
        M2["Unit-Sphere Geometry<br/>(CCW orientation, Van Oosterom-Strackee area,<br/>1-ring UGRID adjacency)"]
        M3["Remapping Operators<br/>mesh_nearest | mesh_bilinear | mesh_patch<br/>mesh_conservative | mesh_conservative2"]
        M4["MeshRemapResult<br/>(values, conservation_defect_rel,<br/>unmapped_frac, nan_count)"]
        M1 --> M2 --> M3 --> M4
    end

    subgraph Spectral["Spherical Harmonic Spectral Operators"]
        S1["Scalar Field + Grid<br/>(regular or reduced_gaussian,<br/>truncation t_max)"]
        S2["Real Y_l^m Analysis<br/>(separable Fourier-Legendre or<br/>area-weighted least squares)"]
        S3["Truncation & Synthesis<br/>(degree l <= t_max)"]
        S4["SpectralRemapResult<br/>(values, spectral_energy_retained_frac,<br/>gibbs_overshoot_abs, gibbs_ringing_detected)"]
        S1 --> S2 --> S3 --> S4
    end

    M1 -- "Malformed connectivity" --> ME["MeshOperatorError (Refuse)"]
    S1 -- "Invalid t_max / grid" --> SE["SpectralOperatorError (Refuse)"]
```

## 2. Unstructured UGRID CSR Mesh Operators

`src/terraroute/study/operators/mesh.py::UgridMeshSpec` represents unstructured
Earth-system finite-volume and finite-element meshes across four supported
topologies (`cubed_sphere`, `voronoi_mpas`, `triangular_icon`, `coastal_fem`).
Both 2-D padded connectivity arrays (default `fill_value=-1`) and 1-D CSR
`(face_node_offsets, face_node_connectivity)` arrays are normalized into a
canonical CSR representation.

### 2.1 Spherical Polygon Area and Great-Circle Clipping

Each node $(\lambda, \varphi)$ in geographic degrees (EPSG:4326) is mapped to
the unit sphere $\mathbb{S}^2$:

$$\mathbf{x} = (\cos\varphi\cos\lambda,\; \cos\varphi\sin\lambda,\; \sin\varphi)$$

Every face polygon is oriented counter-clockwise when viewed from outside
$\mathbb{S}^2$ and fan-triangulated using the Van Oosterom and Strackee (1983)
solid-angle formula to avoid catastrophic cancellation on small or sliver cells:

$$\Omega(\mathbf{a}, \mathbf{b}, \mathbf{c}) = 2 \arctan2\!\left(\mathbf{a} \cdot (\mathbf{b} \times \mathbf{c}),\; 1 + \mathbf{a}\cdot\mathbf{b} + \mathbf{b}\cdot\mathbf{c} + \mathbf{c}\cdot\mathbf{a}\right)$$

Exact spherical cell-overlap polygons $O_{j,i} = D_j \cap S_i$ are computed via
spherical Sutherland-Hodgman half-space clipping against each inward great-circle
edge normal $\mathbf{n}_k = (\mathbf{v}_k \times \mathbf{v}_{k+1}) / \|\mathbf{v}_k \times \mathbf{v}_{k+1}\|$.

### 2.2 Operator Formulations

1. **Nearest (`src/terraroute/study/operators/mesh.py::mesh_nearest`):**
   3-D unit-sphere `cKDTree` nearest face centroid lookup with optional
   great-circle cutoff `max_distance_rad`.
2. **Bilinear (`src/terraroute/study/operators/mesh.py::mesh_bilinear`):**
   Projects candidate source centroids onto the local tangent plane at each
   destination centroid, evaluates exact barycentric weights
   $\sum_{r=1}^3 \lambda_r f_r$ on an enclosing source-centroid triangle, and
   falls back to monotone spherical inverse-distance weighting ($p = 2$) on
   exterior boundaries.
3. **Patch Recovery (`src/terraroute/study/operators/mesh.py::mesh_patch`):**
   Collects the topological 1-ring UGRID face stencil (expanding to 2-ring when
   fewer than `min_stencil_size` finite faces exist) and fits a distance-weighted
   2-D quadratic polynomial $p(x, y) = c_0 + c_1 x + c_2 y + c_3 x^2 + c_4 xy + c_5 y^2$
   in the local tangent plane centered at the destination face centroid.
4. **1st-Order Conservative (`src/terraroute/study/operators/mesh.py::mesh_conservative`):**

   $$\hat{f}_j = \frac{\sum_i A_{j,i} f_i}{\sum_i A_{j,i}}$$

   where $A_{j,i} = \mathrm{Area}(D_j \cap S_i)$ in steradians. On watertight
   domains, global integral conservation holds to machine precision
   ($\le 10^{-12}$ relative defect).
5. **2nd-Order Conservative (`src/terraroute/study/operators/mesh.py::mesh_conservative2`):**
   Estimates a 1-ring tangent-plane gradient $\nabla_i f$ on each source face $i$
   and evaluates the overlap-centroid correction centered on the source cell's
   area-weighted mean overlap displacement $\bar{\mathbf{d}}_i$:

   $$\hat{f}_j = \frac{1}{\sum_i A_{j,i}} \sum_i A_{j,i}\!\left[f_i + \nabla_i f \cdot (\mathbf{d}_{j,i} - \bar{\mathbf{d}}_i)\right]$$

   Because $\sum_j A_{j,i}(\mathbf{d}_{j,i} - \bar{\mathbf{d}}_i) = \mathbf{0}$
   identically for every source cell $i$, 2nd-order smooth-flux accuracy is
   achieved without sacrificing exact global mass conservation ($\le 10^{-12}$).

### 2.3 Fail-Closed Validation Invariants

`src/terraroute/study/operators/mesh.py::MeshOperatorError` is raised on
unknown `mesh_topology`, non-finite coordinates, latitudes outside $[-90, 90]$,
non-monotonic CSR offsets, faces with fewer than 3 vertices, out-of-bounds node
indices, non-positive `face_areas_sr`, or source `values` length mismatches.

## 3. Spherical Harmonic Spectral Operators

`src/terraroute/study/operators/spectral.py::spherical_harmonic_regrid` maps
global scalar fields through real orthonormal spherical harmonics
$R_\ell^m(\theta, \phi)$ evaluated via `scipy.special.sph_harm_y` (with a
version-safe fallback for older SciPy builds):

$$R_\ell^m(\theta, \phi) = \begin{cases}
\sqrt{2}\,(-1)^{|m|}\,\operatorname{Im}\!\left[Y_\ell^{|m|}(\theta, \phi)\right] & m < 0 \\
\operatorname{Re}\!\left[Y_\ell^0(\theta, \phi)\right] & m = 0 \\
\sqrt{2}\,(-1)^m\,\operatorname{Re}\!\left[Y_\ell^m(\theta, \phi)\right] & m > 0
\end{cases}$$

where $\theta = \frac{\pi}{2} - \varphi \in [0, \pi]$ is colatitude and
$\phi \in [0, 2\pi)$ is longitude.

### 3.1 Spectral Analysis, Truncation, and Gibbs Diagnostics

- **`grid_type="regular"`:** Separable longitudinal Fourier projection followed
  by area-weighted ($\cos\varphi\,\Delta\varphi$) latitudinal Legendre least
  squares up to triangular truncation degree $T_{\max}$, recovering pure
  harmonics $Y_\ell^m$ ($\ell \le T_{\max}$) to machine precision.
- **`grid_type="reduced_gaussian"`:** Ring-normalized area-weighted least
  squares in the real $R_\ell^m$ basis across variable-length latitude rings.
- **Spectral Energy Retained Fraction:**

  $$E_{\mathrm{ret}} = \frac{\|\hat{f}_{\mathrm{src}}\|_w^2}{\|f_{\mathrm{src}}\|_w^2} \in [0, 1]$$

- **Gibbs Ringing Detection:**

  $$\Delta_{\mathrm{Gibbs}} = \max\!\left(0,\; \max(\hat{f}) - \max(f_{\mathrm{src}}),\; \min(f_{\mathrm{src}}) - \min(\hat{f})\right)$$

  `gibbs_ringing_detected` is `True` whenever $\Delta_{\mathrm{Gibbs}} > 0.02 \cdot (\max(f_{\mathrm{src}}) - \min(f_{\mathrm{src}}))$.

`src/terraroute/study/operators/spectral.py::SpectralOperatorError` fails closed
when `t_max < 0`, `t_max` exceeds source grid Nyquist resolution, `grid_type` is
unsupported, inputs contain non-finite values, latitudes leave $[-90, 90]$, or
array shapes mismatch.

## 4. Symbol and Test Traceability

- `src/terraroute/study/operators/mesh.py::UgridMeshSpec`
- `src/terraroute/study/operators/mesh.py::MeshRemapResult`
- `src/terraroute/study/operators/mesh.py::MeshOperatorError`
- `src/terraroute/study/operators/mesh.py::mesh_nearest`
- `src/terraroute/study/operators/mesh.py::mesh_bilinear`
- `src/terraroute/study/operators/mesh.py::mesh_patch`
- `src/terraroute/study/operators/mesh.py::mesh_conservative`
- `src/terraroute/study/operators/mesh.py::mesh_conservative2`
- `src/terraroute/study/operators/spectral.py::SpectralRemapResult`
- `src/terraroute/study/operators/spectral.py::SpectralOperatorError`
- `src/terraroute/study/operators/spectral.py::evaluate_real_sph_harm`
- `src/terraroute/study/operators/spectral.py::spherical_harmonic_regrid`
- `tests/test_operators_mesh_spectral.py`
