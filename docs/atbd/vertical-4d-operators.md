# 4-D Vertical Column Remapping Operators & Closed-Hull Physics Guard (ATBD Chapter)

This chapter specifies the mathematical basis, physical coordinate transformations,
fail-closed extrapolation guards, and verification contracts for TerraRoute's
4-D vertical column remapping subsystem (`src/terraroute/study/operators/vertical.py`),
aligned with `omni-gridder` `#979` and `#1801`.

## 1. Architecture & Fail-Closed Pipeline Flow

```mermaid
flowchart LR
    A["Input Field & Vertical Coords<br/>(1-D column or N-D along axis)"]
    B["Coordinate Model & Positivity<br/>compute_hybrid_pressure_pa /<br/>icao_flight_level_to_pressure_pa"]
    C["Strict Monotonicity Guard<br/>validate_monotonic_coordinate"]
    D["Closed-Hull Physics Guard<br/>validate_closed_hull"]
    E["Vertical Operator Dispatch<br/>remap_vertical"]
    F1["linear_log_pressure<br/>(linear in ln p)"]
    F2["linear_pressure / linear_height<br/>(linear in p, z, or theta)"]
    F3["nearest_vertical<br/>(nearest level in hull)"]
    F4["vertical_conservative_fv<br/>(1-D FV overlap integral)"]
    G["VerticalRemapResult<br/>(values, column_mass_defect_rel,<br/>nan_count) + Structured JSON Log"]
    X1["VerticalCoordinateError<br/>(Refuse non-monotonic / invalid)"]
    X2["ClosedHullExtrapolationError<br/>(Refuse out-of-hull; zero clamping)"]

    A --> B --> C
    C -- "Valid" --> D
    C -- "Invalid" --> X1
    D -- "Inside Closed Hull" --> E
    D -- "Outside [min, max]" --> X2
    E --> F1 --> G
    E --> F2 --> G
    E --> F3 --> G
    E --> F4 --> G
```

## 2. Vertical Coordinate Systems

`src/terraroute/study/operators/vertical.py::VerticalCoordinateKind` enumerates the
five physical vertical coordinate systems tracked for provenance and positivity
enforcement:

| Enum Member | Wire Value | Physical Units | Positivity Required |
|---|---|---|---|
| `PRESSURE_PA` | `"pressure_pa"` | Pascals ($\text{Pa}$) | Yes ($p > 0$) |
| `HYBRID_SIGMA_PRESSURE` | `"hybrid_sigma_pressure"` | Pascals ($\text{Pa}$) | Yes ($p > 0$) |
| `HEIGHT_M` | `"height_m"` | Metres ($\text{m}$) | No |
| `ICAO_FLIGHT_LEVEL` | `"icao_flight_level"` | Converted to $\text{Pa}$ via ISA | Yes ($p > 0$) |
| `ISENTROPIC_THETA_K` | `"isentropic_theta_k"` | Kelvin ($\text{K}$) | No |

### 2.1 Hybrid Sigma-Pressure Levels

`src/terraroute/study/operators/vertical.py::compute_hybrid_pressure_pa` constructs
full 3-D/N-D pressure columns from 1-D hybrid coefficients $(a_k, b_k)$ and surface
pressure $p_s(\mathbf{x})$ under both standard NWP conventions:

$$
p_k(\mathbf{x}) =
\begin{cases}
a_k + b_k \, p_s(\mathbf{x}), & \text{when } p_0 \text{ is omitted (ECMWF/IFS/ERA5)}, \\
a_k \, p_0 + b_k \, p_s(\mathbf{x}), & \text{when } p_0 > 0 \text{ is provided (CESM/CAM/NCAR)}.
\end{cases}
$$

Every resulting column is validated to be strictly positive and strictly monotonic
along the vertical axis; crossing or inverted model levels fail closed with
`src/terraroute/study/operators/vertical.py::VerticalCoordinateError`.

### 2.2 ICAO Flight Level to ISA Pressure

`src/terraroute/study/operators/vertical.py::icao_flight_level_to_pressure_pa` converts
ICAO flight level $\mathrm{FL}$ (pressure altitude in hundreds of feet,
$h = 100 \times 0.3048 \times \mathrm{FL}\,\text{m}$) to pressure using the
1975 International Standard Atmosphere (ICAO Doc 7488, constants
`src/terraroute/study/operators/vertical.py::ISA_P0_PA`,
`src/terraroute/study/operators/vertical.py::ISA_T0_K`,
`src/terraroute/study/operators/vertical.py::ISA_G0_M_S2`,
`src/terraroute/study/operators/vertical.py::ISA_R_AIR_J_KG_K`,
`src/terraroute/study/operators/vertical.py::ISA_TROPOSPHERE_LAPSE_K_PER_M`):

$$
p(h) =
\begin{cases}
p_0 \left(1 - \dfrac{L_0 h}{T_0}\right)^{g_0 / (R_d L_0)}, & 0 \le h \le 11{,}000\,\text{m}, \\[8pt]
p_{11} \exp\!\left(-\dfrac{g_0 (h - h_{11})}{R_d T_{11}}\right), & 11{,}000 < h \le 20{,}000\,\text{m}, \\[8pt]
p_{20} \left(1 - \dfrac{L_2 (h - h_{20})}{T_{11}}\right)^{g_0 / (R_d L_2)}, & 20{,}000 < h \le 32{,}000\,\text{m},
\end{cases}
$$

where $T_{11} = 216.65\,\text{K}$ and $L_2 = -0.001\,\text{K\,m}^{-1}$. Flight levels
with $h < 0$ or $h > 32{,}000\,\text{m}$ or non-finite values fail closed.

## 3. Fail-Closed Closed-Hull Physics Guard

Consistent with `omni-gridder` `#979` / `#1801`, vertical extrapolation above model
top or below terrain surface is physically ill-posed and strictly prohibited.

`src/terraroute/study/operators/vertical.py::validate_closed_hull` enforces, for
every column $c$ and every target level (or target interface) $\zeta^{\text{dst}}_{j,c}$:

$$
\min_i \zeta^{\text{src}}_{i,c} \;\le\; \zeta^{\text{dst}}_{j,c} \;\le\; \max_i \zeta^{\text{src}}_{i,c}.
$$

Any violation — including a single elevated-terrain grid cell in a 3-D hybrid
sigma-pressure array whose surface pressure $p_s(\mathbf{x})$ lies above a target
isobaric level — emits a structured warning event (`vertical_closed_hull_refused`)
and raises `src/terraroute/study/operators/vertical.py::ClosedHullExtrapolationError`.
Zero silent clamping and zero linear/constant boundary extrapolation occur.

## 4. Vertical Remapping Operators

All five operators accept 1-D columns or N-D arrays along an arbitrary `axis`,
support both strictly increasing and strictly decreasing vertical coordinates, and
are accessible individually or through
`src/terraroute/study/operators/vertical.py::remap_vertical`:

1. **`linear_log_pressure`** (`src/terraroute/study/operators/vertical.py::linear_log_pressure`):
   Linear interpolation in $\phi(p) = \ln p$. For target pressure $p^*$ bracketed
   by $[p_0, p_1]$:
   $$
   w_1 = \frac{\ln p^* - \ln p_0}{\ln p_1 - \ln p_0}, \qquad
   q(p^*) = (1 - w_1) q_0 + w_1 q_1.
   $$
   Recovers hydrostatic isothermal geopotential height $z(p) = -H \ln(p/p_0)$ and
   log-pressure linear temperature profiles to machine precision.
2. **`linear_pressure`** (`src/terraroute/study/operators/vertical.py::linear_pressure`):
   Linear interpolation directly in pressure $p$ ($\text{Pa}$).
3. **`linear_height`** (`src/terraroute/study/operators/vertical.py::linear_height`):
   Linear interpolation in geometric/geopotential height $z$ ($\text{m}$) or any
   monotonic coordinate such as isentropic potential temperature $\theta$ ($\text{K}$).
   Recovers constant-lapse-rate profiles $T(z) = T_0 - L z$ to machine precision.
4. **`nearest_vertical`** (`src/terraroute/study/operators/vertical.py::nearest_vertical`):
   Selects the source level minimizing $|\zeta^* - \zeta_i|$ inside the closed hull.
5. **`vertical_conservative_fv`** (`src/terraroute/study/operators/vertical.py::vertical_conservative_fv`):
   1-D finite-volume piecewise-constant layer-integral overlap across arbitrary
   (including non-nested) source interfaces $\{\zeta^{\text{src}}_i\}_{i=0}^{N_s}$
   and target interfaces $\{\zeta^{\text{dst}}_j\}_{j=0}^{N_d}$:
   $$
   q^{\text{dst}}_j = \frac{1}{\zeta^{\text{dst,hi}}_j - \zeta^{\text{dst,lo}}_j}
   \sum_{i=0}^{N_s - 1} q^{\text{src}}_i \,
   \max\!\left(0,\; \min(\zeta^{\text{src,hi}}_i, \zeta^{\text{dst,hi}}_j)
   - \max(\zeta^{\text{src,lo}}_i, \zeta^{\text{dst,lo}}_j)\right).
   $$
   The relative column mass defect reported in
   `src/terraroute/study/operators/vertical.py::VerticalRemapResult` is:
   $$
   \delta_{\text{rel}} = \max_{c \in \text{finite}}
   \frac{\left|\sum_j q^{\text{dst}}_{j,c} \Delta \zeta^{\text{dst}}_{j,c}
   - \int_{\zeta^{\text{dst}}_{\min,c}}^{\zeta^{\text{dst}}_{\max,c}} q^{\text{src}}_c(\zeta)\,d\zeta\right|}
   {\max\!\left(\left|\int_{\zeta^{\text{dst}}_{\min,c}}^{\zeta^{\text{dst}}_{\max,c}} q^{\text{src}}_c(\zeta)\,d\zeta\right|,\; 10^{-30}\right)}
   \;\le\; 10^{-12}.
   $$

## 5. NaN Propagation & Structured Logging

- **Pointwise linear operators:** If a target level lands exactly on a source node,
  that node's value is returned even if the adjacent node is `NaN`; otherwise any
  `NaN` in either bracketing node propagates to the target level without corrupting
  unrelated intervals.
- **Conservative finite-volume operator:** Any target layer with strictly positive
  overlap with a `NaN` source layer becomes `NaN`; non-overlapping layers remain
  exact and finite.
- **Structured logging:** Every completed remap emits a structured log event
  `vertical_remap_completed` (carrying `method`, `coord_kind`, `axis`, `src_levels`,
  `dst_levels`, `n_columns`, `nan_count`, and `column_mass_defect_rel`), formatted
  as single-line JSON by `src/terraroute/logging_utils.py::JsonLogFormatter`.

## 6. Symbol & Test Traceability

- `src/terraroute/study/operators/vertical.py::VerticalCoordinateKind`
- `src/terraroute/study/operators/vertical.py::VerticalRemapMethod`
- `src/terraroute/study/operators/vertical.py::VerticalCoordinateError`
- `src/terraroute/study/operators/vertical.py::ClosedHullExtrapolationError`
- `src/terraroute/study/operators/vertical.py::VerticalRemapResult`
- `src/terraroute/study/operators/vertical.py::icao_flight_level_to_pressure_pa`
- `src/terraroute/study/operators/vertical.py::compute_hybrid_pressure_pa`
- `src/terraroute/study/operators/vertical.py::validate_monotonic_coordinate`
- `src/terraroute/study/operators/vertical.py::validate_closed_hull`
- `src/terraroute/study/operators/vertical.py::linear_log_pressure`
- `src/terraroute/study/operators/vertical.py::linear_pressure`
- `src/terraroute/study/operators/vertical.py::linear_height`
- `src/terraroute/study/operators/vertical.py::nearest_vertical`
- `src/terraroute/study/operators/vertical.py::vertical_conservative_fv`
- `src/terraroute/study/operators/vertical.py::remap_vertical`
- `tests/test_operators_vertical.py`
