# 4D Temporal Axis Resampling & Multi-Sensor GEO+LEO Compositing (ATBD Chapter)

This chapter specifies TerraRoute's Wave-3B 4D temporal axis resampling operators
(`omni-gridder` `#980` parity) and multi-sensor geostationary + low-Earth-orbit
(GEO+LEO) compositing operators with coupled cloud-top height (CTH) parallax
geolocation uncertainty budgets.

## 1. End-to-End 4D Pipeline Architecture

```mermaid
flowchart LR
    A["4D Gridded / Satellite Inputs<br/>values (T_in, *spatial)<br/>1-D shared OR per-pixel scan times"]
    B["Fail-Closed Temporal Guard<br/>Strictly Increasing + Time Hull<br/>+ max_gap_secs Check"]
    C["Temporal Resampling Operator<br/>nearest_time | linear_time |<br/>cubic_hermite | akima |<br/>window_mean | window_sum"]
    D["TemporalRemapResult<br/>values, method,<br/>max_bracket_gap_secs, nan_count"]
    E["Multi-Sensor GEO+LEO Stack<br/>(M, *spatial): values, VZA, obs_times"]
    F["Compositing Selector<br/>min_zenith | latest |<br/>windowed_min_zenith<br/>+ Limb Cap (theta_v <= max_zenith_deg)"]
    G["Coupled CTH Parallax Budget<br/>Delta_s = Delta_h * tan(theta_v)"]
    H["CompositeResult<br/>values, selected_member_index,<br/>selected_zenith_deg,<br/>parallax_uncertainty_km, valid_fraction"]

    A --> B
    B -- "Valid" --> C
    B -- "Out-of-hull or gap > max_gap_secs" --> X["TemporalGapExceededError (Refuse)"]
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
```

## 2. 4D Temporal Axis Resampling (`src/terraroute/study/operators/temporal.py`)

Given an input field $X(t_i, \mathbf{x})$ of shape `(T_in, *spatial_shape)` with
source timestamps $t_i$ in float seconds (either a shared 1-D vector of shape
`(T_in,)` or a per-pixel satellite scan-time array of shape `(T_in, *spatial_shape)`
such as GOES ABI staggered scanlines) and target timestamps $\tau_k$ of shape
`(T_out,)`, `src/terraroute/study/operators/temporal.py::resample_temporal`
implements six operators matching `omni-gridder` `#980`:

| Method | Physical Support / Semantics | Formulation |
|---|---|---|
| `nearest_time` | Point sample / categorical | $X(\tau_k) = X(t_{i^*})$ where $i^* = \arg\min_i |t_i - \tau_k|$ |
| `linear_time` | Smooth intensive | $X(\tau_k) = (1 - w) X(t_L) + w X(t_R)$, $w = \frac{\tau_k - t_L}{t_R - t_L}$ |
| `cubic_hermite` | Bounded / front-preserving intensive | Monotone piecewise cubic Hermite (PCHIP) preventing Gibbs/Runge overshoot |
| `akima` | Smooth intensive with local outlier resistance | Local Akima 1-D cubic interpolation (`scipy.interpolate.Akima1DInterpolator`) |
| `window_mean` | Intensive window average | $\bar{X}_k = \frac{1}{|W_k|} \sum_{i \in W_k} X(t_i)$ over $[a_k, b_k]$ |
| `window_sum` | Extensive accumulation / cell integral | $S_k = \sum_{i \in W_k} X(t_i)$ with exact discrete partition conservation |

### 2.1 Extensive Integral Conservation (`window_sum`)

For contiguous target windows $[a_0, b_0], [a_1, b_1], \dots, [a_{K-1}, b_{K-1}]$
with $b_k = a_{k+1}$, interior windows use half-open intervals $[a_k, b_k)$ and
the final window uses the closed interval $[a_{K-1}, b_{K-1}]$. Every source
timestamp in $[a_0, b_{K-1}]$ belongs to exactly one window, guaranteeing zero
boundary double-counting and exact discrete extensive conservation:

$$\sum_{k=0}^{K-1} S_k(\mathbf{x}) = \sum_{i:\, a_0 \le t_i \le b_{K-1}} X(t_i, \mathbf{x}).$$

### 2.2 Fail-Closed Temporal Invariants

`src/terraroute/study/operators/temporal.py::resample_temporal` enforces three
hard refusal invariants before producing any output:

1. **Strict Monotonicity:** Source timestamps must be finite and strictly
   increasing along axis 0 ($t_{i+1} - t_i > 0$ at every pixel). Duplicate,
   decreasing, or `NaN` timestamps raise `ValueError`.
2. **No Silent Extrapolation (Time Hull Guard):** Every target timestamp $\tau_k$
   must lie within $[t_0, t_{T_{\text{in}}-1}]$ (for per-pixel clocks, within
   every pixel's hull). Out-of-hull targets raise
   `src/terraroute/study/operators/temporal.py::TemporalGapExceededError`.
3. **Maximum Bracketing Gap (`max_gap_secs`):** Whenever a bracketing interval
   $\Delta t_{\text{bracket}} = t_R - t_L$ (or an internal window spacing for
   `window_mean` / `window_sum`, or an empty window) exceeds `max_gap_secs`,
   execution fails closed with
   `src/terraroute/study/operators/temporal.py::TemporalGapExceededError`.

## 3. Multi-Sensor GEO+LEO Compositing (`src/terraroute/study/operators/compositing.py`)

Given $M$ co-registered sensor members of shape `(M, *spatial_shape)` with
values $X_m(\mathbf{x})$, viewing zenith angles $\theta_{v,m}(\mathbf{x})$
(degrees), and observation timestamps $t_m(\mathbf{x})$ (seconds), a member $m$
is eligible at pixel $\mathbf{x}$ if and only if $X_m$, $\theta_{v,m}$, and
$t_m$ are finite and $0^\circ \le \theta_{v,m} \le \theta_{\max}$ (default
`DEFAULT_MAX_ZENITH_DEG = 75.0` deg).

`src/terraroute/study/operators/compositing.py::composite_multi_sensor` supports
three selection rules:

1. **`min_zenith`:** Select $m^* = \arg\min_{m \in \mathcal{E}(\mathbf{x})} \theta_{v,m}(\mathbf{x})$
   to minimize limb foreshortening and parallax error.
2. **`latest`:** Select $m^* = \arg\max_{m \in \mathcal{E}(\mathbf{x})} t_m(\mathbf{x})$
   (breaking exact timestamp ties by lowest viewing zenith angle).
3. **`windowed_min_zenith`:** Restrict eligibility to observations within
   `window_secs` of `target_time_secs`,
   $|t_m(\mathbf{x}) - t_{\text{target}}| \le \Delta t_{\text{win}}$, and select
   the minimum viewing zenith angle among those fresh observations.

When $\mathcal{E}(\mathbf{x}) = \emptyset$ (all members `NaN`, limb-capped, or
stale outside `window_secs`), the pixel falls back deterministically to
`values = NaN`, `selected_member_index = -1`, `selected_zenith_deg = NaN`, and
`parallax_uncertainty_km = NaN`.

### 3.1 Coupled CTH Parallax Geolocation Uncertainty Budget

Along an oblique viewing zenith angle $\theta_v$, a cloud top at height $h$
above the reference ellipsoid experiences first-order horizontal parallax
displacement $s \approx h \tan\theta_v$. Propagating 1-sigma cloud-top height
retrieval uncertainty $\Delta h$ yields horizontal geolocation uncertainty:

$$\Delta s(\mathbf{x}) = \begin{cases} \Delta h(\mathbf{x}) \tan\theta_v(\mathbf{x}), & 0^\circ \le \theta_v(\mathbf{x}) \le \theta_{\max}, \\ \text{NaN}, & \theta_v(\mathbf{x}) > \theta_{\max} \text{ or non-finite inputs.} \end{cases}$$

Implemented in
`src/terraroute/study/operators/compositing.py::compute_parallax_uncertainty_km`,
this couples directly to the selected member's $\theta_v$ and CTH uncertainty in
`src/terraroute/study/operators/compositing.py::CompositeResult`.

## 4. Symbol & Test Traceability

- `src/terraroute/study/operators/temporal.py::TEMPORAL_METHODS`
- `src/terraroute/study/operators/temporal.py::TemporalGapExceededError`
- `src/terraroute/study/operators/temporal.py::TemporalRemapResult`
- `src/terraroute/study/operators/temporal.py::resample_temporal`
- `src/terraroute/study/operators/compositing.py::COMPOSITE_METHODS`
- `src/terraroute/study/operators/compositing.py::DEFAULT_MAX_ZENITH_DEG`
- `src/terraroute/study/operators/compositing.py::CompositeResult`
- `src/terraroute/study/operators/compositing.py::compute_parallax_uncertainty_km`
- `src/terraroute/study/operators/compositing.py::composite_multi_sensor`
- `tests/test_operators_temporal_compositing.py`
