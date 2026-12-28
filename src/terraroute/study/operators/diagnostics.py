"""Vector wind error diagnostics, Jacobian distortion, and runtime/RSS telemetry.

Implements exact vector verification metrics and runtime telemetry for
horizontal and projected vector-wind regridding:

* Vector RMSE (``vector_rmse``, m/s)
* Wind speed bias (``speed_bias``, m/s)
* Circular angular error in degrees masked where reference speed > 1 m/s
  (``circular_angular_error_deg``)
* Relative vorticity and horizontal divergence RMSE (``vorticity_divergence_rmse``,
  s^-1) using exact spherical metric factors on ``GeoGrid`` and conformal map
  scale factors on ``ProjectedGrid``
* Kinetic energy ratio (``kinetic_energy_ratio``, dimensionless)
* Projection Jacobian areal distortion summary (``jacobian_distortion``)
* Wall-clock latency in milliseconds (``wall_time_ms``) and peak resident set
  size in megabytes (``peak_rss_mb``)
"""

from __future__ import annotations

import resource
import sys
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from terraroute.study.operators.geographic import (
    EARTH_RADIUS_KM,
    ExtendedMethod,
    GeoGrid,
    MaskPolicy,
)
from terraroute.study.operators.projected import GridLike, ProjectedGrid
from terraroute.study.operators.vector import (
    VectorFrame,
    VectorRegridResult,
    VectorTransport,
    meridian_convergence_deg,
    regrid_vector_timed,
    rotate_earth_to_grid,
)

DEFAULT_ANGLE_SPEED_THRESHOLD_MS = 1.0
"""Minimum reference wind speed (m/s) included in circular angular error calculations."""


@dataclass(frozen=True)
class ExecutionTelemetry:
    """Wall-clock runtime and process peak resident set size (RSS)."""

    wall_time_ms: float
    peak_rss_mb: float


@dataclass(frozen=True)
class JacobianDistortion:
    """Summary of grid map-projection Jacobian areal distortion ``J = dA_map / dA_earth``."""

    min: float
    p50: float
    p95: float
    max: float
    ratio_max_min: float
    max_abs_log_distortion: float


@dataclass(frozen=True)
class VectorDiagnostics:
    """Complete vector-wind error, dynamical, distortion, and telemetry report."""

    vector_rmse: float
    speed_bias: float
    circular_angular_error_deg: float
    circular_angular_rmse_deg: float
    angular_valid_count: int
    vorticity_rmse: float
    divergence_rmse: float
    ke_ratio: float
    jacobian_distortion_min: float
    jacobian_distortion_max: float
    jacobian_distortion_ratio: float
    wall_time_ms: float
    peak_rss_mb: float


def current_peak_rss_mb() -> float:
    """Return process peak resident set size in megabytes (cross-platform macOS/Linux)."""
    ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


def measure_execution[T](fn: Callable[..., T], *args, **kwargs) -> tuple[T, ExecutionTelemetry]:
    """Execute ``fn(*args, **kwargs)`` and capture ``wall_time_ms`` and ``peak_rss_mb``."""
    start = perf_counter()
    result = fn(*args, **kwargs)
    wall_time_ms = (perf_counter() - start) * 1000.0
    return result, ExecutionTelemetry(wall_time_ms=wall_time_ms, peak_rss_mb=current_peak_rss_mb())


def _valid_pair_and_weights(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    up = np.asarray(u_pred, dtype=float)
    vp = np.asarray(v_pred, dtype=float)
    ur = np.asarray(u_ref, dtype=float)
    vr = np.asarray(v_ref, dtype=float)
    if not (up.shape == vp.shape == ur.shape == vr.shape):
        raise ValueError(
            f"vector arrays must share shape; got {up.shape}, {vp.shape}, {ur.shape}, {vr.shape}"
        )
    valid = np.isfinite(up) & np.isfinite(vp) & np.isfinite(ur) & np.isfinite(vr)
    if weights is None:
        w = np.ones_like(up, dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        if w.shape != up.shape:
            raise ValueError(f"weights shape {w.shape} != field shape {up.shape}")
        if np.any(w[valid] < 0.0):
            raise ValueError("weights must be non-negative")
        valid = valid & np.isfinite(w) & (w > 0.0)
    return up, vp, ur, vr, w, valid


def vector_rmse(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> float:
    """Area-weighted Vector RMSE ``sqrt(mean(|V_pred - V_ref|^2))`` in m/s."""
    up, vp, ur, vr, w, valid = _valid_pair_and_weights(u_pred, v_pred, u_ref, v_ref, weights)
    if not np.any(valid):
        return float("nan")
    sq_err = (up[valid] - ur[valid]) ** 2 + (vp[valid] - vr[valid]) ** 2
    wv = w[valid]
    return float(np.sqrt(np.sum(wv * sq_err) / np.sum(wv)))


def speed_bias(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> float:
    """Area-weighted wind-speed bias ``mean(|V_pred| - |V_ref|)`` in m/s."""
    up, vp, ur, vr, w, valid = _valid_pair_and_weights(u_pred, v_pred, u_ref, v_ref, weights)
    if not np.any(valid):
        return float("nan")
    diff = np.hypot(up[valid], vp[valid]) - np.hypot(ur[valid], vr[valid])
    wv = w[valid]
    return float(np.sum(wv * diff) / np.sum(wv))


def circular_angular_error_deg(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    *,
    speed_threshold_ms: float = DEFAULT_ANGLE_SPEED_THRESHOLD_MS,
    weights: np.ndarray | None = None,
) -> tuple[float, float, int]:
    """Circular angular error (deg) masked strictly where reference speed > ``speed_threshold_ms``.

    Uses the branch-cut-free cross/dot formulation
    ``atan2(u_ref * v_pred - v_ref * u_pred, u_ref * u_pred + v_ref * v_pred)``
    mapped into ``(-180, 180]`` degrees.

    Returns ``(mean_abs_deg, rmse_deg, valid_count)``.
    """
    if speed_threshold_ms < 0.0:
        raise ValueError("speed_threshold_ms must be non-negative")
    up, vp, ur, vr, w, valid = _valid_pair_and_weights(u_pred, v_pred, u_ref, v_ref, weights)
    ref_speed = np.hypot(ur, vr)
    pred_speed = np.hypot(up, vp)
    mask = valid & (ref_speed > speed_threshold_ms) & (pred_speed > 0.0)
    count = int(np.sum(mask))
    if count == 0:
        return float("nan"), float("nan"), 0
    cross = ur[mask] * vp[mask] - vr[mask] * up[mask]
    dot = ur[mask] * up[mask] + vr[mask] * vp[mask]
    abs_deg = np.abs(np.rad2deg(np.arctan2(cross, dot)))
    wm = w[mask]
    wsum = float(np.sum(wm))
    mean_abs = float(np.sum(wm * abs_deg) / wsum)
    rmse_deg = float(np.sqrt(np.sum(wm * abs_deg**2) / wsum))
    return mean_abs, rmse_deg, count


def kinetic_energy_ratio(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> float:
    """Ratio of predicted to reference area-weighted kinetic energy ``KE_pred / KE_ref``."""
    up, vp, ur, vr, w, valid = _valid_pair_and_weights(u_pred, v_pred, u_ref, v_ref, weights)
    if not np.any(valid):
        return float("nan")
    wv = w[valid]
    ke_pred = 0.5 * float(np.sum(wv * (up[valid] ** 2 + vp[valid] ** 2)))
    ke_ref = 0.5 * float(np.sum(wv * (ur[valid] ** 2 + vr[valid] ** 2)))
    if ke_ref <= 0.0:
        return float("nan")
    return float(ke_pred / ke_ref)


def _finite_diff_2d(field: np.ndarray, coords_1d: np.ndarray, *, axis: int) -> np.ndarray:
    """Second-order central finite differences (first-order at edges) along ``axis``."""
    return np.gradient(field, coords_1d, axis=axis, edge_order=1)


def vorticity_and_divergence(
    u_east: np.ndarray,
    v_north: np.ndarray,
    grid: GridLike,
    *,
    earth_radius_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute relative vertical vorticity ``zeta`` and horizontal divergence ``div`` (s^-1).

    On ``GeoGrid``, evaluates spherical-coordinate derivatives with exact
    ``cos(lat)`` metric factors:
        ``zeta = (dv/dlon - d(u * cos(lat))/dlat) / (R * cos(lat))``
        ``div  = (du/dlon + d(v * cos(lat))/dlat) / (R * cos(lat))``

    On conformal ``ProjectedGrid`` (LCC, Polar Stereographic), rotates
    Earth-relative ``(u_east, v_north)`` to grid-relative ``(u_g, v_g)`` and
    evaluates the exact conformal map-factor identities with linear scale
    ``m = ds_map / ds_earth``:
        ``zeta = m^2 * (d(v_g / m)/dx - d(u_g / m)/dy)``
        ``div  = m^2 * (d(u_g / m)/dx + d(v_g / m)/dy)``
    """
    u_e = np.asarray(u_east, dtype=float)
    v_n = np.asarray(v_north, dtype=float)
    if u_e.shape != grid.shape or v_n.shape != grid.shape:
        raise ValueError(
            f"vector shapes {u_e.shape}, {v_n.shape} do not match grid shape {grid.shape}"
        )
    if grid.shape[0] < 2 or grid.shape[1] < 2:
        raise ValueError("grid must have at least 2 cells along each axis for derivatives")

    if isinstance(grid, GeoGrid):
        radius_m = (EARTH_RADIUS_KM * 1000.0) if earth_radius_m is None else float(earth_radius_m)
        lon_rad = np.deg2rad(grid.lon_centers)
        lat_rad = np.deg2rad(grid.lat_centers)
        cos_lat = np.cos(lat_rad)[:, None]
        safe_cos = np.where(np.abs(cos_lat) > 1e-12, cos_lat, np.nan)
        dv_dlon = _finite_diff_2d(v_n, lon_rad, axis=1)
        du_dlon = _finite_diff_2d(u_e, lon_rad, axis=1)
        du_cos_dlat = _finite_diff_2d(u_e * cos_lat, lat_rad, axis=0)
        dv_cos_dlat = _finite_diff_2d(v_n * cos_lat, lat_rad, axis=0)
        vort = (dv_dlon - du_cos_dlat) / (radius_m * safe_cos)
        div = (du_dlon + dv_cos_dlat) / (radius_m * safe_cos)
        return vort, div

    conv = meridian_convergence_deg(grid)
    u_g, v_g = rotate_earth_to_grid(u_e, v_n, conv)
    m = grid.map_scale_factors()
    m2 = m * m
    dv_m_dx = _finite_diff_2d(v_g / m, grid.x_centers, axis=1)
    du_m_dy = _finite_diff_2d(u_g / m, grid.y_centers, axis=0)
    du_m_dx = _finite_diff_2d(u_g / m, grid.x_centers, axis=1)
    dv_m_dy = _finite_diff_2d(v_g / m, grid.y_centers, axis=0)
    vort = m2 * (dv_m_dx - du_m_dy)
    div = m2 * (du_m_dx + dv_m_dy)
    return vort, div


def vorticity_divergence_rmse(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    grid: GridLike,
    *,
    weights: np.ndarray | None = None,
    interior_margin: int = 1,
) -> tuple[float, float]:
    """Area-weighted RMSE of relative vorticity and horizontal divergence (s^-1).

    Excludes ``interior_margin`` boundary cells on each side (default 1) when
    the grid is large enough so one-sided boundary stencils do not bias interior
    dynamical errors.
    """
    vort_p, div_p = vorticity_and_divergence(u_pred, v_pred, grid)
    vort_r, div_r = vorticity_and_divergence(u_ref, v_ref, grid)

    w = np.ones(grid.shape, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != grid.shape:
        raise ValueError(f"weights shape {w.shape} != grid shape {grid.shape}")

    ny, nx = grid.shape
    if interior_margin > 0 and ny > 2 * interior_margin and nx > 2 * interior_margin:
        sl = (
            slice(interior_margin, ny - interior_margin),
            slice(interior_margin, nx - interior_margin),
        )
        vort_p, vort_r = vort_p[sl], vort_r[sl]
        div_p, div_r = div_p[sl], div_r[sl]
        w = w[sl]

    valid_v = np.isfinite(vort_p) & np.isfinite(vort_r) & np.isfinite(w) & (w > 0.0)
    valid_d = np.isfinite(div_p) & np.isfinite(div_r) & np.isfinite(w) & (w > 0.0)
    vort_rmse = (
        float(
            np.sqrt(
                np.sum(w[valid_v] * (vort_p[valid_v] - vort_r[valid_v]) ** 2)
                / np.sum(w[valid_v])
            )
        )
        if np.any(valid_v)
        else float("nan")
    )
    div_rmse = (
        float(
            np.sqrt(
                np.sum(w[valid_d] * (div_p[valid_d] - div_r[valid_d]) ** 2) / np.sum(w[valid_d])
            )
        )
        if np.any(valid_d)
        else float("nan")
    )
    return vort_rmse, div_rmse


def jacobian_distortion(grid: GridLike) -> JacobianDistortion:
    """Summarize areal Jacobian distortion ``J = dA_map / dA_earth`` over ``grid``.

    For ``ProjectedGrid``, ``J`` is ``pyproj``'s exact projection areal scale
    factor ``areal_scale``. For ``GeoGrid``, ``J`` is the plate-carree metric
    areal scale ``1 / cos(lat)`` (degree-box area relative to true spherical
    surface area), bounded away from exact poles.
    """
    if isinstance(grid, ProjectedGrid):
        jac = grid.areal_scale_factors()
    else:
        cos_lat = np.cos(np.deg2rad(grid.lat_centers))
        safe = np.maximum(cos_lat, 1e-12)
        jac = np.broadcast_to((1.0 / safe)[:, None], grid.shape).copy()

    finite = jac[np.isfinite(jac) & (jac > 0.0)]
    if finite.size == 0:
        return JacobianDistortion(
            min=float("nan"),
            p50=float("nan"),
            p95=float("nan"),
            max=float("nan"),
            ratio_max_min=float("nan"),
            max_abs_log_distortion=float("nan"),
        )
    j_min = float(np.min(finite))
    j_max = float(np.max(finite))
    return JacobianDistortion(
        min=j_min,
        p50=float(np.percentile(finite, 50.0)),
        p95=float(np.percentile(finite, 95.0)),
        max=j_max,
        ratio_max_min=float(j_max / j_min),
        max_abs_log_distortion=float(np.max(np.abs(np.log(finite)))),
    )


def compute_vector_diagnostics(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    target_grid: GridLike,
    *,
    speed_threshold_ms: float = DEFAULT_ANGLE_SPEED_THRESHOLD_MS,
    wall_time_ms: float = 0.0,
    peak_rss_mb: float | None = None,
    area_weighted: bool = True,
    interior_margin: int = 1,
) -> VectorDiagnostics:
    """Compute the full vector diagnostics suite on Earth-relative winds on ``target_grid``."""
    weights = target_grid.cell_areas_km2 if area_weighted else None
    vrmse = vector_rmse(u_pred, v_pred, u_ref, v_ref, weights=weights)
    sbias = speed_bias(u_pred, v_pred, u_ref, v_ref, weights=weights)
    ang_mean, ang_rmse, ang_count = circular_angular_error_deg(
        u_pred,
        v_pred,
        u_ref,
        v_ref,
        speed_threshold_ms=speed_threshold_ms,
        weights=weights,
    )
    vort_rmse, div_rmse = vorticity_divergence_rmse(
        u_pred,
        v_pred,
        u_ref,
        v_ref,
        target_grid,
        weights=weights,
        interior_margin=interior_margin,
    )
    ke_rat = kinetic_energy_ratio(u_pred, v_pred, u_ref, v_ref, weights=weights)
    jdist = jacobian_distortion(target_grid)
    rss_mb = current_peak_rss_mb() if peak_rss_mb is None else float(peak_rss_mb)
    return VectorDiagnostics(
        vector_rmse=vrmse,
        speed_bias=sbias,
        circular_angular_error_deg=ang_mean,
        circular_angular_rmse_deg=ang_rmse,
        angular_valid_count=ang_count,
        vorticity_rmse=vort_rmse,
        divergence_rmse=div_rmse,
        ke_ratio=ke_rat,
        jacobian_distortion_min=jdist.min,
        jacobian_distortion_max=jdist.max,
        jacobian_distortion_ratio=jdist.ratio_max_min,
        wall_time_ms=float(wall_time_ms),
        peak_rss_mb=rss_mb,
    )


def evaluate_vector_regrid(
    method: ExtendedMethod,
    u_src: np.ndarray,
    v_src: np.ndarray,
    u_ref: np.ndarray,
    v_ref: np.ndarray,
    source: GridLike,
    target: GridLike,
    *,
    source_frame: VectorFrame | None = None,
    uv_relative_to_grid: bool | None = None,
    rotate: bool = True,
    transport: VectorTransport = "cartesian_3d",
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
    speed_threshold_ms: float = DEFAULT_ANGLE_SPEED_THRESHOLD_MS,
    area_weighted: bool = True,
    interior_margin: int = 1,
) -> tuple[VectorRegridResult, VectorDiagnostics]:
    """Run vector regridding to Earth-relative target winds and return result + diagnostics."""
    result, telemetry = measure_execution(
        regrid_vector_timed,
        method,
        u_src,
        v_src,
        source,
        target,
        source_frame=source_frame,
        target_frame="earth_relative",
        uv_relative_to_grid=uv_relative_to_grid,
        rotate=rotate,
        transport=transport,
        mask_policy=mask_policy,
        src_mask=src_mask,
        dst_mask=dst_mask,
    )
    diagnostics = compute_vector_diagnostics(
        result.u,
        result.v,
        u_ref,
        v_ref,
        target,
        speed_threshold_ms=speed_threshold_ms,
        wall_time_ms=telemetry.wall_time_ms,
        peak_rss_mb=telemetry.peak_rss_mb,
        area_weighted=area_weighted,
        interior_margin=interior_margin,
    )
    return result, diagnostics
