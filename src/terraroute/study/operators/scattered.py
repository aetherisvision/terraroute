"""Vectorized MIT/BSD scattered PointList <-> Grid interpolation operators.

Provides pure NumPy/SciPy geospatial operators for transforming between
rectilinear latitude/longitude grids and irregular station, buoy, or flight-track
point lists without GPL dependencies:

* :func:`extract_grid_to_pointlist` — ``Grid -> PointList`` extraction using
  ``bilinear`` or ``nearest`` interpolation with NaN propagation and
  out-of-domain masking.
* :func:`pointlist_to_grid` — ``PointList -> Grid`` objective analysis supporting
  five classical meteorological and geostatistical estimators:

  1. ``idw`` — Inverse-Distance Weighting with power ``p``, optional search
     ``radius_km``, optional ``k_neighbors`` cap, and bullseye dominance
     diagnostics.
  2. ``cressman`` — Multi-pass Cressman (1959) successive-correction analysis
     with shrinking influence radii ``radii_km``.
  3. ``barnes`` — Multi-pass Barnes (1964, 1973) Gaussian objective analysis
     with scale parameter ``kappa_km2`` and convergence factor ``gamma``.
  4. ``ordinary_kriging`` — Spherical or exponential variogram Best Linear
     Unbiased Estimator (BLUE) returning both predicted values and native
     kriging estimation variance :math:`\\sigma_k^2`.
  5. ``rbf`` — Radial Basis Function interpolation via
     :class:`scipy.interpolate.RBFInterpolator` (``thin_plate_spline``,
     ``multiquadric``, ``gaussian``) with smoothing nugget and convex-hull
     extrapolation reporting/masking.

* :class:`ScatteredRemapResult` — Frozen result container carrying gridded
  predictions, optional kriging variance, convex-hull extrapolation fraction,
  NaN count, and method diagnostics.

All coordinates use WGS-84 geographic degrees (EPSG:4326) with spherical
great-circle / 3-D chordal distances in kilometres (``EARTH_RADIUS_KM``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay, QhullError

from terraroute.study.operators.geographic import EARTH_RADIUS_KM

logger = logging.getLogger(__name__)

EXTRACT_METHODS: tuple[str, ...] = ("bilinear", "nearest")
ExtractMethod = Literal["bilinear", "nearest"]

OBJECTIVE_ANALYSIS_METHODS: tuple[str, ...] = (
    "idw",
    "cressman",
    "barnes",
    "ordinary_kriging",
    "rbf",
)
ObjectiveAnalysisMethod = Literal[
    "idw",
    "cressman",
    "barnes",
    "ordinary_kriging",
    "rbf",
]

VARIOGRAM_MODELS: tuple[str, ...] = ("spherical", "exponential")
VariogramModel = Literal["spherical", "exponential"]

RBF_KERNELS: tuple[str, ...] = ("thin_plate_spline", "multiquadric", "gaussian")
RbfKernel = Literal["thin_plate_spline", "multiquadric", "gaussian"]

_EXACT_SITE_TOL_KM = 1e-9
_BULLSEYE_WEIGHT_THRESHOLD = 0.75


class ScatteredOperatorError(ValueError):
    """Raised when scattered operator inputs or hyperparameters fail validation."""


@dataclass(frozen=True)
class ScatteredRemapResult:
    """Result container for ``PointList -> Grid`` objective analysis.

    Attributes:
        values: 2-D ``float64`` gridded analysis array matching destination shape.
        method: Objective analysis method name from :data:`OBJECTIVE_ANALYSIS_METHODS`.
        kriging_variance: Native Ordinary Kriging estimation variance
            :math:`\\sigma_k^2` (same shape as ``values``) when
            ``method == "ordinary_kriging"``, otherwise ``None``.
        outside_hull_frac: Fraction in ``[0.0, 1.0]`` of destination grid points
            lying outside the 2-D convex hull of valid observation stations.
        nan_count: Number of ``NaN`` cells in ``values``.
        diagnostics: Method-specific scalar telemetry (never raw field arrays).
    """

    values: np.ndarray
    method: str
    kriging_variance: np.ndarray | None = None
    outside_hull_frac: float = 0.0
    nan_count: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Coordinate, geometry, and validation helpers (DRY / SRP)
# ---------------------------------------------------------------------------


def _as_1d_float64(values: ArrayLike, name: str) -> np.ndarray:
    """Convert ``values`` to a contiguous 1-D ``float64`` array."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ScatteredOperatorError(f"{name} must be 1-D, got shape {arr.shape}")
    return arr


def _validate_lat_bounds(lats_deg: np.ndarray, name: str) -> None:
    """Ensure all finite latitudes lie within ``[-90, 90]`` degrees."""
    finite = lats_deg[np.isfinite(lats_deg)]
    if finite.size > 0 and (np.any(finite < -90.0) or np.any(finite > 90.0)):
        raise ScatteredOperatorError(f"{name} must lie in [-90, 90] degrees")


def _prepare_dst_mesh(
    dst_lats_deg: ArrayLike,
    dst_lons_deg: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Normalize destination coordinates into 2-D ``(lat2d, lon2d)`` meshes.

    Accepts either 1-D rectilinear axes ``(ny,)`` and ``(nx,)`` or pre-built
    2-D meshes ``(ny, nx)`` of identical shape.

    Returns:
        Tuple ``(dst_lat_2d, dst_lon_2d, target_shape)``.

    Raises:
        ScatteredOperatorError: If shapes are empty, mismatched, or non-finite.
    """
    lats = np.asarray(dst_lats_deg, dtype=np.float64)
    lons = np.asarray(dst_lons_deg, dtype=np.float64)

    if lats.ndim == 1 and lons.ndim == 1:
        if lats.size == 0 or lons.size == 0:
            raise ScatteredOperatorError("destination coordinate axes must be non-empty")
        lon2d, lat2d = np.meshgrid(lons, lats)
    elif lats.ndim == 2 and lons.ndim == 2:
        if lats.shape != lons.shape or lats.size == 0:
            raise ScatteredOperatorError(
                f"2-D destination coordinates must be non-empty and match shape, "
                f"got {lats.shape} and {lons.shape}"
            )
        lat2d, lon2d = lats, lons
    else:
        raise ScatteredOperatorError(
            f"dst_lats_deg and dst_lons_deg must both be 1-D or both be 2-D, "
            f"got ndim {lats.ndim} and {lons.ndim}"
        )

    if not (np.all(np.isfinite(lat2d)) and np.all(np.isfinite(lon2d))):
        raise ScatteredOperatorError("destination grid coordinates must be finite")
    _validate_lat_bounds(lat2d, "dst_lats_deg")
    return lat2d, lon2d, (int(lat2d.shape[0]), int(lat2d.shape[1]))


def _filter_valid_observations(
    obs_values: ArrayLike,
    obs_lats_deg: ArrayLike,
    obs_lons_deg: ArrayLike,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Validate observation arrays and drop non-finite entries.

    Returns:
        Tuple ``(valid_vals, valid_lats, valid_lons, dropped_count)``.

    Raises:
        ScatteredOperatorError: If arrays are empty, length-mismatched, out of
            latitude bounds, or contain zero finite observations.
    """
    vals = _as_1d_float64(obs_values, "obs_values")
    lats = _as_1d_float64(obs_lats_deg, "obs_lats_deg")
    lons = _as_1d_float64(obs_lons_deg, "obs_lons_deg")

    if not (vals.size == lats.size == lons.size):
        raise ScatteredOperatorError(
            f"observation arrays must have equal length, got "
            f"values={vals.size}, lats={lats.size}, lons={lons.size}"
        )
    if vals.size == 0:
        raise ScatteredOperatorError("observation arrays must be non-empty")

    _validate_lat_bounds(lats, "obs_lats_deg")
    valid = np.isfinite(vals) & np.isfinite(lats) & np.isfinite(lons)
    dropped = int(vals.size - int(np.sum(valid)))
    if not np.any(valid):
        raise ScatteredOperatorError("no valid finite observations remain after NaN filtering")
    return vals[valid], lats[valid], lons[valid], dropped


def _pairwise_haversine_km(
    lats1_deg: np.ndarray,
    lons1_deg: np.ndarray,
    lats2_deg: np.ndarray,
    lons2_deg: np.ndarray,
) -> np.ndarray:
    """Compute pairwise spherical great-circle distances in kilometres.

    Args:
        lats1_deg: 1-D array of shape ``(N,)`` in degrees.
        lons1_deg: 1-D array of shape ``(N,)`` in degrees.
        lats2_deg: 1-D array of shape ``(M,)`` in degrees.
        lons2_deg: 1-D array of shape ``(M,)`` in degrees.

    Returns:
        2-D ``float64`` distance matrix of shape ``(N, M)`` in kilometres
        (antimeridian-safe).
    """
    lat1 = np.deg2rad(lats1_deg)[:, None]
    lon1 = np.deg2rad(lons1_deg)[:, None]
    lat2 = np.deg2rad(lats2_deg)[None, :]
    lon2 = np.deg2rad(lons2_deg)[None, :]
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    half = np.sin(0.5 * dlat) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(0.5 * dlon) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(half, 0.0, 1.0)))


def _pairwise_chordal_km(
    lats1_deg: np.ndarray,
    lons1_deg: np.ndarray,
    lats2_deg: np.ndarray,
    lons2_deg: np.ndarray,
) -> np.ndarray:
    """Compute pairwise 3-D Euclidean chordal distances on the sphere in km.

    Chordal distance embeds strictly in :math:`\\mathbb{R}^3`, guaranteeing
    positive-definite spherical and exponential covariance matrices globally
    while remaining antimeridian- and pole-safe.
    """
    lat1 = np.deg2rad(lats1_deg)
    lon1 = np.deg2rad(lons1_deg)
    lat2 = np.deg2rad(lats2_deg)
    lon2 = np.deg2rad(lons2_deg)

    xyz1 = np.column_stack(
        (np.cos(lat1) * np.cos(lon1), np.cos(lat1) * np.sin(lon1), np.sin(lat1))
    )
    xyz2 = np.column_stack(
        (np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2), np.sin(lat2))
    )
    diff = xyz1[:, None, :] - xyz2[None, :, :]
    return EARTH_RADIUS_KM * np.linalg.norm(diff, axis=-1)


def _local_tangent_xy_km(
    obs_lats_deg: np.ndarray,
    obs_lons_deg: np.ndarray,
    dst_lats_deg: np.ndarray,
    dst_lons_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project observation and target coordinates to a local tangent plane (km).

    Uses a circular mean reference longitude so antimeridian-crossing domains
    do not suffer 360-degree discontinuities.

    Returns:
        Tuple ``(obs_xy, dst_xy)`` with shapes ``(N, 2)`` and ``(M, 2)`` in km.
    """
    ref_lat_deg = float(np.mean(obs_lats_deg))
    lon_rad = np.deg2rad(obs_lons_deg)
    ref_lon_deg = float(np.rad2deg(np.arctan2(np.mean(np.sin(lon_rad)), np.mean(np.cos(lon_rad)))))
    cos_ref = max(float(np.cos(np.deg2rad(ref_lat_deg))), 1e-6)
    km_per_deg = EARTH_RADIUS_KM * (np.pi / 180.0)

    def _project(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        dlon = ((lons - ref_lon_deg + 180.0) % 360.0) - 180.0
        x_km = dlon * km_per_deg * cos_ref
        y_km = (lats - ref_lat_deg) * km_per_deg
        return np.column_stack((x_km, y_km))

    return _project(obs_lats_deg, obs_lons_deg), _project(dst_lats_deg, dst_lons_deg)


def _outside_convex_hull_mask(obs_xy: np.ndarray, dst_xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Return boolean mask of target points outside the observation convex hull.

    If fewer than 3 non-collinear observation sites exist, points not coinciding
    with an observation site are flagged as outside the hull.
    """
    unique_obs = np.unique(np.round(obs_xy, decimals=9), axis=0)
    if unique_obs.shape[0] < 3:
        dist = np.linalg.norm(dst_xy[:, None, :] - unique_obs[None, :, :], axis=-1)
        outside = np.min(dist, axis=1) > _EXACT_SITE_TOL_KM
    else:
        try:
            tri = Delaunay(unique_obs)
            outside = tri.find_simplex(dst_xy) < 0
        except QhullError:
            dist = np.linalg.norm(dst_xy[:, None, :] - unique_obs[None, :, :], axis=-1)
            outside = np.min(dist, axis=1) > _EXACT_SITE_TOL_KM

    frac = float(np.mean(outside)) if outside.size > 0 else 0.0
    return outside, frac


# ---------------------------------------------------------------------------
# Grid -> PointList extraction
# ---------------------------------------------------------------------------


def _validate_monotonic_axis(axis: np.ndarray, name: str) -> tuple[np.ndarray, bool]:
    """Validate strictly monotonic 1-D axis and return ascending copy + flip flag."""
    if axis.size < 1:
        raise ScatteredOperatorError(f"{name} must be non-empty")
    if not np.all(np.isfinite(axis)):
        raise ScatteredOperatorError(f"{name} must contain only finite values")
    if axis.size == 1:
        return axis, False
    diffs = np.diff(axis)
    if np.all(diffs > 0.0):
        return axis, False
    if np.all(diffs < 0.0):
        return axis[::-1], True
    raise ScatteredOperatorError(f"{name} must be strictly monotonic")


def extract_grid_to_pointlist(
    grid_values: ArrayLike,
    grid_lats_deg: ArrayLike,
    grid_lons_deg: ArrayLike,
    point_lats_deg: ArrayLike,
    point_lons_deg: ArrayLike,
    method: ExtractMethod = "bilinear",
) -> np.ndarray:
    """Extract station, buoy, or flight-track values from a rectilinear grid.

    Args:
        grid_values: 2-D source field of shape ``(n_lat, n_lon)``.
        grid_lats_deg: Strictly monotonic 1-D latitude axis in degrees (length
            ``n_lat``; ascending or descending).
        grid_lons_deg: Strictly monotonic 1-D longitude axis in degrees (length
            ``n_lon``; ascending or descending).
        point_lats_deg: 1-D target point latitudes in degrees.
        point_lons_deg: 1-D target point longitudes in degrees (same length as
            ``point_lats_deg``).
        method: Extraction kernel, either ``"bilinear"`` or ``"nearest"``.

    Returns:
        1-D ``float64`` array of extracted values with length ``len(point_lats_deg)``.
        Points outside the source grid bounding box, points with non-finite
        coordinates, or points touching ``NaN`` grid cells with non-zero weight
        are returned as ``np.nan``.

    Raises:
        ScatteredOperatorError: If ``method`` is invalid, grid axes are not
            strictly monotonic, or input array shapes are incompatible.
    """
    t0 = perf_counter()
    if method not in EXTRACT_METHODS:
        raise ScatteredOperatorError(
            f"unsupported extraction method {method!r}; expected one of {EXTRACT_METHODS}"
        )

    grid = np.asarray(grid_values, dtype=np.float64)
    if grid.ndim != 2:
        raise ScatteredOperatorError(f"grid_values must be 2-D, got shape {grid.shape}")

    glats = _as_1d_float64(grid_lats_deg, "grid_lats_deg")
    glons = _as_1d_float64(grid_lons_deg, "grid_lons_deg")
    if grid.shape != (glats.size, glons.size):
        raise ScatteredOperatorError(
            f"grid_values shape {grid.shape} does not match "
            f"(len(grid_lats_deg), len(grid_lons_deg))=({glats.size}, {glons.size})"
        )

    _validate_lat_bounds(glats, "grid_lats_deg")
    glats, flip_lat = _validate_monotonic_axis(glats, "grid_lats_deg")
    glons, flip_lon = _validate_monotonic_axis(glons, "grid_lons_deg")
    if flip_lat:
        grid = grid[::-1, :]
    if flip_lon:
        grid = grid[:, ::-1]

    plats = _as_1d_float64(point_lats_deg, "point_lats_deg")
    plons = _as_1d_float64(point_lons_deg, "point_lons_deg")
    if plats.size != plons.size:
        raise ScatteredOperatorError(
            f"point_lats_deg and point_lons_deg must have equal length, "
            f"got {plats.size} and {plons.size}"
        )
    _validate_lat_bounds(plats, "point_lats_deg")

    out = np.full(plats.size, np.nan, dtype=np.float64)
    if plats.size == 0:
        return out

    in_domain = (
        np.isfinite(plats)
        & np.isfinite(plons)
        & (plats >= glats[0])
        & (plats <= glats[-1])
        & (plons >= glons[0])
        & (plons <= glons[-1])
    )
    if not np.any(in_domain):
        return out

    vp_lat = plats[in_domain]
    vp_lon = plons[in_domain]

    if method == "nearest" or glats.size == 1 or glons.size == 1:
        idx_lat = _nearest_index(glats, vp_lat)
        idx_lon = _nearest_index(glons, vp_lon)
        out[in_domain] = grid[idx_lat, idx_lon]
    else:
        i1 = np.clip(np.searchsorted(glats, vp_lat, side="right"), 1, glats.size - 1)
        i0 = i1 - 1
        j1 = np.clip(np.searchsorted(glons, vp_lon, side="right"), 1, glons.size - 1)
        j0 = j1 - 1

        wy = (vp_lat - glats[i0]) / (glats[i1] - glats[i0])
        wx = (vp_lon - glons[j0]) / (glons[j1] - glons[j0])

        w00 = (1.0 - wy) * (1.0 - wx)
        w01 = (1.0 - wy) * wx
        w10 = wy * (1.0 - wx)
        w11 = wy * wx

        v00 = grid[i0, j0]
        v01 = grid[i0, j1]
        v10 = grid[i1, j0]
        v11 = grid[i1, j1]

        # Avoid 0.0 * NaN = NaN on exact grid lines/nodes where a corner weight is 0
        nan_contrib = (
            ((w00 > 0.0) & ~np.isfinite(v00))
            | ((w01 > 0.0) & ~np.isfinite(v01))
            | ((w10 > 0.0) & ~np.isfinite(v10))
            | ((w11 > 0.0) & ~np.isfinite(v11))
        )
        interp = (
            np.where(w00 > 0.0, w00 * v00, 0.0)
            + np.where(w01 > 0.0, w01 * v01, 0.0)
            + np.where(w10 > 0.0, w10 * v10, 0.0)
            + np.where(w11 > 0.0, w11 * v11, 0.0)
        )
        out[in_domain] = np.where(nan_contrib, np.nan, interp)

    elapsed_ms = (perf_counter() - t0) * 1000.0
    logger.info(
        "extract_grid_to_pointlist complete",
        extra={
            "event": "scattered.extract_grid_to_pointlist",
            "method": method,
            "point_count": int(plats.size),
            "in_domain_count": int(np.sum(in_domain)),
            "nan_count": int(np.sum(~np.isfinite(out))),
            "elapsed_ms": round(elapsed_ms, 3),
        },
    )
    return out


def _nearest_index(sorted_axis: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Return index of nearest element in strictly ascending ``sorted_axis``."""
    if sorted_axis.size == 1:
        return np.zeros(coords.shape, dtype=np.intp)
    hi = np.clip(np.searchsorted(sorted_axis, coords, side="left"), 1, sorted_axis.size - 1)
    lo = hi - 1
    choose_hi = np.abs(coords - sorted_axis[hi]) < np.abs(coords - sorted_axis[lo])
    return np.where(choose_hi, hi, lo)


# ---------------------------------------------------------------------------
# PointList -> Grid objective analysis solvers (SRP)
# ---------------------------------------------------------------------------


def _solve_idw(
    obs_vals: np.ndarray,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    dst_lats_flat: np.ndarray,
    dst_lons_flat: np.ndarray,
    *,
    p: float = 2.0,
    radius_km: float | None = None,
    k_neighbors: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Vectorized Inverse-Distance Weighting (IDW) solver with bullseye diagnostics."""
    if p <= 0.0 or not np.isfinite(p):
        raise ScatteredOperatorError(f"IDW power p must be positive and finite, got {p}")
    if radius_km is not None and (radius_km <= 0.0 or not np.isfinite(radius_km)):
        raise ScatteredOperatorError(f"radius_km must be positive and finite, got {radius_km}")
    if k_neighbors is not None and k_neighbors < 1:
        raise ScatteredOperatorError(f"k_neighbors must be >= 1, got {k_neighbors}")

    dist = _pairwise_haversine_km(dst_lats_flat, dst_lons_flat, obs_lats, obs_lons)
    mask = np.ones_like(dist, dtype=bool)
    if radius_km is not None:
        mask &= dist <= radius_km

    if k_neighbors is not None and k_neighbors < obs_vals.size:
        masked_dist = np.where(mask, dist, np.inf)
        order = np.argsort(masked_dist, axis=1)
        keep_mask = np.zeros_like(mask, dtype=bool)
        row_idx = np.arange(dist.shape[0])[:, None]
        keep_mask[row_idx, order[:, :k_neighbors]] = True
        mask &= keep_mask

    exact = mask & (dist <= _EXACT_SITE_TOL_KM)
    has_exact = np.any(exact, axis=1)

    safe_dist = np.where(mask & ~exact, dist, np.inf)
    weights = np.where(np.isfinite(safe_dist), np.power(safe_dist, -p), 0.0)
    weight_sum = np.sum(weights, axis=1)

    pred = np.full(dst_lats_flat.size, np.nan, dtype=np.float64)
    normal_rows = (~has_exact) & (weight_sum > 0.0)
    if np.any(normal_rows):
        norm_w = weights[normal_rows] / weight_sum[normal_rows, None]
        pred[normal_rows] = norm_w @ obs_vals
        max_w_normal = np.max(norm_w, axis=1)
    else:
        max_w_normal = np.empty(0, dtype=np.float64)

    if np.any(has_exact):
        exact_counts = np.sum(exact[has_exact], axis=1)
        exact_sums = exact[has_exact].astype(np.float64) @ obs_vals
        pred[has_exact] = exact_sums / exact_counts

    # Bullseye diagnostic on non-exact interpolated cells
    valid_cells = normal_rows | has_exact
    max_weights = np.zeros(int(np.sum(valid_cells)), dtype=np.float64)
    if max_weights.size > 0:
        # Exact hits have weight 1.0 on their co-located site(s)
        exact_max = 1.0 / np.sum(exact[has_exact], axis=1) if np.any(has_exact) else np.empty(0)
        all_max = np.concatenate((max_w_normal, exact_max))
        bullseye_ratio = float(np.mean(all_max > _BULLSEYE_WEIGHT_THRESHOLD))
        mean_max_weight = float(np.mean(all_max))
    else:
        bullseye_ratio = 0.0
        mean_max_weight = 0.0

    diagnostics: dict[str, Any] = {
        "p": float(p),
        "radius_km": float(radius_km) if radius_km is not None else None,
        "k_neighbors": int(k_neighbors) if k_neighbors is not None else None,
        "bullseye_ratio": round(bullseye_ratio, 6),
        "mean_max_weight": round(mean_max_weight, 6),
    }
    return pred, diagnostics


def _cressman_weights(dist_km: np.ndarray, radius_km: float) -> np.ndarray:
    """Compute Cressman distance weights ``max(0, (R^2 - d^2) / (R^2 + d^2))``."""
    r2 = radius_km * radius_km
    d2 = dist_km * dist_km
    return np.where(d2 < r2, (r2 - d2) / (r2 + d2), 0.0)


def _solve_cressman(
    obs_vals: np.ndarray,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    dst_lats_flat: np.ndarray,
    dst_lons_flat: np.ndarray,
    *,
    radii_km: Sequence[float] = (500.0, 250.0, 125.0),
    background: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Multi-pass Cressman (1959) successive-correction objective analysis."""
    radii = [float(r) for r in radii_km]
    if not radii or any(r <= 0.0 or not np.isfinite(r) for r in radii):
        raise ScatteredOperatorError(
            f"radii_km must be a non-empty sequence of positive finite numbers, got {radii_km!r}"
        )

    bg_value = float(np.mean(obs_vals)) if background is None else float(background)
    if not np.isfinite(bg_value):
        raise ScatteredOperatorError(f"background must be finite, got {bg_value}")

    d_grid_obs = _pairwise_haversine_km(dst_lats_flat, dst_lons_flat, obs_lats, obs_lons)
    d_obs_obs = _pairwise_haversine_km(obs_lats, obs_lons, obs_lats, obs_lons)

    grid_field = np.full(dst_lats_flat.size, bg_value, dtype=np.float64)
    obs_est = np.full(obs_vals.size, bg_value, dtype=np.float64)

    for radius in radii:
        innovations = obs_vals - obs_est
        w_grid = _cressman_weights(d_grid_obs, radius)
        w_grid_sum = np.sum(w_grid, axis=1)
        has_w = w_grid_sum > 0.0
        if np.any(has_w):
            grid_field[has_w] += (w_grid[has_w] @ innovations) / w_grid_sum[has_w]

        w_obs = _cressman_weights(d_obs_obs, radius)
        w_obs_sum = np.sum(w_obs, axis=1)
        obs_est += (w_obs @ innovations) / np.where(w_obs_sum > 0.0, w_obs_sum, 1.0)

    diagnostics: dict[str, Any] = {
        "passes": len(radii),
        "radii_km": radii,
        "background": bg_value,
    }
    return grid_field, diagnostics


def _stable_gaussian_weights(dist_km: np.ndarray, kappa_km2: float) -> np.ndarray:
    """Compute row-normalized Gaussian weights ``exp(-d^2 / kappa)`` without underflow."""
    neg_arg = -(dist_km * dist_km) / kappa_km2
    row_max = np.max(neg_arg, axis=1, keepdims=True)
    shifted = np.exp(neg_arg - row_max)
    return shifted / np.sum(shifted, axis=1, keepdims=True)


def _solve_barnes(
    obs_vals: np.ndarray,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    dst_lats_flat: np.ndarray,
    dst_lons_flat: np.ndarray,
    *,
    kappa_km2: float = 50_000.0,
    gamma: float = 0.3,
    n_passes: int = 2,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Multi-pass Barnes (1964, 1973) Gaussian objective analysis."""
    if kappa_km2 <= 0.0 or not np.isfinite(kappa_km2):
        raise ScatteredOperatorError(f"kappa_km2 must be positive and finite, got {kappa_km2}")
    if not (0.0 < gamma <= 1.0) or not np.isfinite(gamma):
        raise ScatteredOperatorError(f"gamma must lie in (0, 1], got {gamma}")
    if n_passes < 1:
        raise ScatteredOperatorError(f"n_passes must be >= 1, got {n_passes}")

    d_grid_obs = _pairwise_haversine_km(dst_lats_flat, dst_lons_flat, obs_lats, obs_lons)
    d_obs_obs = _pairwise_haversine_km(obs_lats, obs_lons, obs_lats, obs_lons)

    # Pass 1: initial Gaussian-weighted estimate
    w_grid = _stable_gaussian_weights(d_grid_obs, kappa_km2)
    w_obs = _stable_gaussian_weights(d_obs_obs, kappa_km2)
    grid_field = w_grid @ obs_vals
    obs_est = w_obs @ obs_vals

    # Convergence passes 2..n_passes with scale kappa_k = gamma^(k-1) * kappa_km2
    kappa_k = kappa_km2
    for _ in range(1, n_passes):
        kappa_k *= gamma
        innovations = obs_vals - obs_est
        w_grid_k = _stable_gaussian_weights(d_grid_obs, kappa_k)
        w_obs_k = _stable_gaussian_weights(d_obs_obs, kappa_k)
        grid_field = grid_field + (w_grid_k @ innovations)
        obs_est = obs_est + (w_obs_k @ innovations)

    diagnostics: dict[str, Any] = {
        "kappa_km2": float(kappa_km2),
        "gamma": float(gamma),
        "n_passes": int(n_passes),
    }
    return grid_field, diagnostics


def _evaluate_covariance(
    dist_km: np.ndarray,
    *,
    variogram_model: VariogramModel,
    sill: float,
    range_km: float,
    nugget: float,
) -> np.ndarray:
    """Evaluate isotropic covariance ``C(h) = (nugget + sill) - gamma(h)``."""
    total_sill = nugget + sill
    if variogram_model == "spherical":
        ratio = np.minimum(dist_km / range_km, 1.0)
        gamma_struct = sill * (1.5 * ratio - 0.5 * (ratio**3))
    else:
        # Effective range: 95% of sill reached at h = range_km
        gamma_struct = sill * (1.0 - np.exp(-3.0 * dist_km / range_km))

    gamma = np.where(dist_km <= _EXACT_SITE_TOL_KM, 0.0, nugget + gamma_struct)
    return total_sill - gamma


def _solve_ordinary_kriging(
    obs_vals: np.ndarray,
    obs_lats: np.ndarray,
    obs_lons: np.ndarray,
    dst_lats_flat: np.ndarray,
    dst_lons_flat: np.ndarray,
    *,
    variogram_model: VariogramModel = "spherical",
    sill: float | None = None,
    range_km: float | None = None,
    nugget: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Ordinary Kriging BLUE solver returning predictions and native kriging variance."""
    if variogram_model not in VARIOGRAM_MODELS:
        raise ScatteredOperatorError(
            f"unsupported variogram_model {variogram_model!r}; expected one of {VARIOGRAM_MODELS}"
        )
    if nugget < 0.0 or not np.isfinite(nugget):
        raise ScatteredOperatorError(f"nugget must be >= 0 and finite, got {nugget}")

    d_obs_obs = _pairwise_chordal_km(obs_lats, obs_lons, obs_lats, obs_lons)
    d_obs_dst = _pairwise_chordal_km(obs_lats, obs_lons, dst_lats_flat, dst_lons_flat)

    if sill is None:
        obs_var = float(np.var(obs_vals))
        resolved_sill = obs_var if obs_var > 1e-12 else 1.0
    else:
        resolved_sill = float(sill)
    if resolved_sill <= 0.0 or not np.isfinite(resolved_sill):
        raise ScatteredOperatorError(f"sill must be positive and finite, got {resolved_sill}")

    if range_km is None:
        max_sep = float(np.max(d_obs_obs)) if d_obs_obs.size > 0 else 100.0
        resolved_range = max(0.5 * max_sep, 1.0)
    else:
        resolved_range = float(range_km)
    if resolved_range <= 0.0 or not np.isfinite(resolved_range):
        raise ScatteredOperatorError(
            f"range_km must be positive and finite, got {resolved_range}"
        )

    n_obs = obs_vals.size
    n_dst = dst_lats_flat.size
    total_sill = nugget + resolved_sill

    cov_obs = _evaluate_covariance(
        d_obs_obs,
        variogram_model=variogram_model,
        sill=resolved_sill,
        range_km=resolved_range,
        nugget=nugget,
    )
    cov_dst = _evaluate_covariance(
        d_obs_dst,
        variogram_model=variogram_model,
        sill=resolved_sill,
        range_km=resolved_range,
        nugget=nugget,
    )

    # Assemble augmented Ordinary Kriging system:
    # [[C, 1], [1^T, 0]] @ [w; mu] = [c(x_0); 1]
    lhs = np.zeros((n_obs + 1, n_obs + 1), dtype=np.float64)
    lhs[:n_obs, :n_obs] = cov_obs
    lhs[:n_obs, n_obs] = 1.0
    lhs[n_obs, :n_obs] = 1.0

    rhs = np.empty((n_obs + 1, n_dst), dtype=np.float64)
    rhs[:n_obs, :] = cov_dst
    rhs[n_obs, :] = 1.0

    try:
        solution = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        solution, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)

    weights = solution[:n_obs, :]
    lagrange_mu = solution[n_obs, :]

    pred = weights.T @ obs_vals
    kriging_var = total_sill - np.sum(weights * cov_dst, axis=0) - lagrange_mu
    kriging_var = np.maximum(kriging_var, 0.0)

    diagnostics: dict[str, Any] = {
        "variogram_model": variogram_model,
        "sill": resolved_sill,
        "range_km": resolved_range,
        "nugget": float(nugget),
    }
    return pred, kriging_var, diagnostics


def _solve_rbf(
    obs_vals: np.ndarray,
    obs_xy: np.ndarray,
    dst_xy: np.ndarray,
    outside_hull_mask: np.ndarray,
    *,
    kernel: RbfKernel = "thin_plate_spline",
    smoothing: float = 0.0,
    epsilon: float | None = None,
    degree: int | None = None,
    mask_outside_hull: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Radial Basis Function solver using ``scipy.interpolate.RBFInterpolator``."""
    if kernel not in RBF_KERNELS:
        raise ScatteredOperatorError(
            f"unsupported RBF kernel {kernel!r}; expected one of {RBF_KERNELS}"
        )
    if smoothing < 0.0 or not np.isfinite(smoothing):
        raise ScatteredOperatorError(f"smoothing must be >= 0 and finite, got {smoothing}")

    resolved_epsilon: float | None
    if epsilon is not None:
        if epsilon <= 0.0 or not np.isfinite(epsilon):
            raise ScatteredOperatorError(f"epsilon must be positive and finite, got {epsilon}")
        resolved_epsilon = float(epsilon)
    elif kernel in ("multiquadric", "gaussian"):
        # Automatic scale-aware shape parameter (1 / median pairwise separation)
        if obs_xy.shape[0] > 1:
            pdist = np.linalg.norm(obs_xy[:, None, :] - obs_xy[None, :, :], axis=-1)
            pos = pdist[pdist > _EXACT_SITE_TOL_KM]
            median_sep = float(np.median(pos)) if pos.size > 0 else 1.0
        else:
            median_sep = 1.0
        resolved_epsilon = 1.0 / max(median_sep, 1e-6)
    else:
        resolved_epsilon = None

    rbf_kwargs: dict[str, Any] = {
        "kernel": kernel,
        "smoothing": float(smoothing),
    }
    if resolved_epsilon is not None:
        rbf_kwargs["epsilon"] = resolved_epsilon
    if degree is not None:
        rbf_kwargs["degree"] = int(degree)

    try:
        interpolator = RBFInterpolator(obs_xy, obs_vals, **rbf_kwargs)
        pred = np.asarray(interpolator(dst_xy), dtype=np.float64)
    except (ValueError, np.linalg.LinAlgError) as err:
        raise ScatteredOperatorError(f"RBF interpolation failed: {err}") from err

    extrapolated_count = int(np.sum(outside_hull_mask))
    if mask_outside_hull and extrapolated_count > 0:
        pred = np.where(outside_hull_mask, np.nan, pred)

    diagnostics: dict[str, Any] = {
        "kernel": kernel,
        "smoothing": float(smoothing),
        "epsilon": resolved_epsilon,
        "mask_outside_hull": bool(mask_outside_hull),
        "extrapolated_count": extrapolated_count,
    }
    return pred, diagnostics


# ---------------------------------------------------------------------------
# Public PointList -> Grid entrypoint
# ---------------------------------------------------------------------------


def pointlist_to_grid(
    obs_values: ArrayLike,
    obs_lats_deg: ArrayLike,
    obs_lons_deg: ArrayLike,
    dst_lats_deg: ArrayLike,
    dst_lons_deg: ArrayLike,
    method: ObjectiveAnalysisMethod = "idw",
    **kwargs: Any,
) -> ScatteredRemapResult:
    """Interpolate irregular PointList observations onto a destination grid.

    Args:
        obs_values: 1-D observation values (non-finite entries are filtered out).
        obs_lats_deg: 1-D observation latitudes in degrees ``[-90, 90]``.
        obs_lons_deg: 1-D observation longitudes in degrees.
        dst_lats_deg: 1-D destination latitude axis ``(ny,)`` or 2-D mesh ``(ny, nx)``.
        dst_lons_deg: 1-D destination longitude axis ``(nx,)`` or 2-D mesh ``(ny, nx)``.
        method: Objective analysis estimator: ``"idw"``, ``"cressman"``,
            ``"barnes"``, ``"ordinary_kriging"``, or ``"rbf"``.
        **kwargs: Method-specific hyperparameters forwarded to the selected solver:
            - ``idw``: ``p=2.0``, ``radius_km=None``, ``k_neighbors=None``.
            - ``cressman``: ``radii_km=(500.0, 250.0, 125.0)``, ``background=None``.
            - ``barnes``: ``kappa_km2=50_000.0``, ``gamma=0.3``, ``n_passes=2``.
            - ``ordinary_kriging``: ``variogram_model="spherical"``, ``sill=None``,
              ``range_km=None``, ``nugget=0.0``.
            - ``rbf``: ``kernel="thin_plate_spline"``, ``smoothing=0.0``,
              ``epsilon=None``, ``degree=None``, ``mask_outside_hull=False``.

    Returns:
        :class:`ScatteredRemapResult` containing gridded ``values``, optional
        ``kriging_variance`` (populated for ``ordinary_kriging``),
        ``outside_hull_frac``, ``nan_count``, and structured ``diagnostics``.

    Raises:
        ScatteredOperatorError: If ``method`` is unsupported, observations are
            empty or all non-finite, coordinates are invalid, or method
            hyperparameters fail validation.
    """
    t0 = perf_counter()
    if method not in OBJECTIVE_ANALYSIS_METHODS:
        raise ScatteredOperatorError(
            f"unsupported objective analysis method {method!r}; "
            f"expected one of {OBJECTIVE_ANALYSIS_METHODS}"
        )

    vals, lats, lons, dropped_count = _filter_valid_observations(
        obs_values, obs_lats_deg, obs_lons_deg
    )
    dst_lat_2d, dst_lon_2d, target_shape = _prepare_dst_mesh(dst_lats_deg, dst_lons_deg)
    dst_lats_flat = dst_lat_2d.ravel()
    dst_lons_flat = dst_lon_2d.ravel()

    obs_xy, dst_xy = _local_tangent_xy_km(lats, lons, dst_lats_flat, dst_lons_flat)
    outside_mask, outside_hull_frac = _outside_convex_hull_mask(obs_xy, dst_xy)

    kriging_var_2d: np.ndarray | None = None
    try:
        if method == "idw":
            pred_flat, method_diag = _solve_idw(
                vals, lats, lons, dst_lats_flat, dst_lons_flat, **kwargs
            )
        elif method == "cressman":
            pred_flat, method_diag = _solve_cressman(
                vals, lats, lons, dst_lats_flat, dst_lons_flat, **kwargs
            )
        elif method == "barnes":
            pred_flat, method_diag = _solve_barnes(
                vals, lats, lons, dst_lats_flat, dst_lons_flat, **kwargs
            )
        elif method == "ordinary_kriging":
            pred_flat, kv_flat, method_diag = _solve_ordinary_kriging(
                vals, lats, lons, dst_lats_flat, dst_lons_flat, **kwargs
            )
            kriging_var_2d = kv_flat.reshape(target_shape)
        else:
            pred_flat, method_diag = _solve_rbf(
                vals, obs_xy, dst_xy, outside_mask, **kwargs
            )
    except TypeError as err:
        raise ScatteredOperatorError(
            f"invalid keyword argument for method {method!r}: {err}"
        ) from err

    values_2d = pred_flat.reshape(target_shape)
    nan_count = int(np.sum(~np.isfinite(values_2d)))
    elapsed_ms = (perf_counter() - t0) * 1000.0

    diagnostics: dict[str, Any] = {
        **method_diag,
        "valid_obs_count": int(vals.size),
        "dropped_obs_count": dropped_count,
        "target_shape": list(target_shape),
        "elapsed_ms": round(elapsed_ms, 3),
    }

    logger.info(
        "pointlist_to_grid complete",
        extra={
            "event": "scattered.pointlist_to_grid",
            "method": method,
            "valid_obs_count": int(vals.size),
            "dropped_obs_count": dropped_count,
            "outside_hull_frac": round(outside_hull_frac, 6),
            "nan_count": nan_count,
            "has_kriging_variance": kriging_var_2d is not None,
            "elapsed_ms": round(elapsed_ms, 3),
        },
    )

    return ScatteredRemapResult(
        values=values_2d,
        method=method,
        kriging_variance=kriging_var_2d,
        outside_hull_frac=outside_hull_frac,
        nan_count=nan_count,
        diagnostics=diagnostics,
    )
