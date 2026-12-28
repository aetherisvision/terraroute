"""Earth-relative vector wind rotation (``uvRelativeToGrid = 1``) and tangent transport.

Meteorological projected grids such as NOAA HRRR (3 km LCC) and NCEP Stage IV
(Polar Stereographic) store horizontal wind components ``(u_grid, v_grid)``
aligned with local projected ``(x, y)`` axes rather than true Earth East/North
(GRIB2 flag ``uvRelativeToGrid = 1``). Averaging or interpolating unrotated
grid-relative components across curved meridians injects directional errors up
to tens of degrees and corrupts divergence and vorticity.

This module implements:
1. Exact meridian-convergence rotation between grid-relative ``(u_grid, v_grid)``
   and Earth-relative ``(u_east, v_north)``.
2. Singularity-free 3-D Cartesian tangent-plane transport across projected and
   geographic grids via ESMF/xESMF scalar weights.
3. Deterministic refusal (``UnrotatedVectorError``) of unrotated scalar
   averaging whenever ``uvRelativeToGrid = 1`` or ``frame == 'grid_relative'``.
4. Analytic pure-zonal and Williamson et al. (1992) solid-body rotation field
   generators for verification without live GRIB2 I/O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from terraroute.study.operators.geographic import ExtendedMethod, GeoGrid, MaskPolicy
from terraroute.study.operators.projected import GridLike, ProjectedGrid, regrid_projected_timed

VectorFrame = Literal["earth_relative", "grid_relative"]
VectorTransport = Literal["cartesian_3d", "earth_components"]


class UnrotatedVectorError(ValueError):
    """Raised when unrotated scalar averaging of grid-relative vector winds is attempted."""


@dataclass(frozen=True)
class VectorField:
    """A 2-D horizontal vector field bound to a grid with explicit frame metadata."""

    u: np.ndarray
    v: np.ndarray
    grid: GridLike
    frame: VectorFrame = "earth_relative"
    uv_relative_to_grid: bool = False

    def __post_init__(self) -> None:
        u_arr = np.asarray(self.u, dtype=float)
        v_arr = np.asarray(self.v, dtype=float)
        if u_arr.shape != self.grid.shape or v_arr.shape != self.grid.shape:
            raise ValueError(
                f"vector components have shapes {u_arr.shape} and {v_arr.shape}; "
                f"grid shape is {self.grid.shape}"
            )
        if self.frame not in ("earth_relative", "grid_relative"):
            raise ValueError(
                f"unknown vector frame {self.frame!r}; "
                "expected 'earth_relative' or 'grid_relative'"
            )
        if self.uv_relative_to_grid and self.frame == "earth_relative":
            raise UnrotatedVectorError(
                "contradictory vector metadata: uv_relative_to_grid=True (GRIB2 "
                "uvRelativeToGrid=1) cannot be declared frame='earth_relative' "
                "without rotating to Earth-relative coordinates first"
            )
        object.__setattr__(self, "u", u_arr)
        object.__setattr__(self, "v", v_arr)


@dataclass(frozen=True)
class VectorRegridResult:
    """Result and timing of a frame-aware vector regridding operation."""

    u: np.ndarray
    v: np.ndarray
    frame: VectorFrame
    build_s: float
    apply_s: float
    cached: bool
    transport: VectorTransport


def _wrap_delta_lon_deg(delta_lon_deg: np.ndarray) -> np.ndarray:
    """Wrap longitude difference into ``(-180, 180]`` degrees."""
    return (np.asarray(delta_lon_deg, dtype=float) + 180.0) % 360.0 - 180.0


def lcc_meridian_convergence_deg(
    lon_deg: np.ndarray | float,
    *,
    lon_0_deg: float,
    lat_1_deg: float,
    lat_2_deg: float | None = None,
) -> np.ndarray:
    """Analytic Lambert Conformal Conic meridian convergence angle in degrees.

    Returns ``theta = n * wrap(lon - lon_0)`` where ``n`` is the cone constant
    (``sin(lat_1)`` for a tangent cone ``lat_1 == lat_2``). Positive ``theta``
    means true East is rotated counterclockwise from grid ``+x`` (equivalently
    true North is rotated clockwise from grid ``+y``), matching
    ``pyproj.Proj.get_factors(...).meridian_convergence``.
    """
    lat2 = lat_1_deg if lat_2_deg is None else lat_2_deg
    phi1 = math.radians(lat_1_deg)
    phi2 = math.radians(lat2)
    if math.isclose(phi1, phi2, rel_tol=0.0, abs_tol=1e-12):
        cone = math.sin(phi1)
    else:
        num = math.log(math.cos(phi1) / math.cos(phi2))
        den = math.log(
            math.tan(0.25 * math.pi + 0.5 * phi2) / math.tan(0.25 * math.pi + 0.5 * phi1)
        )
        cone = num / den
    dlon = _wrap_delta_lon_deg(np.asarray(lon_deg, dtype=float) - lon_0_deg)
    return cone * dlon


def polar_stereographic_meridian_convergence_deg(
    lon_deg: np.ndarray | float,
    *,
    lon_0_deg: float,
    lat_0_deg: float = 90.0,
) -> np.ndarray:
    """Analytic Polar Stereographic meridian convergence angle in degrees.

    For North Polar Stereographic (``lat_0_deg > 0``), ``theta = wrap(lon - lon_0)``;
    for South Polar Stereographic (``lat_0_deg < 0``), ``theta = -wrap(lon - lon_0)``.
    """
    if lat_0_deg == 0.0:
        raise ValueError("polar stereographic lat_0_deg must be non-zero (+90 or -90)")
    hemi = 1.0 if lat_0_deg > 0.0 else -1.0
    dlon = _wrap_delta_lon_deg(np.asarray(lon_deg, dtype=float) - lon_0_deg)
    return hemi * dlon


def meridian_convergence_deg(grid: GridLike) -> np.ndarray:
    """2-D meridian convergence angle in degrees on ``grid`` (zero on ``GeoGrid``)."""
    if isinstance(grid, GeoGrid):
        return np.zeros(grid.shape, dtype=float)
    return grid.meridian_convergence_deg()


def grid_lon_lat_centers(grid: GridLike) -> tuple[np.ndarray, np.ndarray]:
    """2-D ``(lon_deg, lat_deg)`` cell-centre arrays of shape ``grid.shape``."""
    if isinstance(grid, GeoGrid):
        lon_2d, lat_2d = np.meshgrid(grid.lon_centers, grid.lat_centers)
        return lon_2d, lat_2d
    return grid.lon_lat_centers()


def rotate_grid_to_earth(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    convergence_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate grid-relative ``(u_grid, v_grid)`` to Earth-relative ``(u_east, v_north)``.

    With ``theta`` the meridian convergence angle in radians (CCW from grid
    ``+x`` to true East, matching ``pyproj``):
        ``u_east  =  u_grid * cos(theta) + v_grid * sin(theta)``
        ``v_north = -u_grid * sin(theta) + v_grid * cos(theta)``
    """
    u_g = np.asarray(u_grid, dtype=float)
    v_g = np.asarray(v_grid, dtype=float)
    if u_g.shape != v_g.shape:
        raise ValueError(f"u_grid shape {u_g.shape} != v_grid shape {v_g.shape}")
    theta = np.deg2rad(np.asarray(convergence_deg, dtype=float))
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    u_east = u_g * cos_t + v_g * sin_t
    v_north = -u_g * sin_t + v_g * cos_t
    return u_east, v_north


def rotate_earth_to_grid(
    u_east: np.ndarray,
    v_north: np.ndarray,
    convergence_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate Earth-relative ``(u_east, v_north)`` to grid-relative ``(u_grid, v_grid)``.

    Exact orthogonal inverse of :func:`rotate_grid_to_earth`:
        ``u_grid = u_east * cos(theta) - v_north * sin(theta)``
        ``v_grid = u_east * sin(theta) + v_north * cos(theta)``
    """
    u_e = np.asarray(u_east, dtype=float)
    v_n = np.asarray(v_north, dtype=float)
    if u_e.shape != v_n.shape:
        raise ValueError(f"u_east shape {u_e.shape} != v_north shape {v_n.shape}")
    theta = np.deg2rad(np.asarray(convergence_deg, dtype=float))
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    u_grid = u_e * cos_t - v_n * sin_t
    v_grid = u_e * sin_t + v_n * cos_t
    return u_grid, v_grid


def earth_to_cartesian_3d(
    u_east: np.ndarray,
    v_north: np.ndarray,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map Earth-relative tangent wind ``(u_east, v_north)`` to 3-D ECEF ``(vx, vy, vz)``."""
    u_e = np.asarray(u_east, dtype=float)
    v_n = np.asarray(v_north, dtype=float)
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    vx = -u_e * sin_lon - v_n * sin_lat * cos_lon
    vy = u_e * cos_lon - v_n * sin_lat * sin_lon
    vz = v_n * cos_lat
    return vx, vy, vz


def cartesian_3d_to_earth(
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3-D ECEF velocity ``(vx, vy, vz)`` onto local tangent ``(u_east, v_north)``."""
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    sin_lat, cos_lat = np.sin(lat), np.cos(lat)
    u_east = -vx * sin_lon + vy * cos_lon
    v_north = -vx * sin_lat * cos_lon - vy * sin_lat * sin_lon + vz * cos_lat
    return u_east, v_north


def refuse_unrotated_vector_average(
    *,
    uv_relative_to_grid: bool,
    frame: VectorFrame = "grid_relative",
    rotate: bool = False,
) -> None:
    """Deterministically refuse unrotated scalar averaging of grid-relative vector winds."""
    if frame not in ("earth_relative", "grid_relative"):
        raise ValueError(f"unknown vector frame {frame!r}")
    if uv_relative_to_grid and frame == "earth_relative":
        raise UnrotatedVectorError(
            "refusing unrotated vector operation: uv_relative_to_grid=True "
            "(GRIB2 uvRelativeToGrid=1) conflicts with frame='earth_relative'"
        )
    if (uv_relative_to_grid or frame == "grid_relative") and not rotate:
        raise UnrotatedVectorError(
            "refusing unrotated scalar averaging of grid-relative vector winds "
            "(uvRelativeToGrid=1); rotate to Earth-relative coordinates first"
        )


def scalar_average_vector(
    method: ExtendedMethod,
    u: np.ndarray,
    v: np.ndarray,
    source: GridLike,
    target: GridLike,
    *,
    source_frame: VectorFrame = "grid_relative",
    uv_relative_to_grid: bool | None = None,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Scalar-regrid vector components, deterministically refusing grid-relative winds.

    When ``uv_relative_to_grid`` is True (or inherited from a ``ProjectedGrid``
    with ``uv_relative_to_grid=True``) or ``source_frame == 'grid_relative'``,
    raises ``UnrotatedVectorError`` so callers can never silently average
    unrotated projected wind components.
    """
    uv_rel = (
        source.uv_relative_to_grid
        if uv_relative_to_grid is None and isinstance(source, ProjectedGrid)
        else bool(uv_relative_to_grid)
    )
    refuse_unrotated_vector_average(
        uv_relative_to_grid=uv_rel,
        frame=source_frame,
        rotate=False,
    )
    u_out = regrid_projected_timed(
        method,
        u,
        source,
        target,
        mask_policy=mask_policy,
        src_mask=src_mask,
        dst_mask=dst_mask,
    ).values
    v_out = regrid_projected_timed(
        method,
        v,
        source,
        target,
        mask_policy=mask_policy,
        src_mask=src_mask,
        dst_mask=dst_mask,
    ).values
    return u_out, v_out


def regrid_vector_timed(
    method: ExtendedMethod,
    u: np.ndarray,
    v: np.ndarray,
    source: GridLike,
    target: GridLike,
    *,
    source_frame: VectorFrame | None = None,
    target_frame: VectorFrame = "earth_relative",
    uv_relative_to_grid: bool | None = None,
    rotate: bool = True,
    transport: VectorTransport = "cartesian_3d",
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> VectorRegridResult:
    """Frame-aware vector wind regridding with meridian-convergence rotation.

    Parameters
    ----------
    method:
        Scalar ESMF operator applied to each transported component
        (``nearest``, ``bilinear``, ``patch``, ``bicubic``, ``conservative``).
    u, v:
        Horizontal wind components matching ``source.shape``.
    source, target:
        ``GeoGrid`` or ``ProjectedGrid`` instances.
    source_frame:
        ``'grid_relative'`` or ``'earth_relative'``. Defaults to
        ``'grid_relative'`` when ``uv_relative_to_grid`` is True, else
        ``'earth_relative'``.
    target_frame:
        Desired output frame (``'earth_relative'`` default, or ``'grid_relative'``).
    uv_relative_to_grid:
        GRIB2 ``uvRelativeToGrid`` flag (``True`` for ``1``, ``False`` for ``0``).
        Defaults to ``source.uv_relative_to_grid`` on ``ProjectedGrid``.
    rotate:
        Must be ``True`` whenever source vectors are grid-relative; passing
        ``rotate=False`` deterministically raises ``UnrotatedVectorError``.
    transport:
        ``'cartesian_3d'`` (default, singularity-free 3-D tangent transport) or
        ``'earth_components'`` (scalar remap of rotated ``(u_east, v_north)``).
    """
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    if u_arr.shape != source.shape or v_arr.shape != source.shape:
        raise ValueError(
            f"vector components have shapes {u_arr.shape} and {v_arr.shape}; "
            f"source grid is {source.shape}"
        )
    if target_frame not in ("earth_relative", "grid_relative"):
        raise ValueError(f"unknown target_frame {target_frame!r}")
    if transport not in ("cartesian_3d", "earth_components"):
        raise ValueError(f"unknown transport {transport!r}")

    if uv_relative_to_grid is None:
        uv_rel = isinstance(source, ProjectedGrid) and source.uv_relative_to_grid
    else:
        uv_rel = bool(uv_relative_to_grid)

    resolved_src_frame: VectorFrame = (
        ("grid_relative" if uv_rel else "earth_relative") if source_frame is None else source_frame
    )
    refuse_unrotated_vector_average(
        uv_relative_to_grid=uv_rel,
        frame=resolved_src_frame,
        rotate=rotate,
    )

    if resolved_src_frame == "grid_relative":
        conv_src = meridian_convergence_deg(source)
        u_earth, v_earth = rotate_grid_to_earth(u_arr, v_arr, conv_src)
    else:
        u_earth, v_earth = u_arr, v_arr

    if transport == "cartesian_3d":
        src_lon, src_lat = grid_lon_lat_centers(source)
        dst_lon, dst_lat = grid_lon_lat_centers(target)
        vx_s, vy_s, vz_s = earth_to_cartesian_3d(u_earth, v_earth, src_lon, src_lat)
        rx = regrid_projected_timed(
            method,
            vx_s,
            source,
            target,
            mask_policy=mask_policy,
            src_mask=src_mask,
            dst_mask=dst_mask,
        )
        ry = regrid_projected_timed(
            method,
            vy_s,
            source,
            target,
            mask_policy=mask_policy,
            src_mask=src_mask,
            dst_mask=dst_mask,
        )
        rz = regrid_projected_timed(
            method,
            vz_s,
            source,
            target,
            mask_policy=mask_policy,
            src_mask=src_mask,
            dst_mask=dst_mask,
        )
        u_dst_e, v_dst_n = cartesian_3d_to_earth(rx.values, ry.values, rz.values, dst_lon, dst_lat)
        build_s = rx.build_s + ry.build_s + rz.build_s
        apply_s = rx.apply_s + ry.apply_s + rz.apply_s
        cached = rx.cached
    else:
        ru = regrid_projected_timed(
            method,
            u_earth,
            source,
            target,
            mask_policy=mask_policy,
            src_mask=src_mask,
            dst_mask=dst_mask,
        )
        rv = regrid_projected_timed(
            method,
            v_earth,
            source,
            target,
            mask_policy=mask_policy,
            src_mask=src_mask,
            dst_mask=dst_mask,
        )
        u_dst_e, v_dst_n = ru.values, rv.values
        build_s = ru.build_s + rv.build_s
        apply_s = ru.apply_s + rv.apply_s
        cached = ru.cached

    if target_frame == "grid_relative":
        conv_dst = meridian_convergence_deg(target)
        u_out, v_out = rotate_earth_to_grid(u_dst_e, v_dst_n, conv_dst)
    else:
        u_out, v_out = u_dst_e, v_dst_n

    return VectorRegridResult(
        u=u_out,
        v=v_out,
        frame=target_frame,
        build_s=build_s,
        apply_s=apply_s,
        cached=cached,
        transport=transport,
    )


def regrid_vector(
    method: ExtendedMethod,
    u: np.ndarray,
    v: np.ndarray,
    source: GridLike,
    target: GridLike,
    *,
    source_frame: VectorFrame | None = None,
    target_frame: VectorFrame = "earth_relative",
    uv_relative_to_grid: bool | None = None,
    rotate: bool = True,
    transport: VectorTransport = "cartesian_3d",
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Regrid a horizontal vector wind field and return ``(u_target, v_target)``."""
    result = regrid_vector_timed(
        method,
        u,
        v,
        source,
        target,
        source_frame=source_frame,
        target_frame=target_frame,
        uv_relative_to_grid=uv_relative_to_grid,
        rotate=rotate,
        transport=transport,
        mask_policy=mask_policy,
        src_mask=src_mask,
        dst_mask=dst_mask,
    )
    return result.u, result.v


def synthetic_pure_zonal_wind(
    grid: GridLike,
    *,
    u0_ms: float = 15.0,
    frame: VectorFrame = "earth_relative",
) -> tuple[np.ndarray, np.ndarray]:
    """Pure zonal (due-East) wind ``(u_east = u0_ms, v_north = 0)`` in the requested frame."""
    u_east = np.full(grid.shape, float(u0_ms), dtype=float)
    v_north = np.zeros(grid.shape, dtype=float)
    if frame == "grid_relative":
        return rotate_earth_to_grid(u_east, v_north, meridian_convergence_deg(grid))
    if frame != "earth_relative":
        raise ValueError(f"unknown vector frame {frame!r}")
    return u_east, v_north


def synthetic_solid_body_wind(
    grid: GridLike,
    *,
    u0_ms: float = 20.0,
    alpha_deg: float = 0.0,
    frame: VectorFrame = "earth_relative",
) -> tuple[np.ndarray, np.ndarray]:
    """Williamson et al. (1992) solid-body rotation on the sphere with tilt ``alpha_deg``.

    In Earth-relative coordinates:
        ``u_east  =  u0 * (cos(lat) * cos(alpha) + sin(lat) * cos(lon) * sin(alpha))``
        ``v_north = -u0 * sin(lon) * sin(alpha)``
    This field is non-divergent everywhere (``div = 0``) and has analytic
    relative vorticity
    ``zeta = (2 * u0 / R) * (sin(lat) * cos(alpha) - cos(lat) * cos(lon) * sin(alpha))``.
    """
    lon_deg, lat_deg = grid_lon_lat_centers(grid)
    lon = np.deg2rad(lon_deg)
    lat = np.deg2rad(lat_deg)
    alpha = math.radians(alpha_deg)
    u_east = float(u0_ms) * (
        np.cos(lat) * math.cos(alpha) + np.sin(lat) * np.cos(lon) * math.sin(alpha)
    )
    v_north = -float(u0_ms) * np.sin(lon) * math.sin(alpha)
    if frame == "grid_relative":
        return rotate_earth_to_grid(u_east, v_north, meridian_convergence_deg(grid))
    if frame != "earth_relative":
        raise ValueError(f"unknown vector frame {frame!r}")
    return u_east, v_north
