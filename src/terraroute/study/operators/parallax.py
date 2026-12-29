"""Cloud-top parallax geolocation displacement helpers for oblique satellite viewing.

When a satellite observes an elevated cloud top at height ``z_ct`` above the
reference ellipsoid along an oblique viewing zenith angle (VZA), ellipsoid-level
navigation assigns the pixel to the apparent ground intercept farther from the
sub-satellite point than the true sub-cloud footprint.

This module implements exact 3-D ellipsoidal ray-to-expanded-ellipsoid
intersection on GRS80:

* ``compute_parallax_displacement`` — given apparent ``(lon_deg, lat_deg)`` and
  configurable ``cloud_top_height_m`` (scalar or array, metres), computes the
  true sub-cloud ``(true_lon_deg, true_lat_deg)``, local East/North shift
  components (metres), horizontal shift magnitude (metres, matching
  ``z_ct * tan(VZA)`` to first order), and occlusion-fold risk flags when
  steep cloud-top gradients cause adjacent lines of sight to cross.
* ``compute_geos_parallax`` — convenience entrypoint for a ``GeosGrid`` that
  propagates off-disk space pixels cleanly as ``NaN``.
* ``apply_parallax_shift_to_grid`` — regrids both the apparent (uncorrected)
  and parallax-corrected coordinates onto a target grid to quantify horizontal
  displacement sensitivity without requiring radiative transfer libraries.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from terraroute.study.operators.geographic import RegridResult
from terraroute.study.operators.geos import (
    GOES_19_EAST_LON_DEG,
    GOES_PERSPECTIVE_HEIGHT_M,
    GRS80_SEMI_MAJOR_M,
    GRS80_SEMI_MINOR_M,
    GeosGrid,
)
from terraroute.study.operators.projected import GridLike
from terraroute.study.operators.swath import (
    SwathMethod,
    _great_circle_km,
    _resample_curvilinear_pyresample,
    _wrap_lon_deg,
)


@dataclass(frozen=True)
class ParallaxDisplacement:
    """Horizontal cloud-top parallax displacement and occlusion-fold diagnostics.

    ``east_shift_m`` and ``north_shift_m`` measure the correction vector
    ``(true_sub_cloud - apparent_navigated)`` in metres (pointing toward the
    sub-satellite point). ``horizontal_shift_m`` is the non-negative geodesic
    displacement magnitude in metres.
    """

    apparent_lon_deg: np.ndarray
    apparent_lat_deg: np.ndarray
    true_lon_deg: np.ndarray
    true_lat_deg: np.ndarray
    east_shift_m: np.ndarray
    north_shift_m: np.ndarray
    horizontal_shift_m: np.ndarray
    viewing_zenith_deg: np.ndarray
    cloud_top_height_m: np.ndarray
    occlusion_fold_risk: np.ndarray
    occlusion_fold_fraction: float
    max_shift_m: float


def _geodetic_to_ecef(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    alt_m: np.ndarray | float,
    *,
    a: float = GRS80_SEMI_MAJOR_M,
    b: float = GRS80_SEMI_MINOR_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert geodetic ``(lon_deg, lat_deg, alt_m)`` to 3-D ECEF metres."""
    e2 = (a**2 - b**2) / (a**2)
    lon = np.deg2rad(lon_deg)
    lat = np.deg2rad(lat_deg)
    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    n_prime = a / np.sqrt(1.0 - e2 * sin_lat**2)
    x = (n_prime + alt_m) * cos_lat * np.cos(lon)
    y = (n_prime + alt_m) * cos_lat * np.sin(lon)
    z = (n_prime * (1.0 - e2) + alt_m) * sin_lat
    return x, y, z


def _ecef_to_geodetic_lonlat(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    a: float = GRS80_SEMI_MAJOR_M,
    b: float = GRS80_SEMI_MINOR_M,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 3-D ECEF metres to geodetic ``(lon_deg, lat_deg)`` via Bowring's formula."""
    e2 = (a**2 - b**2) / (a**2)
    ep2 = (a**2 - b**2) / (b**2)
    p = np.hypot(x, y)
    lon = np.arctan2(y, x)
    theta = np.arctan2(z * a, p * b)
    lat = np.arctan2(
        z + ep2 * b * np.sin(theta) ** 3,
        p - e2 * a * np.cos(theta) ** 3,
    )
    # One refinement step achieves < 1e-12 rad accuracy everywhere on GRS80.
    n_prime = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    lat = np.arctan2(z + e2 * n_prime * np.sin(lat), p)
    return _wrap_lon_deg(np.rad2deg(lon)), np.rad2deg(lat)


def _detect_occlusion_fold_risk(
    apparent_lon: np.ndarray,
    apparent_lat: np.ndarray,
    true_lon: np.ndarray,
    true_lat: np.ndarray,
    east_shift_m: np.ndarray,
    north_shift_m: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Flag 2-D pixels where adjacent parallax shift gradients exceed pixel spacing."""
    fold = np.zeros(apparent_lon.shape, dtype=bool)
    if apparent_lon.ndim != 2 or apparent_lon.shape[0] < 2 or apparent_lon.shape[1] < 2:
        return fold

    # Check along-column (x) neighbor steps: if parallax jump exceeds ground spacing,
    # cloud walls occlude or fold over neighboring pixels.
    pair_x = valid[:, :-1] & valid[:, 1:]
    if np.any(pair_x):
        dx_m = (
            _great_circle_km(
                apparent_lon[:, :-1][pair_x],
                apparent_lat[:, :-1][pair_x],
                apparent_lon[:, 1:][pair_x],
                apparent_lat[:, 1:][pair_x],
            )
            * 1000.0
        )
        dshift_x = np.hypot(
            east_shift_m[:, 1:][pair_x] - east_shift_m[:, :-1][pair_x],
            north_shift_m[:, 1:][pair_x] - north_shift_m[:, :-1][pair_x],
        )
        flagged_x = dshift_x > np.maximum(dx_m, 1.0)
        fold_left = np.zeros_like(pair_x)
        fold_left[pair_x] = flagged_x
        fold[:, :-1] |= fold_left
        fold[:, 1:] |= fold_left

    pair_y = valid[:-1, :] & valid[1:, :]
    if np.any(pair_y):
        dy_m = (
            _great_circle_km(
                apparent_lon[:-1, :][pair_y],
                apparent_lat[:-1, :][pair_y],
                apparent_lon[1:, :][pair_y],
                apparent_lat[1:, :][pair_y],
            )
            * 1000.0
        )
        dshift_y = np.hypot(
            east_shift_m[1:, :][pair_y] - east_shift_m[:-1, :][pair_y],
            north_shift_m[1:, :][pair_y] - north_shift_m[:-1, :][pair_y],
        )
        flagged_y = dshift_y > np.maximum(dy_m, 1.0)
        fold_up = np.zeros_like(pair_y)
        fold_up[pair_y] = flagged_y
        fold[:-1, :] |= fold_up
        fold[1:, :] |= fold_up

    # Also catch explicit local orientation inversion on interior quads.
    quad_valid = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
    if np.any(quad_valid):
        app_det = (apparent_lon[:-1, 1:] - apparent_lon[:-1, :-1]) * (
            apparent_lat[1:, :-1] - apparent_lat[:-1, :-1]
        ) - (apparent_lat[:-1, 1:] - apparent_lat[:-1, :-1]) * (
            apparent_lon[1:, :-1] - apparent_lon[:-1, :-1]
        )
        true_det = (true_lon[:-1, 1:] - true_lon[:-1, :-1]) * (
            true_lat[1:, :-1] - true_lat[:-1, :-1]
        ) - (true_lat[:-1, 1:] - true_lat[:-1, :-1]) * (
            true_lon[1:, :-1] - true_lon[:-1, :-1]
        )
        inverted = quad_valid & ((app_det * true_det) < 0.0)
        fold[:-1, :-1] |= inverted

    return fold & valid


def compute_parallax_displacement(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    cloud_top_height_m: float | np.ndarray,
    *,
    sat_lon_deg: float = GOES_19_EAST_LON_DEG,
    sat_lat_deg: float = 0.0,
    sat_altitude_m: float = GOES_PERSPECTIVE_HEIGHT_M,
    semi_major_m: float = GRS80_SEMI_MAJOR_M,
    semi_minor_m: float = GRS80_SEMI_MINOR_M,
) -> ParallaxDisplacement:
    """Compute exact 3-D ellipsoidal cloud-top parallax displacement.

    Traces the line of sight backward from each navigated ground point
    ``(lon_deg, lat_deg)`` toward the satellite until it intersects the
    expanded ellipsoid ``(a + z_ct, b + z_ct)`` at cloud-top height
    ``z_ct = cloud_top_height_m``, then projects that point orthogonally onto
    the reference ellipsoid to obtain the true sub-cloud coordinates.

    Args:
        lon_deg: Apparent navigated longitude(s) in degrees.
        lat_deg: Apparent navigated latitude(s) in degrees.
        cloud_top_height_m: Non-negative cloud-top height(s) in metres (scalar
            or array broadcastable to ``lon_deg.shape``).
        sat_lon_deg: Sub-satellite longitude in degrees East.
        sat_lat_deg: Sub-satellite latitude in degrees North (0.0 for GEO).
        sat_altitude_m: Satellite altitude above ellipsoid in metres.
        semi_major_m: Reference ellipsoid semi-major axis (metres).
        semi_minor_m: Reference ellipsoid semi-minor axis (metres).

    Returns:
        ``ParallaxDisplacement`` with true sub-cloud coordinates, local East
        and North shifts, horizontal magnitude, VZA, and occlusion-fold flags.

    Raises:
        ValueError: If any finite ``cloud_top_height_m`` is negative or if
            ``sat_altitude_m <= 0``.
    """
    if sat_altitude_m <= 0.0:
        raise ValueError(f"sat_altitude_m must be positive, got {sat_altitude_m}")

    lon_arr = np.asarray(lon_deg, dtype=float)
    lat_arr = np.asarray(lat_deg, dtype=float)
    cth_in = np.asarray(cloud_top_height_m, dtype=float)
    lon_b, lat_b, cth_b = np.broadcast_arrays(lon_arr, lat_arr, cth_in)
    lon_b = lon_b.copy()
    lat_b = lat_b.copy()
    cth_b = cth_b.copy()

    finite_cth = np.isfinite(cth_b)
    if np.any(finite_cth) and np.any(cth_b[finite_cth] < 0.0):
        raise ValueError("cloud_top_height_m must be non-negative")

    valid = np.isfinite(lon_b) & np.isfinite(lat_b) & finite_cth
    shape = lon_b.shape

    true_lon = np.full(shape, np.nan, dtype=float)
    true_lat = np.full(shape, np.nan, dtype=float)
    east_m = np.full(shape, np.nan, dtype=float)
    north_m = np.full(shape, np.nan, dtype=float)
    horiz_m = np.full(shape, np.nan, dtype=float)
    vza_deg = np.full(shape, np.nan, dtype=float)

    if np.any(valid):
        lv = lon_b[valid]
        pv = lat_b[valid]
        zv = cth_b[valid]

        sx, sy, sz = _geodetic_to_ecef(
            np.array(sat_lon_deg, dtype=float),
            np.array(sat_lat_deg, dtype=float),
            sat_altitude_m,
            a=semi_major_m,
            b=semi_minor_m,
        )
        gx, gy, gz = _geodetic_to_ecef(lv, pv, 0.0, a=semi_major_m, b=semi_minor_m)

        # Unit line-of-sight vector from apparent ground point toward satellite.
        dx, dy, dz = sx - gx, sy - gy, sz - gz
        dist_sat = np.sqrt(dx**2 + dy**2 + dz**2)
        ux, uy, uz = dx / dist_sat, dy / dist_sat, dz / dist_sat

        # Local geodetic ENU basis at apparent ground point.
        lon_r = np.deg2rad(lv)
        lat_r = np.deg2rad(pv)
        nx = np.cos(lat_r) * np.cos(lon_r)
        ny = np.cos(lat_r) * np.sin(lon_r)
        nz = np.sin(lat_r)
        ex, ey = -np.sin(lon_r), np.cos(lon_r)
        mx = -np.sin(lat_r) * np.cos(lon_r)
        my = -np.sin(lat_r) * np.sin(lon_r)
        mz = np.cos(lat_r)

        cos_vza = np.clip(nx * ux + ny * uy + nz * uz, -1.0, 1.0)
        vza_v = np.rad2deg(np.arccos(np.clip(cos_vza, 0.0, 1.0)))

        # Intersect ray G + t * u with expanded ellipsoid (a + z, b + z).
        ac = semi_major_m + zv
        bc = semi_minor_m + zv
        inv_ac2 = 1.0 / (ac**2)
        inv_bc2 = 1.0 / (bc**2)

        aq = (ux**2 + uy**2) * inv_ac2 + (uz**2) * inv_bc2
        bq = 2.0 * ((gx * ux + gy * uy) * inv_ac2 + (gz * uz) * inv_bc2)
        cq = (gx**2 + gy**2) * inv_ac2 + (gz**2) * inv_bc2 - 1.0

        disc = np.maximum(bq**2 - 4.0 * aq * cq, 0.0)
        sqrt_disc = np.sqrt(disc)
        # Numerically stable positive root (exact 0 when zv == 0).
        t_pos = np.where(
            zv == 0.0,
            0.0,
            np.where(
                bq >= 0.0,
                -2.0 * cq / np.maximum(bq + sqrt_disc, 1e-30),
                (-bq + sqrt_disc) / (2.0 * aq),
            ),
        )
        t_pos = np.maximum(t_pos, 0.0)

        cx = gx + t_pos * ux
        cy = gy + t_pos * uy
        cz = gz + t_pos * uz

        tlon_v, tlat_v = _ecef_to_geodetic_lonlat(cx, cy, cz, a=semi_major_m, b=semi_minor_m)
        # Preserve exact identity when zv == 0.
        tlon_v = np.where(zv == 0.0, _wrap_lon_deg(lv), tlon_v)
        tlat_v = np.where(zv == 0.0, pv, tlat_v)

        tx, ty, tz = _geodetic_to_ecef(tlon_v, tlat_v, 0.0, a=semi_major_m, b=semi_minor_m)
        dsx, dsy, dsz = tx - gx, ty - gy, tz - gz
        e_shift = ex * dsx + ey * dsy
        n_shift = mx * dsx + my * dsy + mz * dsz
        h_shift = np.where(zv == 0.0, 0.0, _great_circle_km(lv, pv, tlon_v, tlat_v) * 1000.0)

        true_lon[valid] = tlon_v
        true_lat[valid] = tlat_v
        east_m[valid] = np.where(zv == 0.0, 0.0, e_shift)
        north_m[valid] = np.where(zv == 0.0, 0.0, n_shift)
        horizontal_m = h_shift
        horiz_m[valid] = horizontal_m
        vza_deg[valid] = vza_v

    fold_risk = _detect_occlusion_fold_risk(
        lon_b, lat_b, true_lon, true_lat, east_m, north_m, valid
    )
    valid_count = int(np.sum(valid))
    fold_fraction = float(np.sum(fold_risk) / valid_count) if valid_count > 0 else 0.0
    max_shift = float(np.nanmax(horiz_m)) if valid_count > 0 else float("nan")

    return ParallaxDisplacement(
        apparent_lon_deg=lon_b,
        apparent_lat_deg=lat_b,
        true_lon_deg=true_lon,
        true_lat_deg=true_lat,
        east_shift_m=east_m,
        north_shift_m=north_m,
        horizontal_shift_m=horiz_m,
        viewing_zenith_deg=vza_deg,
        cloud_top_height_m=cth_b,
        occlusion_fold_risk=fold_risk,
        occlusion_fold_fraction=fold_fraction,
        max_shift_m=max_shift,
    )


def compute_geos_parallax(
    grid: GeosGrid,
    cloud_top_height_m: float | np.ndarray,
) -> ParallaxDisplacement:
    """Compute cloud-top parallax displacement on a GOES-18/19 ``GeosGrid``."""
    lon_deg, lat_deg, _ = grid.lon_lat_centers()
    return compute_parallax_displacement(
        lon_deg,
        lat_deg,
        cloud_top_height_m,
        sat_lon_deg=grid.subsatellite_lon_deg,
        sat_lat_deg=0.0,
        sat_altitude_m=grid.perspective_height_m,
        semi_major_m=grid.semi_major_m,
        semi_minor_m=grid.semi_minor_m,
    )


def apply_parallax_shift_to_grid(
    field: np.ndarray,
    geos_grid: GeosGrid,
    target: GridLike,
    cloud_top_height_m: float | np.ndarray,
    *,
    method: SwathMethod = "gaussian",
    radius_of_influence_m: float | None = None,
    sigmas_m: float | None = None,
    neighbours: int = 8,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> tuple[RegridResult, RegridResult, ParallaxDisplacement]:
    """Compare uncorrected and parallax-corrected GOES regridding onto ``target``.

    Returns:
        Tuple ``(uncorrected_result, corrected_result, parallax_displacement)``
        so downstream callers can quantify regridded field sensitivity to
        cloud-top height assumptions.
    """
    _, _, on_disk = geos_grid.lon_lat_centers()
    valid = on_disk.copy()
    if src_mask is not None:
        src_mask_arr = np.asarray(src_mask, dtype=bool)
        if src_mask_arr.shape != geos_grid.shape:
            raise ValueError(f"src_mask shape {src_mask_arr.shape} != grid shape {geos_grid.shape}")
        valid = valid & src_mask_arr

    disp = compute_geos_parallax(geos_grid, cloud_top_height_m)
    uncorrected = _resample_curvilinear_pyresample(
        field,
        disp.apparent_lon_deg,
        disp.apparent_lat_deg,
        valid,
        target,
        method=method,
        radius_of_influence_m=radius_of_influence_m,
        sigmas_m=sigmas_m,
        neighbours=neighbours,
        dst_mask=dst_mask,
    )
    corrected = _resample_curvilinear_pyresample(
        field,
        disp.true_lon_deg,
        disp.true_lat_deg,
        valid,
        target,
        method=method,
        radius_of_influence_m=radius_of_influence_m,
        sigmas_m=sigmas_m,
        neighbours=neighbours,
        dst_mask=dst_mask,
    )
    return uncorrected, corrected, disp
