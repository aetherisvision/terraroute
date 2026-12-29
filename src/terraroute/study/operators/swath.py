"""Polar-orbiting VIIRS swath geometry, bowtie diagnostics, and resampling operators.

Polar-orbiting cross-track scanning radiometers such as Suomi NPP / NOAA-20 /
NOAA-21 VIIRS (nominal orbital altitude ~824 km, scan angle +/-56.28 deg,
16 M-band detectors per scan) acquire data on irregular curvilinear 2-D
``(along_track, across_track)`` swaths whose ground footprint widens strongly
off-nadir, producing scan-to-scan bowtie overlap and onboard bowtie deletion
zones near swath edges.

This module provides:
* ``SwathGrid`` — curvilinear 2-D ``(lon_deg, lat_deg)`` swath contract with
  optional validity mask, scan/viewing angles, and a closed-form synthetic
  VIIRS swath generator for offline deterministic testing.
* ``analyze_swath_geometry`` — local great-circle pixel spacing (antimeridian-
  safe), irregular footprint area, off-nadir widening ratio, spacing
  coefficient of variation, and bowtie-overlap detection without assuming
  uniform rectangular pixel spacing.
* ``regrid_swath`` / ``regrid_swath_timed`` — ``pyresample`` KD-tree
  resampling (``nearest``, ``gaussian``, ``idw``) onto any ``GeoGrid`` or
  ``ProjectedGrid`` target, plus the shared ``_resample_curvilinear_pyresample``
  helper reused by geostationary operators.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import import_module
from time import perf_counter
from typing import Literal

import numpy as np

from terraroute.study.operators.geographic import (
    EARTH_RADIUS_KM,
    EngineUnavailable,
    GeoGrid,
    RegridResult,
)
from terraroute.study.operators.projected import GridLike, ProjectedGrid

VIIRS_ORBITAL_ALTITUDE_M = 824_000.0
"""Nominal sun-synchronous orbital altitude of VIIRS (metres)."""

VIIRS_MBAND_DETECTORS_PER_SCAN = 16
"""Number of M-band along-track detectors per VIIRS scan."""

VIIRS_MAX_SCAN_ANGLE_DEG = 56.28
"""Maximum across-track VIIRS scan angle from nadir (degrees)."""

VIIRS_BOWTIE_ZONE1_SCAN_DEG = 31.72
"""Scan angle threshold (degrees) where VIIRS onboard bowtie deletion begins (2 rows)."""

VIIRS_BOWTIE_ZONE2_SCAN_DEG = 44.86
"""Scan angle threshold (degrees) where VIIRS onboard bowtie deletion widens (4 rows)."""

SWATH_METHODS: tuple[str, ...] = ("nearest", "gaussian", "idw")
SwathMethod = Literal["nearest", "gaussian", "idw"]

_EARTH_RADIUS_M = EARTH_RADIUS_KM * 1000.0


def _pyresample():
    """Lazily import ``pyresample`` and raise ``EngineUnavailable`` when absent."""
    try:
        geometry = import_module("pyresample.geometry")
        kd_tree = import_module("pyresample.kd_tree")
    except ImportError as error:
        raise EngineUnavailable(
            "satellite swath operators require pyresample; install the Pixi environment"
        ) from error
    return geometry, kd_tree


def _great_circle_km(
    lon1_deg: np.ndarray,
    lat1_deg: np.ndarray,
    lon2_deg: np.ndarray,
    lat2_deg: np.ndarray,
) -> np.ndarray:
    """Spherical great-circle separation in kilometres (antimeridian-safe)."""
    lon1 = np.deg2rad(lon1_deg)
    lat1 = np.deg2rad(lat1_deg)
    lon2 = np.deg2rad(lon2_deg)
    lat2 = np.deg2rad(lat2_deg)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    half = np.sin(0.5 * dlat) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(0.5 * dlon) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(half, 0.0, 1.0)))


def _wrap_lon_deg(lon_deg: np.ndarray) -> np.ndarray:
    """Wrap longitudes into ``(-180, 180]`` degrees while preserving NaNs."""
    wrapped = ((lon_deg + 180.0) % 360.0) - 180.0
    return np.where(wrapped <= -180.0, 180.0, wrapped)


def _target_lon_lat_2d(target: GridLike) -> tuple[np.ndarray, np.ndarray]:
    """Extract 2-D ``(lon_deg, lat_deg)`` target cell centres for ``GridLike``."""
    if isinstance(target, GeoGrid):
        lon_2d, lat_2d = np.meshgrid(target.lon_centers, target.lat_centers)
        return np.asarray(lon_2d, dtype=float), np.asarray(lat_2d, dtype=float)
    if isinstance(target, ProjectedGrid):
        lon_2d, lat_2d = target.lon_lat_centers()
        return np.asarray(lon_2d, dtype=float), np.asarray(lat_2d, dtype=float)
    raise TypeError(f"unsupported target grid type: {type(target).__name__}")


def _estimate_default_radius_m(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    valid_mask: np.ndarray,
) -> float:
    """Estimate a safe default KD-tree search radius (metres) from local swath spacing."""
    spacings: list[np.ndarray] = []
    if lon_deg.shape[1] >= 2:
        pair_x = valid_mask[:, :-1] & valid_mask[:, 1:]
        if np.any(pair_x):
            dx = _great_circle_km(
                lon_deg[:, :-1][pair_x],
                lat_deg[:, :-1][pair_x],
                lon_deg[:, 1:][pair_x],
                lat_deg[:, 1:][pair_x],
            )
            spacings.append(dx[np.isfinite(dx) & (dx > 0.0)])
    if lon_deg.shape[0] >= 2:
        pair_y = valid_mask[:-1, :] & valid_mask[1:, :]
        if np.any(pair_y):
            dy = _great_circle_km(
                lon_deg[:-1, :][pair_y],
                lat_deg[:-1, :][pair_y],
                lon_deg[1:, :][pair_y],
                lat_deg[1:, :][pair_y],
            )
            spacings.append(dy[np.isfinite(dy) & (dy > 0.0)])
    non_empty = [arr for arr in spacings if arr.size > 0]
    if not non_empty:
        return 25_000.0
    combined = np.concatenate(non_empty)
    return float(max(2.5 * np.percentile(combined, 95) * 1000.0, 1_000.0))


def _resample_curvilinear_pyresample(
    field: np.ndarray,
    src_lon_deg: np.ndarray,
    src_lat_deg: np.ndarray,
    src_valid_mask: np.ndarray,
    target: GridLike,
    *,
    method: SwathMethod = "nearest",
    radius_of_influence_m: float | None = None,
    sigmas_m: float | None = None,
    neighbours: int = 8,
    dst_mask: np.ndarray | None = None,
) -> RegridResult:
    """Resample a 2-D curvilinear satellite field onto ``target`` via ``pyresample``.

    Masked or non-finite source pixels are excluded prior to KD-tree queries so
    off-disk space pixels or bowtie-deleted swath edges never contaminate valid
    target cells.
    """
    if method not in SWATH_METHODS:
        raise ValueError(f"unsupported method {method!r}; expected one of {SWATH_METHODS}")
    if neighbours < 1:
        raise ValueError(f"neighbours must be >= 1, got {neighbours}")
    if radius_of_influence_m is not None and (
        not np.isfinite(radius_of_influence_m) or radius_of_influence_m <= 0.0
    ):
        raise ValueError(
            f"radius_of_influence_m must be finite and positive, got {radius_of_influence_m}"
        )
    if sigmas_m is not None and (not np.isfinite(sigmas_m) or sigmas_m <= 0.0):
        raise ValueError(f"sigmas_m must be finite and positive, got {sigmas_m}")

    values = np.asarray(field, dtype=float)
    if values.shape != src_lon_deg.shape:
        raise ValueError(f"field shape {values.shape} != source shape {src_lon_deg.shape}")

    valid = (
        np.asarray(src_valid_mask, dtype=bool)
        & np.isfinite(src_lon_deg)
        & np.isfinite(src_lat_deg)
        & np.isfinite(values)
    )
    dst_lon, dst_lat = _target_lon_lat_2d(target)
    if dst_mask is not None:
        dst_mask_arr = np.asarray(dst_mask, dtype=bool)
        if dst_mask_arr.shape != dst_lon.shape:
            raise ValueError(f"dst_mask shape {dst_mask_arr.shape} != target shape {dst_lon.shape}")
    else:
        dst_mask_arr = None

    start = perf_counter()
    if not np.any(valid):
        empty = np.full(dst_lon.shape, np.nan, dtype=float)
        return RegridResult(
            values=empty,
            build_s=0.0,
            apply_s=perf_counter() - start,
            cached=False,
        )

    geometry, kd_tree = _pyresample()
    roi_m = (
        float(radius_of_influence_m)
        if radius_of_influence_m is not None
        else _estimate_default_radius_m(src_lon_deg, src_lat_deg, valid)
    )

    # Flatten strictly to 1-D valid source pixels so NaN coordinates never enter
    # the KD-tree and pyresample treats data as single-channel.
    src_def = geometry.SwathDefinition(
        lons=src_lon_deg[valid],
        lats=src_lat_deg[valid],
    )
    dst_def = geometry.SwathDefinition(lons=dst_lon, lats=dst_lat)
    src_data = values[valid]
    build_s = perf_counter() - start
    apply_start = perf_counter()

    if method == "nearest":
        out = kd_tree.resample_nearest(
            src_def,
            src_data,
            dst_def,
            radius_of_influence=roi_m,
            fill_value=np.nan,
        )
    elif method == "gaussian":
        sigma = float(sigmas_m) if sigmas_m is not None else 0.5 * roi_m
        out = kd_tree.resample_gauss(
            src_def,
            src_data,
            dst_def,
            radius_of_influence=roi_m,
            sigmas=sigma,
            neighbours=min(neighbours, int(src_data.size)),
            fill_value=np.nan,
        )
    else:  # method == "idw"
        scale = max(0.25 * roi_m, 1.0)

        def _idw_weight(dist_m: np.ndarray) -> np.ndarray:
            return 1.0 / (1.0 + (dist_m / scale) ** 2)

        out = kd_tree.resample_custom(
            src_def,
            src_data,
            dst_def,
            radius_of_influence=roi_m,
            weight_funcs=_idw_weight,
            neighbours=min(neighbours, int(src_data.size)),
            fill_value=np.nan,
        )

    out_arr = np.asarray(out, dtype=float)
    if dst_mask_arr is not None:
        out_arr = np.where(dst_mask_arr, out_arr, np.nan)

    return RegridResult(
        values=out_arr,
        build_s=build_s,
        apply_s=perf_counter() - apply_start,
        cached=False,
    )


@dataclass(frozen=True)
class SwathGeometryDiagnostics:
    """Local geometry, off-nadir widening, and bowtie diagnostics for a 2-D swath.

    All distances are in kilometres, areas in km^2, and ratios are dimensionless.
    """

    across_track_spacing_km: np.ndarray
    along_track_spacing_km: np.ndarray
    footprint_area_km2: np.ndarray
    off_nadir_widening_ratio: np.ndarray
    bowtie_overlap_mask: np.ndarray
    bowtie_fraction: float
    valid_fraction: float
    max_widening_ratio: float
    spacing_cv: float


@dataclass(frozen=True)
class SwathGrid:
    """Curvilinear 2-D polar-orbiting satellite swath (``[along_track, across_track]``).

    Coordinates are in degrees (``lon_deg`` in ``[-180, 180]``, ``lat_deg`` in
    ``[-90, 90]``). ``NaN`` entries are permitted to represent onboard
    bowtie-deleted or quality-masked pixels.
    """

    lon_deg: np.ndarray
    lat_deg: np.ndarray
    valid_mask: np.ndarray | None = None
    scan_angle_deg: np.ndarray | None = None
    viewing_zenith_deg: np.ndarray | None = None
    orbital_altitude_m: float = VIIRS_ORBITAL_ALTITUDE_M
    detectors_per_scan: int = VIIRS_MBAND_DETECTORS_PER_SCAN
    name: str = "viirs_swath"

    def __post_init__(self) -> None:
        lon = np.asarray(self.lon_deg, dtype=float)
        lat = np.asarray(self.lat_deg, dtype=float)
        if lon.ndim != 2 or lat.ndim != 2:
            raise ValueError(
                f"lon_deg and lat_deg must be 2-D arrays; got {lon.ndim}-D and {lat.ndim}-D"
            )
        if lon.shape != lat.shape:
            raise ValueError(f"lon_deg shape {lon.shape} != lat_deg shape {lat.shape}")
        if lon.shape[0] < 2 or lon.shape[1] < 2:
            raise ValueError(f"swath must be at least 2x2; got {lon.shape}")
        if self.orbital_altitude_m <= 0.0:
            raise ValueError(f"orbital_altitude_m must be positive, got {self.orbital_altitude_m}")
        if self.detectors_per_scan < 1:
            raise ValueError(f"detectors_per_scan must be >= 1, got {self.detectors_per_scan}")

        finite_mask = np.isfinite(lon) & np.isfinite(lat)
        if np.any(finite_mask):
            if np.any((lat[finite_mask] < -90.0) | (lat[finite_mask] > 90.0)):
                raise ValueError("finite lat_deg values must lie within [-90, 90] degrees")
        lon_wrapped = np.where(finite_mask, _wrap_lon_deg(lon), np.nan)

        if self.valid_mask is None:
            mask = finite_mask
        else:
            raw_mask = np.asarray(self.valid_mask, dtype=bool)
            if raw_mask.shape != lon.shape:
                raise ValueError(f"valid_mask shape {raw_mask.shape} != swath shape {lon.shape}")
            mask = raw_mask & finite_mask

        for opt_name in ("scan_angle_deg", "viewing_zenith_deg"):
            opt_val = getattr(self, opt_name)
            if opt_val is not None:
                arr = np.asarray(opt_val, dtype=float)
                if arr.shape != lon.shape:
                    raise ValueError(f"{opt_name} shape {arr.shape} != swath shape {lon.shape}")
                object.__setattr__(self, opt_name, arr)

        object.__setattr__(self, "lon_deg", lon_wrapped)
        object.__setattr__(self, "lat_deg", np.where(finite_mask, lat, np.nan))
        object.__setattr__(self, "valid_mask", mask)

    @property
    def shape(self) -> tuple[int, int]:
        """Swath array shape ``(n_along_track, n_across_track)``."""
        return (int(self.lon_deg.shape[0]), int(self.lon_deg.shape[1]))

    @property
    def key(self) -> str:
        """Content SHA-256 hash of swath coordinates and validity mask."""
        digest = hashlib.sha256()
        digest.update(self.lon_deg.tobytes())
        digest.update(self.lat_deg.tobytes())
        if self.valid_mask is not None:
            digest.update(self.valid_mask.tobytes())
        return digest.hexdigest()

    def geometry_diagnostics(self) -> SwathGeometryDiagnostics:
        """Compute local spacing, widening, and bowtie overlap diagnostics."""
        return analyze_swath_geometry(self)

    @classmethod
    def synthetic_viirs_swath(
        cls,
        *,
        n_scans: int = 4,
        detectors_per_scan: int = VIIRS_MBAND_DETECTORS_PER_SCAN,
        n_across: int = 65,
        center_lat_deg: float = 38.0,
        center_lon_deg: float = -97.5,
        track_heading_deg: float = -12.0,
        swath_half_angle_deg: float = VIIRS_MAX_SCAN_ANGLE_DEG,
        nadir_along_spacing_km: float = 6.0,
        orbital_altitude_m: float = VIIRS_ORBITAL_ALTITUDE_M,
        include_bowtie_deletion: bool = True,
        name: str = "viirs_synthetic",
    ) -> SwathGrid:
        """Construct a physically realistic offline VIIRS cross-track scan swath.

        Models spherical Earth curvature from orbital altitude ``h``:
        a uniform scan-angle step ``d_theta`` maps to ground central angle
        ``psi(theta) = arcsin(((R + h) / R) * sin(theta)) - theta``, which
        naturally widens across-track pixel spacing and along-track scan width
        (bowtie growth) toward swath edges. Optionally applies VIIRS two-zone
        onboard bowtie deletion (masking outer detector rows at high scan
        angles as ``NaN``).
        """
        if n_scans < 1 or detectors_per_scan < 2 or n_across < 3:
            raise ValueError("n_scans >= 1, detectors_per_scan >= 2, and n_across >= 3 required")

        r_earth = _EARTH_RADIUS_M
        orbit_ratio = (r_earth + orbital_altitude_m) / r_earth
        max_feasible_rad = np.arcsin(1.0 / orbit_ratio) - 1e-4
        half_rad = min(np.deg2rad(swath_half_angle_deg), max_feasible_rad)

        theta = np.linspace(-half_rad, half_rad, n_across)
        sin_vza = np.clip(orbit_ratio * np.sin(theta), -1.0, 1.0)
        vza_1d = np.arcsin(np.abs(sin_vza))
        psi_1d = np.sign(theta) * (vza_1d - np.abs(theta))
        slant_ratio_1d = np.sqrt(
            (r_earth + orbital_altitude_m) ** 2
            + r_earth**2
            - 2.0 * r_earth * (r_earth + orbital_altitude_m) * np.cos(psi_1d)
        ) / orbital_altitude_m

        n_along = n_scans * detectors_per_scan
        lon_out = np.empty((n_along, n_across), dtype=float)
        lat_out = np.empty((n_along, n_across), dtype=float)
        scan_angle_2d = np.broadcast_to(np.rad2deg(theta)[None, :], (n_along, n_across)).copy()
        vza_2d = np.broadcast_to(np.rad2deg(vza_1d)[None, :], (n_along, n_across)).copy()
        valid_mask = np.ones((n_along, n_across), dtype=bool)

        heading = np.deg2rad(track_heading_deg)
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)

        # Sub-satellite along-track positions for each scan centre.
        scan_length_km = detectors_per_scan * nadir_along_spacing_km
        scan_centers_km = (np.arange(n_scans) - 0.5 * (n_scans - 1)) * scan_length_km
        det_offsets_norm = np.arange(detectors_per_scan) - 0.5 * (detectors_per_scan - 1)

        lat0 = np.deg2rad(center_lat_deg)
        lon0 = np.deg2rad(center_lon_deg)

        for scan_idx, s_center_km in enumerate(scan_centers_km):
            for det_idx in range(detectors_per_scan):
                row = scan_idx * detectors_per_scan + det_idx
                # Bowtie growth: along-track detector footprint expands with slant range.
                along_km = s_center_km + det_offsets_norm[det_idx] * nadir_along_spacing_km * (
                    slant_ratio_1d
                )
                across_km = psi_1d * EARTH_RADIUS_KM

                north_km = along_km * cos_h - across_km * sin_h
                east_km = along_km * sin_h + across_km * cos_h

                # Spherical forward displacement from (lat0, lon0).
                dist_rad = np.hypot(north_km, east_km) / EARTH_RADIUS_KM
                bearing = np.arctan2(east_km, north_km)
                sin_lat = np.sin(lat0) * np.cos(dist_rad) + np.cos(lat0) * np.sin(
                    dist_rad
                ) * np.cos(bearing)
                lat_rad = np.arcsin(np.clip(sin_lat, -1.0, 1.0))
                lon_rad = lon0 + np.arctan2(
                    np.sin(bearing) * np.sin(dist_rad) * np.cos(lat0),
                    np.cos(dist_rad) - np.sin(lat0) * np.sin(lat_rad),
                )
                lat_out[row, :] = np.rad2deg(lat_rad)
                lon_out[row, :] = _wrap_lon_deg(np.rad2deg(lon_rad))

                if include_bowtie_deletion and detectors_per_scan >= 6:
                    abs_scan_deg = np.abs(scan_angle_2d[row, :])
                    dist_from_edge = min(det_idx, detectors_per_scan - 1 - det_idx)
                    if dist_from_edge < 1:
                        valid_mask[row, abs_scan_deg >= VIIRS_BOWTIE_ZONE1_SCAN_DEG] = False
                    elif dist_from_edge < 2:
                        valid_mask[row, abs_scan_deg >= VIIRS_BOWTIE_ZONE2_SCAN_DEG] = False

        lon_out = np.where(valid_mask, lon_out, np.nan)
        lat_out = np.where(valid_mask, lat_out, np.nan)
        return cls(
            lon_deg=lon_out,
            lat_deg=lat_out,
            valid_mask=valid_mask,
            scan_angle_deg=scan_angle_2d,
            viewing_zenith_deg=vza_2d,
            orbital_altitude_m=orbital_altitude_m,
            detectors_per_scan=detectors_per_scan,
            name=name,
        )


def analyze_swath_geometry(swath: SwathGrid) -> SwathGeometryDiagnostics:
    """Compute local geodesic pixel spacing, off-nadir widening, and bowtie diagnostics.

    Never assumes uniform rectangular spacing: computes exact local spherical
    great-circle distances between valid neighboring pixels along both swath
    axes (inherently safe across the +/-180 deg antimeridian).
    """
    n_along, n_across = swath.shape
    lon = swath.lon_deg
    lat = swath.lat_deg
    valid = (
        swath.valid_mask
        if swath.valid_mask is not None
        else (np.isfinite(lon) & np.isfinite(lat))
    )

    dx_km = np.full((n_along, n_across), np.nan, dtype=float)
    dy_km = np.full((n_along, n_across), np.nan, dtype=float)

    # Across-track spacing (forward/backward/central average of valid neighbors).
    pair_x = valid[:, :-1] & valid[:, 1:]
    step_x = np.full((n_along, n_across - 1), np.nan, dtype=float)
    if np.any(pair_x):
        step_x[pair_x] = _great_circle_km(
            lon[:, :-1][pair_x],
            lat[:, :-1][pair_x],
            lon[:, 1:][pair_x],
            lat[:, 1:][pair_x],
        )
    dx_km[:, 0] = step_x[:, 0]
    dx_km[:, -1] = step_x[:, -1]
    if n_across > 2:
        left = step_x[:, :-1]
        right = step_x[:, 1:]
        both = np.isfinite(left) & np.isfinite(right)
        dx_km[:, 1:-1] = np.where(
            both,
            0.5 * (left + right),
            np.where(np.isfinite(left), left, right),
        )
    dx_km = np.where(valid, dx_km, np.nan)

    # Along-track spacing (within scan lines to avoid scan-seam jumps when possible).
    pair_y = valid[:-1, :] & valid[1:, :]
    step_y = np.full((n_along - 1, n_across), np.nan, dtype=float)
    if np.any(pair_y):
        step_y[pair_y] = _great_circle_km(
            lon[:-1, :][pair_y],
            lat[:-1, :][pair_y],
            lon[1:, :][pair_y],
            lat[1:, :][pair_y],
        )
    dy_km[0, :] = step_y[0, :]
    dy_km[-1, :] = step_y[-1, :]
    if n_along > 2:
        up = step_y[:-1, :]
        down = step_y[1:, :]
        both_y = np.isfinite(up) & np.isfinite(down)
        dy_km[1:-1, :] = np.where(
            both_y,
            0.5 * (up + down),
            np.where(np.isfinite(up), up, down),
        )
    dy_km = np.where(valid, dy_km, np.nan)

    footprint_area = dx_km * dy_km

    # Off-nadir widening ratio relative to nadir minimum across-track spacing.
    finite_dx = dx_km[np.isfinite(dx_km) & (dx_km > 0.0)]
    if finite_dx.size > 0:
        nadir_ref_dx = float(np.percentile(finite_dx, 5))
        widening = dx_km / max(nadir_ref_dx, 1e-9)
        max_widening = float(np.nanmax(widening))
        spacing_cv = float(np.std(finite_dx) / max(float(np.mean(finite_dx)), 1e-9))
    else:
        widening = np.full_like(dx_km, np.nan)
        max_widening = float("nan")
        spacing_cv = float("nan")

    # Bowtie overlap detection: either scan angle exceeds VIIRS bowtie threshold
    # or off-nadir widening exceeds the bowtie onset factor (~1.35x nadir).
    if swath.scan_angle_deg is not None:
        bowtie_mask = np.abs(swath.scan_angle_deg) >= VIIRS_BOWTIE_ZONE1_SCAN_DEG
    else:
        bowtie_mask = np.isfinite(widening) & (widening >= 1.35)

    bowtie_fraction = float(np.mean(bowtie_mask))
    valid_fraction = float(np.mean(valid))

    return SwathGeometryDiagnostics(
        across_track_spacing_km=dx_km,
        along_track_spacing_km=dy_km,
        footprint_area_km2=footprint_area,
        off_nadir_widening_ratio=widening,
        bowtie_overlap_mask=bowtie_mask,
        bowtie_fraction=bowtie_fraction,
        valid_fraction=valid_fraction,
        max_widening_ratio=max_widening,
        spacing_cv=spacing_cv,
    )


def regrid_swath(
    field: np.ndarray,
    source: SwathGrid,
    target: GridLike,
    *,
    method: SwathMethod = "nearest",
    radius_of_influence_m: float | None = None,
    sigmas_m: float | None = None,
    neighbours: int = 8,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> RegridResult:
    """Regrid a 2-D polar swath field onto ``target`` (``GeoGrid`` or ``ProjectedGrid``).

    Args:
        field: 2-D source data array matching ``source.shape``.
        source: Source ``SwathGrid`` with irregular curvilinear ``(lon_deg, lat_deg)``.
        target: Target ``GeoGrid`` or ``ProjectedGrid``.
        method: Resampling kernel (``"nearest"``, ``"gaussian"``, or ``"idw"``).
        radius_of_influence_m: Optional KD-tree search radius in metres; defaults
            to 2.5x the 95th-percentile local geodesic swath spacing.
        sigmas_m: Gaussian half-width in metres when ``method="gaussian"``.
        neighbours: Maximum KD-tree neighbours for ``gaussian`` / ``idw``.
        src_mask: Optional additional boolean validity mask on the source swath.
        dst_mask: Optional boolean validity mask on the target grid.

    Returns:
        ``RegridResult`` containing regridded values (``NaN`` where unmapped)
        and wall-clock execution time in milliseconds.
    """
    valid = source.valid_mask if source.valid_mask is not None else np.ones(source.shape, bool)
    if src_mask is not None:
        src_mask_arr = np.asarray(src_mask, dtype=bool)
        if src_mask_arr.shape != source.shape:
            raise ValueError(f"src_mask shape {src_mask_arr.shape} != source shape {source.shape}")
        valid = valid & src_mask_arr

    return _resample_curvilinear_pyresample(
        field,
        source.lon_deg,
        source.lat_deg,
        valid,
        target,
        method=method,
        radius_of_influence_m=radius_of_influence_m,
        sigmas_m=sigmas_m,
        neighbours=neighbours,
        dst_mask=dst_mask,
    )


def regrid_swath_timed(
    field: np.ndarray,
    source: SwathGrid,
    target: GridLike,
    *,
    method: SwathMethod = "nearest",
    radius_of_influence_m: float | None = None,
    sigmas_m: float | None = None,
    neighbours: int = 8,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> RegridResult:
    """Timed alias of :func:`regrid_swath` matching ``regrid_timed`` conventions."""
    return regrid_swath(
        field,
        source,
        target,
        method=method,
        radius_of_influence_m=radius_of_influence_m,
        sigmas_m=sigmas_m,
        neighbours=neighbours,
        src_mask=src_mask,
        dst_mask=dst_mask,
    )
