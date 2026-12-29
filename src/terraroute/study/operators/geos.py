"""Geostationary GOES-18/19 ABI fixed-grid transforms, viewing geometry, and regridding.

Implements the exact GOES-R Series Product Definition and Users' Guide (PUG)
Volume 3, Section 5.1.2.8 geostationary fixed-grid projection equations on the
GRS80 ellipsoid (``a = 6,378,137.0 m``, ``b = 6,356,752.31414 m``,
``h = 35,786,023.0 m``):

* ``geos_rad_to_lonlat`` and ``lonlat_to_geos_rad`` — closed-form forward and
  inverse scan-angle ``(x_rad, y_rad) <-> (lon_deg, lat_deg)`` transforms
  supporting both GOES-R ABI ``sweep_axis="x"`` and EUMETSAT/CGMS
  ``sweep_axis="y"``, cleanly masking off-disk / space pixels and back-of-Earth
  coordinates as ``NaN``.
* ``GeosGrid`` — immutable fixed-grid contract with GOES-19 East (-75 deg) and
  GOES-18 West (-137 deg) constructors and deterministic ABI sector builders.
* ``compute_geos_viewing_geometry`` — viewing zenith angle (VZA, deg), viewing
  azimuth angle (VAA, deg), slant range (m), radial footprint elongation
  ``1 / cos(VZA)``, and areal limb stretching ``(r_s / h)^2 / cos(VZA)``.
* ``regrid_geos`` — masks space pixels and optional extreme-limb pixels
  (``vza_max_deg``) before resampling onto ``GeoGrid`` or ``ProjectedGrid``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np

from terraroute.study.operators.geographic import RegridResult
from terraroute.study.operators.projected import GridLike
from terraroute.study.operators.swath import SwathMethod, _resample_curvilinear_pyresample

GRS80_SEMI_MAJOR_M = 6378137.0
"""GRS80 equatorial semi-major axis ``r_eq`` in metres (GOES-R ABI ellipsoid)."""

GRS80_SEMI_MINOR_M = 6356752.31414
"""GRS80 polar semi-minor axis ``r_pol`` in metres (GOES-R ABI ellipsoid)."""

GOES_PERSPECTIVE_HEIGHT_M = 35786023.0
"""GOES-R geostationary perspective height ``h`` above the GRS80 equator (metres)."""

GOES_ORBITAL_RADIUS_M = GRS80_SEMI_MAJOR_M + GOES_PERSPECTIVE_HEIGHT_M
"""Satellite orbital radius ``H = r_eq + h`` from Earth centre (metres)."""

GOES_19_EAST_LON_DEG = -75.0
"""Operational GOES-East (GOES-19) sub-satellite longitude (degrees East)."""

GOES_18_WEST_LON_DEG = -137.0
"""Operational GOES-West (GOES-18) sub-satellite longitude (degrees East)."""

GOES_ABI_FULL_DISK_MAX_RAD = 0.151872
"""Nominal GOES-R ABI full-disk half-span in fixed-grid scan angle (radians)."""

SweepAxis = Literal["x", "y"]
SatelliteName = Literal["goes19", "goes18", "goes_east", "goes_west"]

_MIN_COS_VZA = 1e-12


def _wrap_lon_deg(lon_deg: np.ndarray) -> np.ndarray:
    """Wrap longitudes into ``(-180, 180]`` degrees while preserving NaNs."""
    wrapped = ((lon_deg + 180.0) % 360.0) - 180.0
    return np.where(wrapped <= -180.0, 180.0, wrapped)


def geos_rad_to_lonlat(
    x_rad: np.ndarray,
    y_rad: np.ndarray,
    *,
    subsatellite_lon_deg: float = GOES_19_EAST_LON_DEG,
    perspective_height_m: float = GOES_PERSPECTIVE_HEIGHT_M,
    semi_major_m: float = GRS80_SEMI_MAJOR_M,
    semi_minor_m: float = GRS80_SEMI_MINOR_M,
    sweep_axis: SweepAxis = "x",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform geostationary fixed-grid scan angles ``(x_rad, y_rad)`` to ``(lon, lat)``.

    Implements GOES-R PUG Volume 3 Section 5.1.2.8. Pixels whose line of sight
    misses the GRS80 ellipsoid (space / off-disk pixels) receive ``NaN``
    coordinates and ``on_disk = False`` without emitting numerical warnings.

    Args:
        x_rad: East/West fixed-grid scan angle in radians (array-like).
        y_rad: North/South fixed-grid elevation angle in radians (array-like).
        subsatellite_lon_deg: Sub-satellite nadir longitude in degrees East.
        perspective_height_m: Satellite height ``h`` above the equator (metres).
        semi_major_m: Ellipsoid semi-major axis ``r_eq`` (metres).
        semi_minor_m: Ellipsoid semi-minor axis ``r_pol`` (metres).
        sweep_axis: Scanning instrument sweep axis (``"x"`` for GOES-R ABI,
            ``"y"`` for EUMETSAT/CGMS).

    Returns:
        Tuple ``(lon_deg, lat_deg, on_disk)`` of arrays matching the broadcast
        shape of ``(x_rad, y_rad)``.
    """
    if sweep_axis not in ("x", "y"):
        raise ValueError(f"sweep_axis must be 'x' or 'y', got {sweep_axis!r}")

    x = np.asarray(x_rad, dtype=float)
    y = np.asarray(y_rad, dtype=float)
    x_b, y_b = np.broadcast_arrays(x, y)

    h_orb = semi_major_m + perspective_height_m
    ratio_sq = (semi_major_m / semi_minor_m) ** 2

    sin_x = np.sin(x_b)
    cos_x = np.cos(x_b)
    sin_y = np.sin(y_b)
    cos_y = np.cos(y_b)

    if sweep_axis == "x":
        a_coef = sin_x**2 + (cos_x**2) * (cos_y**2 + ratio_sq * sin_y**2)
    else:
        a_coef = cos_y**2 + ratio_sq * sin_y**2

    b_coef = -2.0 * h_orb * cos_x * cos_y
    c_coef = h_orb**2 - semi_major_m**2
    disc = b_coef**2 - 4.0 * a_coef * c_coef

    finite_in = np.isfinite(x_b) & np.isfinite(y_b)
    on_disk = finite_in & (disc >= 0.0)

    lon_deg = np.full(x_b.shape, np.nan, dtype=float)
    lat_deg = np.full(x_b.shape, np.nan, dtype=float)

    if np.any(on_disk):
        rs = (-b_coef[on_disk] - np.sqrt(disc[on_disk])) / (2.0 * a_coef[on_disk])
        valid_rs = rs > 0.0
        if not np.all(valid_rs):
            idx = np.flatnonzero(on_disk)
            on_disk_flat = on_disk.ravel()
            on_disk_flat[idx[~valid_rs]] = False
            on_disk = on_disk_flat.reshape(x_b.shape)
            rs = rs[valid_rs]

        if np.any(on_disk):
            sx = rs * cos_x[on_disk] * cos_y[on_disk]
            if sweep_axis == "x":
                sy = -rs * sin_x[on_disk]
                sz = rs * cos_x[on_disk] * sin_y[on_disk]
            else:
                sy = -rs * sin_x[on_disk] * cos_y[on_disk]
                sz = rs * sin_y[on_disk]

            lat_rad = np.arctan(ratio_sq * sz / np.hypot(h_orb - sx, sy))
            lon_rad = np.deg2rad(subsatellite_lon_deg) - np.arctan2(sy, h_orb - sx)
            lat_deg[on_disk] = np.rad2deg(lat_rad)
            lon_deg[on_disk] = _wrap_lon_deg(np.rad2deg(lon_rad))

    return lon_deg, lat_deg, on_disk


def lonlat_to_geos_rad(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    *,
    subsatellite_lon_deg: float = GOES_19_EAST_LON_DEG,
    perspective_height_m: float = GOES_PERSPECTIVE_HEIGHT_M,
    semi_major_m: float = GRS80_SEMI_MAJOR_M,
    semi_minor_m: float = GRS80_SEMI_MINOR_M,
    sweep_axis: SweepAxis = "x",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse geostationary transform from ``(lon_deg, lat_deg)`` to ``(x_rad, y_rad)``.

    Earth-occluded back-of-disk coordinates (where the surface point faces away
    from the satellite, i.e., ``H * X' < r_eq^2``) are masked cleanly with
    ``visible = False`` and ``NaN`` scan angles.

    Returns:
        Tuple ``(x_rad, y_rad, visible)`` matching the broadcast input shape.
    """
    if sweep_axis not in ("x", "y"):
        raise ValueError(f"sweep_axis must be 'x' or 'y', got {sweep_axis!r}")

    lon = np.asarray(lon_deg, dtype=float)
    lat = np.asarray(lat_deg, dtype=float)
    lon_b, lat_b = np.broadcast_arrays(lon, lat)

    finite_in = np.isfinite(lon_b) & np.isfinite(lat_b)
    h_orb = semi_major_m + perspective_height_m
    e2 = (semi_major_m**2 - semi_minor_m**2) / (semi_major_m**2)

    x_out = np.full(lon_b.shape, np.nan, dtype=float)
    y_out = np.full(lon_b.shape, np.nan, dtype=float)
    visible = np.zeros(lon_b.shape, dtype=bool)

    if not np.any(finite_in):
        return x_out, y_out, visible

    phi = np.deg2rad(lat_b[finite_in])
    dlon = np.deg2rad(_wrap_lon_deg(lon_b[finite_in] - subsatellite_lon_deg))

    phi_c = np.arctan((semi_minor_m**2 / semi_major_m**2) * np.tan(phi))
    r_c = semi_minor_m / np.sqrt(1.0 - e2 * np.cos(phi_c) ** 2)

    x_e = r_c * np.cos(phi_c) * np.cos(dlon)
    y_e = r_c * np.cos(phi_c) * np.sin(dlon)
    z_e = r_c * np.sin(phi_c)

    # Exact ellipsoid visibility test: outward normal . vector_to_satellite >= 0
    # simplifies identically to H * x_e >= r_eq^2.
    vis_sub = h_orb * x_e >= (semi_major_m**2 - 1e-6)

    if np.any(vis_sub):
        sx = h_orb - x_e[vis_sub]
        sy = -y_e[vis_sub]
        sz = z_e[vis_sub]
        r_s = np.sqrt(sx**2 + sy**2 + sz**2)

        if sweep_axis == "x":
            x_v = np.arcsin(np.clip(-sy / r_s, -1.0, 1.0))
            y_v = np.arctan2(sz, sx)
        else:
            x_v = np.arctan2(-sy, sx)
            y_v = np.arcsin(np.clip(sz / r_s, -1.0, 1.0))

        idx = np.flatnonzero(finite_in)[vis_sub]
        x_out.ravel()[idx] = x_v
        y_out.ravel()[idx] = y_v
        visible.ravel()[idx] = True

    return x_out, y_out, visible


@dataclass(frozen=True)
class GeosViewingGeometry:
    """Viewing geometry and limb-stretching distortion covariates on a ``GeosGrid``.

    All angular fields are in degrees, slant range is in metres, and elongation
    / area-stretch factors are dimensionless (``>= 1.0`` on-disk, ``NaN``
    off-disk).
    """

    on_disk_mask: np.ndarray
    viewing_zenith_deg: np.ndarray
    viewing_azimuth_deg: np.ndarray
    slant_range_m: np.ndarray
    footprint_elongation: np.ndarray
    limb_area_stretch: np.ndarray
    off_disk_fraction: float


@dataclass(frozen=True)
class GeosGrid:
    """Geostationary fixed-grid scan-angle coordinate specification (GOES-18/19 ABI).

    ``x_rad`` is strictly increasing (West to East in radians). ``y_rad`` may
    be strictly decreasing (North to South, standard GOES-R ABI file order) or
    strictly increasing (South to North).
    """

    x_rad: np.ndarray
    y_rad: np.ndarray
    subsatellite_lon_deg: float = GOES_19_EAST_LON_DEG
    perspective_height_m: float = GOES_PERSPECTIVE_HEIGHT_M
    semi_major_m: float = GRS80_SEMI_MAJOR_M
    semi_minor_m: float = GRS80_SEMI_MINOR_M
    sweep_axis: SweepAxis = "x"
    name: str = "geos_abi"

    def __post_init__(self) -> None:
        x = np.asarray(self.x_rad, dtype=float)
        y = np.asarray(self.y_rad, dtype=float)
        if x.ndim != 1 or y.ndim != 1:
            raise ValueError("x_rad and y_rad must be 1-D arrays")
        if x.size < 1 or y.size < 1:
            raise ValueError("x_rad and y_rad must contain at least 1 coordinate")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("x_rad and y_rad must be finite")
        if x.size >= 2 and not np.all(np.diff(x) > 0.0):
            raise ValueError("x_rad must be strictly increasing")
        if y.size >= 2:
            dy = np.diff(y)
            if not (np.all(dy > 0.0) or np.all(dy < 0.0)):
                raise ValueError("y_rad must be strictly monotonic (ascending or descending)")
        if self.perspective_height_m <= 0.0 or self.semi_major_m <= 0.0 or self.semi_minor_m <= 0.0:
            raise ValueError("orbital height and ellipsoid semi-axes must be positive")
        if self.sweep_axis not in ("x", "y"):
            raise ValueError(f"sweep_axis must be 'x' or 'y', got {self.sweep_axis!r}")

        object.__setattr__(self, "x_rad", x)
        object.__setattr__(self, "y_rad", y)

    @property
    def shape(self) -> tuple[int, int]:
        """Grid array shape ``(ny, nx)``."""
        return (int(self.y_rad.size), int(self.x_rad.size))

    @property
    def orbital_radius_m(self) -> float:
        """Distance ``H = r_eq + h`` from Earth centre to satellite (metres)."""
        return float(self.semi_major_m + self.perspective_height_m)

    @property
    def key(self) -> str:
        """Content SHA-256 hash of grid geometry and satellite parameters."""
        digest = hashlib.sha256()
        digest.update(self.x_rad.tobytes())
        digest.update(self.y_rad.tobytes())
        digest.update(
            f"{self.subsatellite_lon_deg:.6f}:{self.perspective_height_m:.3f}:{self.sweep_axis}".encode()
        )
        return digest.hexdigest()

    @classmethod
    def goes19_east(
        cls,
        x_rad: np.ndarray,
        y_rad: np.ndarray,
        *,
        name: str = "goes19_abi_east",
    ) -> GeosGrid:
        """Construct a GOES-19 (GOES-East, -75 deg) ABI fixed grid."""
        return cls(
            x_rad=x_rad,
            y_rad=y_rad,
            subsatellite_lon_deg=GOES_19_EAST_LON_DEG,
            sweep_axis="x",
            name=name,
        )

    @classmethod
    def goes18_west(
        cls,
        x_rad: np.ndarray,
        y_rad: np.ndarray,
        *,
        name: str = "goes18_abi_west",
    ) -> GeosGrid:
        """Construct a GOES-18 (GOES-West, -137 deg) ABI fixed grid."""
        return cls(
            x_rad=x_rad,
            y_rad=y_rad,
            subsatellite_lon_deg=GOES_18_WEST_LON_DEG,
            sweep_axis="x",
            name=name,
        )

    @classmethod
    def abi_sector(
        cls,
        *,
        satellite: SatelliteName = "goes19",
        x_bounds_rad: tuple[float, float] = (-0.09, 0.03),
        y_bounds_rad: tuple[float, float] = (0.04, 0.13),
        n_x: int = 32,
        n_y: int = 32,
    ) -> GeosGrid:
        """Build a deterministic offline GOES-18/19 ABI sector grid (N-to-S ``y_rad``)."""
        if satellite in ("goes19", "goes_east"):
            subsat = GOES_19_EAST_LON_DEG
            label = "goes19_abi_sector"
        elif satellite in ("goes18", "goes_west"):
            subsat = GOES_18_WEST_LON_DEG
            label = "goes18_abi_sector"
        else:
            raise ValueError(f"unknown satellite {satellite!r}")
        if x_bounds_rad[0] >= x_bounds_rad[1] or y_bounds_rad[0] >= y_bounds_rad[1]:
            raise ValueError("bounds must be strictly ordered (min_rad, max_rad)")
        return cls(
            x_rad=np.linspace(x_bounds_rad[0], x_bounds_rad[1], n_x),
            y_rad=np.linspace(y_bounds_rad[1], y_bounds_rad[0], n_y),
            subsatellite_lon_deg=subsat,
            sweep_axis="x",
            name=label,
        )

    def lon_lat_centers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(lon_deg, lat_deg, on_disk_mask)`` for all fixed-grid pixels."""
        xx, yy = np.meshgrid(self.x_rad, self.y_rad)
        return geos_rad_to_lonlat(
            xx,
            yy,
            subsatellite_lon_deg=self.subsatellite_lon_deg,
            perspective_height_m=self.perspective_height_m,
            semi_major_m=self.semi_major_m,
            semi_minor_m=self.semi_minor_m,
            sweep_axis=self.sweep_axis,
        )

    def viewing_geometry(self) -> GeosViewingGeometry:
        """Compute VZA, VAA, slant range, footprint elongation, and limb stretch."""
        return compute_geos_viewing_geometry(self)


def compute_geos_viewing_geometry(grid: GeosGrid) -> GeosViewingGeometry:
    """Compute exact ellipsoidal viewing geometry and limb-stretching covariates.

    At each on-disk pixel with geodetic coordinates ``(lon, lat)``, evaluates
    the angle between the outward GRS80 surface normal and the unit line-of-sight
    vector toward the geostationary satellite:

    * ``viewing_zenith_deg``: ``arccos(n_hat . v_hat)`` in degrees ``[0, 90]``.
    * ``viewing_azimuth_deg``: clockwise azimuth from local true North ``[0, 360)``.
    * ``footprint_elongation``: radial foreshortening factor ``1 / cos(VZA)``.
    * ``limb_area_stretch``: total ground pixel area inflation
      ``(slant_range / h)^2 / cos(VZA)`` relative to the sub-satellite nadir pixel.
    """
    lon_deg, lat_deg, on_disk = grid.lon_lat_centers()
    shape = grid.shape

    vza_deg = np.full(shape, np.nan, dtype=float)
    vaa_deg = np.full(shape, np.nan, dtype=float)
    slant_m = np.full(shape, np.nan, dtype=float)
    elongation = np.full(shape, np.nan, dtype=float)
    area_stretch = np.full(shape, np.nan, dtype=float)

    if np.any(on_disk):
        a = grid.semi_major_m
        b = grid.semi_minor_m
        h_orb = grid.orbital_radius_m
        e2 = (a**2 - b**2) / (a**2)

        phi = np.deg2rad(lat_deg[on_disk])
        dlon = np.deg2rad(_wrap_lon_deg(lon_deg[on_disk] - grid.subsatellite_lon_deg))

        sin_phi = np.sin(phi)
        cos_phi = np.cos(phi)
        sin_dlon = np.sin(dlon)
        cos_dlon = np.cos(dlon)

        # Geodetic ECEF coordinates in the subsatellite-rotated frame.
        n_prime = a / np.sqrt(1.0 - e2 * sin_phi**2)
        x_e = n_prime * cos_phi * cos_dlon
        y_e = n_prime * cos_phi * sin_dlon
        z_e = n_prime * (1.0 - e2) * sin_phi

        # Vector from ground pixel to satellite at (H, 0, 0).
        vx = h_orb - x_e
        vy = -y_e
        vz = -z_e
        r_s = np.sqrt(vx**2 + vy**2 + vz**2)
        ux, uy, uz = vx / r_s, vy / r_s, vz / r_s

        # Local geodetic outward normal, East, and North unit basis vectors.
        nx, ny, nz = cos_phi * cos_dlon, cos_phi * sin_dlon, sin_phi
        ex, ey = -sin_dlon, cos_dlon
        mx, my, mz = -sin_phi * cos_dlon, -sin_phi * sin_dlon, cos_phi

        cos_vza = np.clip(nx * ux + ny * uy + nz * uz, 0.0, 1.0)
        vza = np.rad2deg(np.arccos(cos_vza))
        v_east = ex * ux + ey * uy
        v_north = mx * ux + my * uy + mz * uz
        vaa = np.rad2deg(np.arctan2(v_east, v_north)) % 360.0

        safe_cos = np.maximum(cos_vza, _MIN_COS_VZA)
        elong = 1.0 / safe_cos
        stretch = ((r_s / grid.perspective_height_m) ** 2) / safe_cos

        vza_deg[on_disk] = vza
        vaa_deg[on_disk] = vaa
        slant_m[on_disk] = r_s
        elongation[on_disk] = elong
        area_stretch[on_disk] = stretch

    off_disk_fraction = float(1.0 - np.mean(on_disk))
    return GeosViewingGeometry(
        on_disk_mask=on_disk,
        viewing_zenith_deg=vza_deg,
        viewing_azimuth_deg=vaa_deg,
        slant_range_m=slant_m,
        footprint_elongation=elongation,
        limb_area_stretch=area_stretch,
        off_disk_fraction=off_disk_fraction,
    )


def regrid_geos(
    field: np.ndarray,
    source: GeosGrid,
    target: GridLike,
    *,
    method: SwathMethod = "nearest",
    vza_max_deg: float | None = None,
    radius_of_influence_m: float | None = None,
    sigmas_m: float | None = None,
    neighbours: int = 8,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> RegridResult:
    """Regrid a GOES-18/19 ABI fixed-grid field onto ``target``.

    Automatically excludes off-disk space pixels and any pixel whose viewing
    zenith angle exceeds ``vza_max_deg`` before KD-tree resampling.
    """
    if vza_max_deg is not None and not (0.0 < vza_max_deg <= 90.0):
        raise ValueError(f"vza_max_deg must lie in (0, 90], got {vza_max_deg}")

    lon_deg, lat_deg, on_disk = source.lon_lat_centers()
    valid = on_disk.copy()
    if vza_max_deg is not None:
        geom = source.viewing_geometry()
        valid = valid & np.isfinite(geom.viewing_zenith_deg) & (
            geom.viewing_zenith_deg <= vza_max_deg
        )
    if src_mask is not None:
        src_mask_arr = np.asarray(src_mask, dtype=bool)
        if src_mask_arr.shape != source.shape:
            raise ValueError(f"src_mask shape {src_mask_arr.shape} != source shape {source.shape}")
        valid = valid & src_mask_arr

    return _resample_curvilinear_pyresample(
        field,
        lon_deg,
        lat_deg,
        valid,
        target,
        method=method,
        radius_of_influence_m=radius_of_influence_m,
        sigmas_m=sigmas_m,
        neighbours=neighbours,
        dst_mask=dst_mask,
    )
