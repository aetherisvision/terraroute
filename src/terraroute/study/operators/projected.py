"""Projected grids (LCC, Polar Stereographic) and NCEP spherical-Earth datum policy.

This module extends TerraRoute's horizontal operators beyond rectilinear
longitude-latitude grids to ``pyproj``-backed projected grids—specifically NOAA
HRRR (3 km Lambert Conformal Conic on the NCEP sphere ``R = 6,371,229 m``) and
NCEP Stage IV HRAP (~4.7625 km Polar Stereographic on the HRAP sphere
``R = 6,371,200 m`` or ``6,371,229 m``).

NCEP GRIB2 spherical-Earth datum policy:
    Meteorological GRIB2 grids define coordinates on a spherical Earth
    (Code Table 3.2 values 1 and 6). Passing spherical coordinates through a
    naive geocentric sphere-to-WGS-84 datum shift (``+towgs84=0,0,0`` or 3-D
    Cartesian ellipsoid conversion) introduces a systematic ~18.5 km
    (~0.166 deg) latitude shift near 60 N (and ~21.4 km near 45 N). Enforcing
    ``+nadgrids=@null`` preserves the spherical geographic latitude/longitude
    identically (< 1 m against analytic Snyder spherical equations) and refuses
    silent datum conflation unless explicitly authorized.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from importlib import import_module
from time import perf_counter
from typing import Literal

import numpy as np
import xarray as xr

from terraroute.study.operators.geographic import (
    EngineUnavailable,
    ExtendedMethod,
    GeoGrid,
    MaskPolicy,
    RegridResult,
    _engine,
    _mask_key,
    _normalize_mask,
    _resolve_esmf_method,
)

NCEP_SPHERE_RADIUS_M = 6371229.0
"""GRIB2 Code Table 3.2 value 6 spherical Earth radius in metres (NOAA HRRR)."""

HRAP_SPHERE_RADIUS_M = 6371200.0
"""GRIB2 Code Table 3.2 value 1 spherical Earth radius in metres (NCEP Stage IV HRAP)."""

DEFAULT_DATUM_TOLERANCE_M = 1.0
"""Maximum permitted coordinate mismatch against NCEP spherical reference grids (metres)."""

SPHERE_TO_WGS84_SHIFT_THRESHOLD_M = 1000.0
"""Threshold (metres) above which a naive sphere-to-WGS-84 datum shift is flagged."""

ProjectionFamily = Literal["lcc", "polar_stereographic", "other"]
DatumPolicy = Literal["nadgrids_null", "explicit_transform", "refuse"]

_WGS84_A_M = 6378137.0
_WGS84_INV_F = 298.257223563

_TOWGS84_RE = re.compile(r"\+towgs84(?:=|\s|$)", re.IGNORECASE)
_WGS84_DATUM_RE = re.compile(r"\+(?:datum|ellps)=wgs84\b", re.IGNORECASE)
_NADGRIDS_NULL_RE = re.compile(r"\+nadgrids=@null\b", re.IGNORECASE)
_RADIUS_A_RE = re.compile(r"\+a=([0-9]+(?:\.[0-9]+)?)")
_RADIUS_B_RE = re.compile(r"\+b=([0-9]+(?:\.[0-9]+)?)")
_RADIUS_R_RE = re.compile(r"\+R=([0-9]+(?:\.[0-9]+)?)")


class DatumMismatchError(ValueError):
    """Raised when a spherical-Earth CRS risks silent datum conflation with WGS-84."""


@dataclass(frozen=True)
class DatumShiftReport:
    """Quantified displacement between spherical ``+nadgrids=@null`` and geocentric WGS-84."""

    max_shift_m: float
    mean_shift_m: float
    max_lat_shift_deg: float
    reference_lat_deg: float
    shift_detected: bool
    policy: str
    detail: str


def _pyproj():
    try:
        return import_module("pyproj")
    except ImportError as error:
        raise EngineUnavailable(
            "projected operators require pyproj; install the Pixi environment"
        ) from error


def _extract_sphere_radius(proj4: str) -> float | None:
    """Return the spherical Earth radius in metres if ``proj4`` specifies a sphere."""
    r_match = _RADIUS_R_RE.search(proj4)
    if r_match:
        return float(r_match.group(1))
    a_match = _RADIUS_A_RE.search(proj4)
    b_match = _RADIUS_B_RE.search(proj4)
    if a_match and b_match:
        a_val = float(a_match.group(1))
        b_val = float(b_match.group(1))
        if math.isclose(a_val, b_val, rel_tol=0.0, abs_tol=1e-6):
            return a_val
    return None


def _great_circle_distance_m(
    lon1_deg: np.ndarray,
    lat1_deg: np.ndarray,
    lon2_deg: np.ndarray,
    lat2_deg: np.ndarray,
    *,
    radius_m: float = NCEP_SPHERE_RADIUS_M,
) -> np.ndarray:
    """Spherical great-circle separation in metres (haversine)."""
    lon1 = np.deg2rad(lon1_deg)
    lat1 = np.deg2rad(lat1_deg)
    lon2 = np.deg2rad(lon2_deg)
    lat2 = np.deg2rad(lat2_deg)
    half = (
        np.sin(0.5 * (lat2 - lat1)) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(0.5 * (lon2 - lon1)) ** 2
    )
    return 2.0 * radius_m * np.arcsin(np.sqrt(np.clip(half, 0.0, 1.0)))


def _strip_datum_tokens(proj4: str) -> str:
    """Remove ``+nadgrids=@null`` and ``+towgs84=...`` tokens for pipeline construction."""
    tokens = proj4.split()
    kept = [
        tok
        for tok in tokens
        if not tok.lower().startswith("+nadgrids=") and not tok.lower().startswith("+towgs84=")
    ]
    return " ".join(kept)


def check_proj4_datum_policy(
    proj4: str,
    *,
    earth_radius_m: float | None,
    datum_policy: DatumPolicy,
) -> None:
    """Enforce the NCEP spherical-Earth datum contract on a PROJ.4 definition.

    Raises ``DatumMismatchError`` when a spherical projection embeds a
    geocentric ``+towgs84`` shift or conflates a spherical radius with the
    WGS-84 ellipsoid without explicit authorization, or when ``+nadgrids=@null``
    is missing under ``datum_policy='nadgrids_null'``.
    """
    if datum_policy not in ("nadgrids_null", "explicit_transform", "refuse"):
        raise ValueError(
            f"unknown datum_policy {datum_policy!r}; "
            "expected 'nadgrids_null', 'explicit_transform', or 'refuse'"
        )
    has_towgs84 = bool(_TOWGS84_RE.search(proj4))
    has_wgs84_datum = bool(_WGS84_DATUM_RE.search(proj4))
    has_null_grid = bool(_NADGRIDS_NULL_RE.search(proj4))
    inferred_sphere = _extract_sphere_radius(proj4)
    is_sphere = earth_radius_m is not None or inferred_sphere is not None

    if is_sphere and (has_towgs84 or has_wgs84_datum):
        if datum_policy != "explicit_transform":
            raise DatumMismatchError(
                "spherical-Earth PROJ.4 definition triggers a naive sphere-to-WGS-84 datum "
                "shift (~18 km near 60 N via +towgs84 / WGS-84 ellipsoid conflation); "
                "enforce '+nadgrids=@null' or set datum_policy='explicit_transform'"
            )
    if is_sphere and not has_null_grid and datum_policy in ("nadgrids_null", "refuse"):
        raise DatumMismatchError(
            "NCEP spherical-Earth CRS must explicitly declare '+nadgrids=@null' under "
            f"datum_policy={datum_policy!r} to prevent silent sphere-to-WGS-84 datum shifts"
        )


def detect_sphere_wgs84_datum_shift(
    grid_or_proj4: ProjectedGrid | str,
    *,
    lon_deg: np.ndarray | float | None = None,
    lat_deg: np.ndarray | float | None = None,
    sphere_radius_m: float | None = None,
    threshold_m: float = SPHERE_TO_WGS84_SHIFT_THRESHOLD_M,
) -> DatumShiftReport:
    """Measure the coordinate shift caused by naive geocentric sphere-to-WGS-84 conversion.

    Compares the NCEP ``+nadgrids=@null`` spherical geographic coordinates against
    a naive 3-D geocentric sphere-to-WGS-84 ellipsoid conversion (equivalent to
    ``+towgs84=0,0,0`` or ``+proj=cart +a=R +b=R -> +inv +proj=cart +ellps=WGS84``).
    Near 60 N this produces a ~18.5 km (~0.166 deg) latitude shift; near 45 N
    it reaches ~21.4 km (~0.192 deg).
    """
    pyproj = _pyproj()
    if isinstance(grid_or_proj4, ProjectedGrid):
        proj4 = grid_or_proj4.proj4
        radius = sphere_radius_m or grid_or_proj4.earth_radius_m or _extract_sphere_radius(proj4)
        if lon_deg is None or lat_deg is None:
            lons, lats = grid_or_proj4.lon_lat_centers()
        else:
            lons = np.asarray(lon_deg, dtype=float)
            lats = np.asarray(lat_deg, dtype=float)
        policy = grid_or_proj4.datum_policy
    else:
        proj4 = grid_or_proj4
        radius = sphere_radius_m or _extract_sphere_radius(proj4)
        if lon_deg is None or lat_deg is None:
            lons = np.array([-97.5], dtype=float)
            lats = np.array([60.0], dtype=float)
        else:
            lons = np.asarray(lon_deg, dtype=float)
            lats = np.asarray(lat_deg, dtype=float)
        policy = "nadgrids_null" if _NADGRIDS_NULL_RE.search(proj4) else "unspecified"

    if radius is None:
        return DatumShiftReport(
            max_shift_m=0.0,
            mean_shift_m=0.0,
            max_lat_shift_deg=0.0,
            reference_lat_deg=float(np.mean(lats)),
            shift_detected=False,
            policy=policy,
            detail="CRS is not spherical; no sphere-to-WGS-84 datum shift applies.",
        )

    base_proj = _strip_datum_tokens(proj4)
    sphere_ll = pyproj.CRS.from_proj4(f"+proj=longlat +a={radius} +b={radius} +no_defs")
    proj_crs = pyproj.CRS.from_proj4(f"{base_proj} +nadgrids=@null")
    wgs84 = pyproj.CRS.from_epsg(4326)

    # Forward project reference spherical (lon, lat) -> (x, y) on the NCEP sphere.
    fwd = pyproj.Transformer.from_crs(sphere_ll, proj_crs, always_xy=True)
    x_m, y_m = fwd.transform(lons, lats)

    # Inverse 1: NCEP +nadgrids=@null policy (true spherical geographic coordinates).
    inv_null = pyproj.Transformer.from_crs(proj_crs, wgs84, always_xy=True)
    lon_null, lat_null = inv_null.transform(x_m, y_m)

    # Inverse 2: naive geocentric sphere-to-WGS-84 conversion (+towgs84=0,0,0).
    naive_crs = pyproj.CRS.from_proj4(f"{base_proj} +towgs84=0,0,0")
    inv_naive = pyproj.Transformer.from_crs(naive_crs, wgs84, always_xy=True)
    lon_naive, lat_naive = inv_naive.transform(x_m, y_m)

    shifts_m = _great_circle_distance_m(
        np.asarray(lon_null, dtype=float),
        np.asarray(lat_null, dtype=float),
        np.asarray(lon_naive, dtype=float),
        np.asarray(lat_naive, dtype=float),
        radius_m=radius,
    )
    lat_diffs = np.abs(np.asarray(lat_naive, dtype=float) - np.asarray(lat_null, dtype=float))
    max_idx = int(np.argmax(shifts_m))
    max_shift_m = float(np.ravel(shifts_m)[max_idx])
    mean_shift_m = float(np.mean(shifts_m))
    max_lat_shift_deg = float(np.ravel(lat_diffs)[max_idx])
    ref_lat_deg = float(np.ravel(np.asarray(lat_null, dtype=float))[max_idx])
    detected = max_shift_m >= threshold_m
    detail = (
        f"naive sphere-to-WGS-84 geocentric shift is {max_shift_m / 1000.0:.2f} km "
        f"({max_lat_shift_deg:.4f} deg) at lat {ref_lat_deg:.2f} N "
        f"(sphere R={radius:.1f} m vs WGS-84 ellipsoid)"
    )
    return DatumShiftReport(
        max_shift_m=max_shift_m,
        mean_shift_m=mean_shift_m,
        max_lat_shift_deg=max_lat_shift_deg,
        reference_lat_deg=ref_lat_deg,
        shift_detected=detected,
        policy=policy,
        detail=detail,
    )


def validate_datum_policy(
    proj4: str,
    *,
    datum_policy: DatumPolicy = "refuse",
    sample_lon_deg: float = -97.5,
    sample_lat_deg: float = 60.0,
    threshold_m: float = SPHERE_TO_WGS84_SHIFT_THRESHOLD_M,
) -> DatumShiftReport:
    """Validate a PROJ.4 string's spherical datum policy and fail closed on conflation.

    Detects the ~18 km naive sphere-to-WGS-84 shift and raises
    ``DatumMismatchError`` unless ``+nadgrids=@null`` is enforced or
    ``datum_policy='explicit_transform'`` is declared.
    """
    radius = _extract_sphere_radius(proj4)
    report = detect_sphere_wgs84_datum_shift(
        proj4,
        lon_deg=sample_lon_deg,
        lat_deg=sample_lat_deg,
        sphere_radius_m=radius,
        threshold_m=threshold_m,
    )
    has_towgs84 = bool(_TOWGS84_RE.search(proj4))
    has_wgs84 = bool(_WGS84_DATUM_RE.search(proj4))
    has_null_grid = bool(_NADGRIDS_NULL_RE.search(proj4))

    if radius is not None and (has_towgs84 or has_wgs84 or not has_null_grid):
        if datum_policy != "explicit_transform":
            raise DatumMismatchError(
                f"refusing silent sphere-to-WGS-84 datum conflation: {report.detail}. "
                "Add '+nadgrids=@null' or explicitly authorize with "
                "datum_policy='explicit_transform'."
            )
    return report


_COORD_CACHE: dict[
    str,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
] = {}


def _clear_coord_cache() -> None:
    _COORD_CACHE.clear()


@dataclass(frozen=True)
class ProjectedGrid:
    """A regular projected grid defined by 1-D metre cell edges and a ``pyproj`` CRS.

    Arrays on the grid are indexed ``[y, x]`` with shape ``(ny, nx)`` where
    ``ny = len(y_edges) - 1`` and ``nx = len(x_edges) - 1``. Cell centres and
    corners are transformed to geographic ``(lon, lat)`` arrays via ``pyproj``
    under the declared ``datum_policy`` so ESMF/xESMF builds exact curvilinear
    weights on the sphere.
    """

    x_edges: np.ndarray
    y_edges: np.ndarray
    proj4: str
    projection_family: ProjectionFamily = "other"
    earth_radius_m: float | None = None
    datum_policy: DatumPolicy = "nadgrids_null"
    uv_relative_to_grid: bool = False
    name: str = ""

    def __post_init__(self) -> None:
        for attr, edges in (("x_edges", self.x_edges), ("y_edges", self.y_edges)):
            values = np.asarray(edges, dtype=float)
            if (
                values.ndim != 1
                or len(values) < 2
                or not np.all(np.isfinite(values))
                or np.any(np.diff(values) <= 0)
            ):
                raise ValueError(f"{attr} must be a finite, strictly increasing 1-D array")
            object.__setattr__(self, attr, values)
        if not isinstance(self.proj4, str) or not self.proj4.strip():
            raise ValueError("proj4 must be a non-empty PROJ.4 string")
        inferred_r = _extract_sphere_radius(self.proj4)
        if self.earth_radius_m is None and inferred_r is not None:
            object.__setattr__(self, "earth_radius_m", inferred_r)
        elif self.earth_radius_m is not None:
            if not np.isfinite(self.earth_radius_m) or self.earth_radius_m <= 0.0:
                raise ValueError("earth_radius_m must be positive and finite")
        check_proj4_datum_policy(
            self.proj4,
            earth_radius_m=self.earth_radius_m,
            datum_policy=self.datum_policy,
        )
        # Validate CRS parses cleanly via pyproj.
        pyproj = _pyproj()
        pyproj.CRS.from_proj4(self.proj4)

    @classmethod
    def hrrr_lcc(
        cls,
        nx: int,
        ny: int,
        *,
        i_start: int = 0,
        j_start: int = 0,
        dx_m: float = 3000.0,
        dy_m: float = 3000.0,
        lon1_deg: float = -122.719528,
        lat1_deg: float = 21.138123,
        lat_1: float = 38.5,
        lat_2: float = 38.5,
        lat_0: float = 38.5,
        lon_0: float = -97.5,
        earth_radius_m: float = NCEP_SPHERE_RADIUS_M,
        datum_policy: DatumPolicy = "nadgrids_null",
        uv_relative_to_grid: bool = True,
        name: str = "hrrr_lcc_3km",
    ) -> ProjectedGrid:
        """Build a NOAA HRRR 3 km Lambert Conformal Conic grid (or sub-domain slice).

        Matches NCEP GRIB2 Grid Definition Template 3.30 on the spherical Earth
        ``R = 6,371,229 m`` with ``+nadgrids=@null`` and ``uvRelativeToGrid = 1``.
        ``(lon1_deg, lat1_deg)`` is the SW cell centre ``(j=0, i=0)``; ``i_start``
        and ``j_start`` select a deterministic sub-window without live GRIB2 I/O.
        """
        if nx < 1 or ny < 1:
            raise ValueError("nx and ny must be at least 1")
        if dx_m <= 0.0 or dy_m <= 0.0:
            raise ValueError("dx_m and dy_m must be positive")
        pyproj = _pyproj()
        proj4 = (
            f"+proj=lcc +lat_1={lat_1} +lat_2={lat_2} +lat_0={lat_0} +lon_0={lon_0} "
            f"+a={earth_radius_m} +b={earth_radius_m} +nadgrids=@null +units=m +no_defs"
        )
        sphere_ll = pyproj.CRS.from_proj4(
            f"+proj=longlat +a={earth_radius_m} +b={earth_radius_m} +no_defs"
        )
        crs = pyproj.CRS.from_proj4(proj4)
        fwd = pyproj.Transformer.from_crs(sphere_ll, crs, always_xy=True)
        x0_center, y0_center = fwd.transform(lon1_deg, lat1_deg)
        x_edges = x0_center + dx_m * (i_start + np.arange(nx + 1, dtype=float) - 0.5)
        y_edges = y0_center + dy_m * (j_start + np.arange(ny + 1, dtype=float) - 0.5)
        return cls(
            x_edges=x_edges,
            y_edges=y_edges,
            proj4=proj4,
            projection_family="lcc",
            earth_radius_m=earth_radius_m,
            datum_policy=datum_policy,
            uv_relative_to_grid=uv_relative_to_grid,
            name=name,
        )

    @classmethod
    def stage4_polar_stereographic(
        cls,
        nx: int,
        ny: int,
        *,
        i_start: int = 0,
        j_start: int = 0,
        dx_m: float = 4762.5,
        dy_m: float = 4762.5,
        lon1_deg: float = -119.023,
        lat1_deg: float = 23.117,
        lat_0: float = 90.0,
        lat_ts: float = 60.0,
        lon_0: float = -105.0,
        earth_radius_m: float = HRAP_SPHERE_RADIUS_M,
        datum_policy: DatumPolicy = "nadgrids_null",
        uv_relative_to_grid: bool = True,
        name: str = "stage4_hrap_4km",
    ) -> ProjectedGrid:
        """Build an NCEP Stage IV HRAP Polar Stereographic grid (or sub-domain slice).

        Matches NCEP GRIB2 Grid Definition Template 3.20 (true scale at 60 N,
        orienting meridian -105 E, ``dx = dy = 4,762.5 m`` at 60 N) on the
        spherical Earth ``R = 6,371,200 m`` (or ``6,371,229 m`` when requested)
        with ``+nadgrids=@null``.
        """
        if nx < 1 or ny < 1:
            raise ValueError("nx and ny must be at least 1")
        if dx_m <= 0.0 or dy_m <= 0.0:
            raise ValueError("dx_m and dy_m must be positive")
        pyproj = _pyproj()
        proj4 = (
            f"+proj=stere +lat_0={lat_0} +lat_ts={lat_ts} +lon_0={lon_0} "
            f"+a={earth_radius_m} +b={earth_radius_m} +nadgrids=@null +units=m +no_defs"
        )
        sphere_ll = pyproj.CRS.from_proj4(
            f"+proj=longlat +a={earth_radius_m} +b={earth_radius_m} +no_defs"
        )
        crs = pyproj.CRS.from_proj4(proj4)
        fwd = pyproj.Transformer.from_crs(sphere_ll, crs, always_xy=True)
        x0_center, y0_center = fwd.transform(lon1_deg, lat1_deg)
        x_edges = x0_center + dx_m * (i_start + np.arange(nx + 1, dtype=float) - 0.5)
        y_edges = y0_center + dy_m * (j_start + np.arange(ny + 1, dtype=float) - 0.5)
        return cls(
            x_edges=x_edges,
            y_edges=y_edges,
            proj4=proj4,
            projection_family="polar_stereographic",
            earth_radius_m=earth_radius_m,
            datum_policy=datum_policy,
            uv_relative_to_grid=uv_relative_to_grid,
            name=name,
        )

    @property
    def x_centers(self) -> np.ndarray:
        return 0.5 * (self.x_edges[:-1] + self.x_edges[1:])

    @property
    def y_centers(self) -> np.ndarray:
        return 0.5 * (self.y_edges[:-1] + self.y_edges[1:])

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.y_edges) - 1, len(self.x_edges) - 1)

    @property
    def crs(self):
        pyproj = _pyproj()
        return pyproj.CRS.from_proj4(self.proj4)

    @property
    def geographic_crs(self):
        pyproj = _pyproj()
        if self.earth_radius_m is not None and self.datum_policy == "nadgrids_null":
            return pyproj.CRS.from_proj4(
                f"+proj=longlat +a={self.earth_radius_m} +b={self.earth_radius_m} +no_defs"
            )
        return pyproj.CRS.from_epsg(4326)

    @property
    def key(self) -> str:
        """Content hash of the projected grid, the cache key for coordinates and weights."""
        digest = hashlib.sha256()
        digest.update(self.x_edges.tobytes())
        digest.update(self.y_edges.tobytes())
        digest.update(self.proj4.encode("utf-8"))
        digest.update(self.datum_policy.encode("utf-8"))
        return digest.hexdigest()

    def _compute_geometry(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cache_key = self.key
        cached = _COORD_CACHE.get(cache_key)
        if cached is not None:
            return cached
        pyproj = _pyproj()
        crs = self.crs
        wgs84 = pyproj.CRS.from_epsg(4326)
        inv = pyproj.Transformer.from_crs(crs, wgs84, always_xy=True)

        xc, yc = np.meshgrid(self.x_centers, self.y_centers)
        xe, ye = np.meshgrid(self.x_edges, self.y_edges)
        lon_c, lat_c = inv.transform(xc, yc)
        lon_b, lat_b = inv.transform(xe, ye)
        lon_c = np.asarray(lon_c, dtype=float)
        lat_c = np.asarray(lat_c, dtype=float)
        lon_b = np.asarray(lon_b, dtype=float)
        lat_b = np.asarray(lat_b, dtype=float)

        proj = pyproj.Proj(crs)
        factors = proj.get_factors(lon_c, lat_c)
        convergence = np.asarray(factors.meridian_convergence, dtype=float)
        areal_scale = np.asarray(factors.areal_scale, dtype=float)
        linear_scale = np.asarray(factors.meridional_scale, dtype=float)

        result = (lon_c, lat_c, lon_b, lat_b, convergence, areal_scale, linear_scale)
        _COORD_CACHE[cache_key] = result
        return result

    def lon_lat_centers(self) -> tuple[np.ndarray, np.ndarray]:
        """2-D cell-centre ``(lon_deg, lat_deg)`` arrays of shape ``(ny, nx)``."""
        lon_c, lat_c, *_ = self._compute_geometry()
        return lon_c.copy(), lat_c.copy()

    def lon_lat_corners(self) -> tuple[np.ndarray, np.ndarray]:
        """2-D cell-corner ``(lon_b_deg, lat_b_deg)`` arrays of shape ``(ny + 1, nx + 1)``."""
        _, _, lon_b, lat_b, *_ = self._compute_geometry()
        return lon_b.copy(), lat_b.copy()

    def meridian_convergence_deg(self) -> np.ndarray:
        """2-D meridian convergence angle in degrees (CCW from grid-x to true East)."""
        return self._compute_geometry()[4].copy()

    def areal_scale_factors(self) -> np.ndarray:
        """2-D map-projection Jacobian areal scale factor ``J = dA_map / dA_earth``."""
        return self._compute_geometry()[5].copy()

    def map_scale_factors(self) -> np.ndarray:
        """2-D conformal linear map scale factor ``m = ds_map / ds_earth``."""
        return self._compute_geometry()[6].copy()

    @property
    def cell_areas_km2(self) -> np.ndarray:
        """True Earth surface cell areas in km2, dividing map box area by Jacobian ``J``."""
        dx = np.diff(self.x_edges)
        dy = np.diff(self.y_edges)
        map_area_m2 = np.outer(dy, dx)
        areal_scale = self._compute_geometry()[5]
        return (map_area_m2 / areal_scale) * 1e-6

    def to_dataset(self, *, mask: np.ndarray | None = None) -> xr.Dataset:
        """Curvilinear ``lon, lat, lon_b, lat_b`` Dataset for ESMF/xESMF regridding."""
        lon_c, lat_c, lon_b, lat_b, *_ = self._compute_geometry()
        ds = xr.Dataset(
            coords={
                "lon": (["y", "x"], lon_c),
                "lat": (["y", "x"], lat_c),
                "lon_b": (["y_b", "x_b"], lon_b),
                "lat_b": (["y_b", "x_b"], lat_b),
            }
        )
        if mask is not None:
            ds["mask"] = (["y", "x"], _normalize_mask(mask, self.shape, name="mask"))
        return ds


GridLike = GeoGrid | ProjectedGrid


_PROJECTED_REGRIDDERS: dict[tuple[str, str, str, str, str, str], object] = {}


def clear_projected_regridder_cache() -> None:
    """Clear cached curvilinear/projected ESMF regridders and cached grid geometry."""
    _PROJECTED_REGRIDDERS.clear()
    _clear_coord_cache()


def _grid_is_periodic(grid: GridLike) -> bool:
    return bool(isinstance(grid, GeoGrid) and grid.periodic)


def _build_projected_regridder(
    method: str,
    source: GridLike,
    target: GridLike,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
):
    xe = _engine()
    esmf_method = _resolve_esmf_method(method, mask_policy)
    options: dict[str, object] = {"unmapped_to_nan": True}
    if method == "conservative":
        periodic = False
    else:
        periodic = _grid_is_periodic(source)
        if method in ("bilinear", "patch", "bicubic"):
            options["extrap_method"] = None
    return xe.Regridder(
        source.to_dataset(mask=src_mask),
        target.to_dataset(mask=dst_mask),
        esmf_method,
        periodic=periodic,
        **options,
    )


def _projected_regridder(
    method: str,
    source: GridLike,
    target: GridLike,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> tuple[object, bool]:
    _resolve_esmf_method(method, mask_policy)
    src_mkey = _mask_key(src_mask, source.shape, name="src_mask")
    dst_mkey = _mask_key(dst_mask, target.shape, name="dst_mask")
    key = (method, mask_policy, source.key, target.key, src_mkey, dst_mkey)
    cached = key in _PROJECTED_REGRIDDERS
    if not cached:
        _PROJECTED_REGRIDDERS[key] = _build_projected_regridder(
            method,
            source,
            target,
            mask_policy=mask_policy,
            src_mask=src_mask,
            dst_mask=dst_mask,
        )
    return _PROJECTED_REGRIDDERS[key], cached


def regrid_projected_timed(
    method: ExtendedMethod,
    values: np.ndarray,
    source: GridLike,
    target: GridLike,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> RegridResult:
    """Regrid between any ``GeoGrid`` / ``ProjectedGrid`` pair and report build/apply times."""
    data = np.ascontiguousarray(values, dtype=float)
    if data.shape != source.shape:
        raise ValueError(f"values have shape {data.shape}; the source grid is {source.shape}")
    start = perf_counter()
    regridder, cached = _projected_regridder(
        method,
        source,
        target,
        mask_policy=mask_policy,
        src_mask=src_mask,
        dst_mask=dst_mask,
    )
    build_s = 0.0 if cached else perf_counter() - start
    start = perf_counter()
    out = np.asarray(regridder(data), dtype=float)
    apply_s = perf_counter() - start
    return RegridResult(out, build_s, apply_s, cached)


def regrid_projected(
    method: ExtendedMethod,
    values: np.ndarray,
    source: GridLike,
    target: GridLike,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Regrid ``values`` across projected or geographic grids via ESMF/xESMF."""
    return regrid_projected_timed(
        method,
        values,
        source,
        target,
        mask_policy=mask_policy,
        src_mask=src_mask,
        dst_mask=dst_mask,
    ).values


def regrid_projected_weights(
    method: ExtendedMethod,
    source: GridLike,
    target: GridLike,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return sparse ESMF weights ``(rows, cols, values, mapped)`` for any grid pair."""
    regridder, _ = _projected_regridder(
        method,
        source,
        target,
        mask_policy=mask_policy,
        src_mask=src_mask,
        dst_mask=dst_mask,
    )
    matrix = regridder.weights.data
    rows, cols = matrix.coords
    unmapped = np.zeros(matrix.shape[0], dtype=bool)
    unmapped[rows[np.isnan(matrix.data)]] = True
    keep = ~unmapped[rows]
    return rows[keep], cols[keep], matrix.data[keep], ~unmapped.reshape(target.shape)
