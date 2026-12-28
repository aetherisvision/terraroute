"""Geographic grids and the library operators that act on them (Phase 1).

ESMF computes the weights; nothing here searches, interpolates or overlaps.
What this module owns is the grid contract, the declared policies, the cache
of built regridders and the measurement of what the library did.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter
from typing import Literal

import numpy as np
import xarray as xr

EARTH_RADIUS_KM = 6371.0088
"""IUGG mean Earth radius. Every area in km2 stated by this module is on this sphere."""

NEAREST_TIE_REL_TOL = 1e-9
"""Two candidate centres tie when the farther is within this relative margin of the nearer."""

METHODS: tuple[str, ...] = ("nearest", "bilinear", "conservative")
Method = Literal["nearest", "bilinear", "conservative"]
EXTENDED_METHODS: tuple[str, ...] = ("nearest", "bilinear", "patch", "bicubic", "conservative")
ExtendedMethod = Literal["nearest", "bilinear", "patch", "bicubic", "conservative"]
MASK_POLICIES: tuple[str, ...] = ("fracarea", "destarea")
MaskPolicy = Literal["fracarea", "destarea"]
TieRule = Literal["per_axis", "great_circle"]

ESMF_METHODS: dict[str, str] = {
    "nearest": "nearest_s2d",
    "bilinear": "bilinear",
    "patch": "patch",
    "bicubic": "patch",
    "conservative": "conservative_normed",
}
"""The ESMF method behind each writer method. Conservative defaults to
``conservative_normed`` (``FRACAREA``), which normalises by the fraction of each
target cell the source covers so a constant field stays constant on partly
covered cells and the writer's support check on a field of ones passes; explicit
``DESTAREA`` (plain ``conservative``) scales those cells by their coverage to
conserve masked extensive integrals. ``bicubic`` aliases ESMF's higher-order
``patch`` recovery operator."""


class EngineUnavailable(ImportError):
    """xESMF or ESMF is not installed in this environment."""


@dataclass(frozen=True)
class GeoGrid:
    """A rectilinear longitude-latitude grid given by its cell edges in degrees.

    Edges are strictly increasing. Latitudes lie in [-90, 90] and the
    longitude span is at most 360 degrees. ``periodic`` says the first and
    last longitude edges are the same meridian, which ESMF's nearest and
    bilinear methods must be told; it requires a span of 360 degrees. Values
    on the grid are cell means indexed ``[lat, lon]``, the ``[y, x]`` layout
    of the September ``RectilinearGrid``, so a writer that built
    ``RectilinearGrid(lon_edges, lat_edges)`` builds ``GeoGrid`` the same way.
    """

    lon_edges: np.ndarray
    lat_edges: np.ndarray
    periodic: bool = False

    def __post_init__(self) -> None:
        for name, edges in (("lon_edges", self.lon_edges), ("lat_edges", self.lat_edges)):
            values = np.asarray(edges, dtype=float)
            if (
                values.ndim != 1
                or len(values) < 2
                or not np.all(np.isfinite(values))
                or np.any(np.diff(values) <= 0)
            ):
                raise ValueError(f"{name} must be a finite, strictly increasing 1-D array")
            object.__setattr__(self, name, values)
        if self.lat_edges[0] < -90.0 or self.lat_edges[-1] > 90.0:
            raise ValueError("lat_edges must lie within [-90, 90] degrees")
        span = self.lon_edges[-1] - self.lon_edges[0]
        if span > 360.0 + 1e-9:
            raise ValueError("lon_edges must span at most 360 degrees")
        if self.periodic and abs(span - 360.0) > 1e-9:
            raise ValueError("a periodic grid must span exactly 360 degrees of longitude")

    @classmethod
    def from_rectilinear(cls, grid, *, periodic: bool = False) -> GeoGrid:
        """Read a September ``RectilinearGrid`` whose x edges are longitudes and y latitudes."""
        return cls(grid.x_edges, grid.y_edges, periodic=periodic)

    @property
    def lon_centers(self) -> np.ndarray:
        return 0.5 * (self.lon_edges[:-1] + self.lon_edges[1:])

    @property
    def lat_centers(self) -> np.ndarray:
        return 0.5 * (self.lat_edges[:-1] + self.lat_edges[1:])

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.lat_edges) - 1, len(self.lon_edges) - 1)

    @property
    def cell_areas_km2(self) -> np.ndarray:
        return spherical_cell_areas(self)

    @property
    def key(self) -> str:
        """Content hash of the grid, the cache key for built weights."""
        digest = hashlib.sha256()
        digest.update(self.lon_edges.tobytes())
        digest.update(self.lat_edges.tobytes())
        digest.update(b"periodic" if self.periodic else b"bounded")
        return digest.hexdigest()

    def to_dataset(self, *, mask: np.ndarray | None = None) -> xr.Dataset:
        """The ``lon, lat, lon_b, lat_b`` Dataset xESMF reads: centres and edges in degrees.

        When ``mask`` is provided, it must match ``self.shape`` with truthy/1
        indicating valid cells and falsy/0 indicating masked cells, matching
        xESMF's ``mask`` convention.
        """
        ds = xr.Dataset(
            coords={
                "lon": (["lon"], self.lon_centers),
                "lat": (["lat"], self.lat_centers),
                "lon_b": (["lon_b"], self.lon_edges),
                "lat_b": (["lat_b"], self.lat_edges),
            }
        )
        if mask is not None:
            ds["mask"] = (["lat", "lon"], _normalize_mask(mask, self.shape, name="mask"))
        return ds


def spherical_cell_areas(grid: GeoGrid, *, radius_km: float = EARTH_RADIUS_KM) -> np.ndarray:
    """Exact areas of the longitude-latitude boxes in km2, indexed ``[lat, lon]``.

    ``R^2 (lon1 - lon0) (sin lat1 - sin lat0)``. ESMF's conservative weights
    use the areas of the polygons whose edges are great circles, which differ
    from these boxes by up to 4e-5 relative at one-degree cells near 47 N
    (plan section 2.2); the writer states which area it reports.
    """
    dlon = np.deg2rad(np.diff(grid.lon_edges))
    dsin = np.diff(np.sin(np.deg2rad(grid.lat_edges)))
    return radius_km**2 * np.outer(dsin, dlon)


def nearest_tie_fraction(source: GeoGrid, target: GeoGrid, *, rule: TieRule = "per_axis") -> float:
    """Share of target cells whose nearest source centre is not unique.

    ``per_axis`` is the rule ``study.features`` plans and the September
    operator used: a target centre is tied when its two nearest source
    columns are equally far in longitude, or its two nearest source rows are
    equally far in latitude. Along one row the ground distance is the degree
    distance times cos(latitude), the same factor for every source column,
    so the test on degrees is the test on the ground.

    ``great_circle`` calls a target centre tied when its two nearest source
    centres by great-circle distance are equally far. The candidates are the
    four cells at the per-axis nearest columns and rows. On a grid shifted
    by half a cell in both axes the column tie survives and the row tie does
    not, because the poleward candidate's longitude offset is shorter on the
    ground; that is the difference decision 6 chooses between.
    """
    lon_tied, lon_near = _axis_ties(source.lon_centers, target.lon_centers, source.periodic)
    lat_tied, lat_near = _axis_ties(source.lat_centers, target.lat_centers, False)
    if rule == "per_axis":
        return float(np.logical_or.outer(lat_tied, lon_tied).mean())
    if rule != "great_circle":
        raise ValueError(f"unknown tie rule: {rule!r}")
    tlat = np.deg2rad(target.lat_centers)[:, None, None]
    tlon = np.deg2rad(target.lon_centers)[None, :, None]
    slat = np.deg2rad(source.lat_centers[lat_near])[:, None, :, None]
    slon = np.deg2rad(source.lon_centers[lon_near])[None, :, None, :]
    distances = _great_circle(tlat[..., None], tlon[..., None], slat, slon)
    distances = np.sort(distances.reshape(*target.shape, -1), axis=-1)
    tied = distances[..., 1] <= distances[..., 0] * (1.0 + NEAREST_TIE_REL_TOL)
    return float(tied.mean())


def _axis_ties(
    source_centers: np.ndarray, target_centers: np.ndarray, periodic: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Per target centre: whether its two nearest source centres tie, and their indices.

    A sorted search. The nearest centre is one of the two that bracket the
    target, and the second nearest is the other bracket or the centre just
    beyond the nearest, so four candidates decide. Periodic distances are
    taken modulo 360 degrees, so a target grid in the 0 to 360 convention
    reads correctly against a source in -180 to 180. Replaces a dense
    target-by-source distance matrix that cost 0.4 GB and 0.7 s per axis at
    the width of the CONUS MRMS grid (ATBD Section 3.2, library equivalents).
    """
    source = np.asarray(source_centers, dtype=float)
    target = np.asarray(target_centers, dtype=float)
    count = len(source)
    if count < 2:
        nearest = np.zeros((len(target), 2), dtype=int)
        return np.zeros(len(target), dtype=bool), nearest
    offsets = np.array([-2, -1, 0, 1])
    if periodic:
        period = 360.0
        folded = source[0] + np.mod(target - source[0], period)
        candidates = (np.searchsorted(source, folded)[:, None] + offsets) % count
        distances = np.abs(source[candidates] - target[:, None])
        distances = np.abs(np.mod(distances + 0.5 * period, period) - 0.5 * period)
    else:
        candidates = np.clip(np.searchsorted(source, target)[:, None] + offsets, 0, count - 1)
        distances = np.abs(source[candidates] - target[:, None])
    for column in range(1, offsets.size):
        repeated = np.any(candidates[:, column : column + 1] == candidates[:, :column], axis=1)
        distances[repeated, column] = np.inf
    order = np.argsort(distances, axis=1, kind="stable")[:, :2]
    nearest = np.take_along_axis(candidates, order, axis=1)
    first = np.take_along_axis(distances, order[:, :1], axis=1)[:, 0]
    second = np.take_along_axis(distances, order[:, 1:2], axis=1)[:, 0]
    return second <= first * (1.0 + NEAREST_TIE_REL_TOL), nearest


def _great_circle(lat1, lon1, lat2, lon2):
    """Central angle between points given in radians (haversine), broadcasting."""
    half = (
        np.sin(0.5 * (lat2 - lat1)) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(0.5 * (lon2 - lon1)) ** 2
    )
    return 2.0 * np.arcsin(np.sqrt(np.clip(half, 0.0, 1.0)))


@dataclass(frozen=True)
class RegridResult:
    """One library call: the target cell means and where the time went."""

    values: np.ndarray
    build_s: float
    apply_s: float
    cached: bool


_REGRIDDERS: dict[tuple[str, str, str], object] = {}
_MASKED_REGRIDDERS: dict[tuple[str, str, str, str, str, str], object] = {}


def clear_regridder_cache() -> None:
    _REGRIDDERS.clear()
    _MASKED_REGRIDDERS.clear()


def _normalize_mask(
    mask: np.ndarray, expected_shape: tuple[int, int], *, name: str = "mask"
) -> np.ndarray:
    """Validate a 2-D validity mask (1/True = valid, 0/False = masked) for xESMF."""
    arr = np.asarray(mask)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} has shape {arr.shape}; expected {expected_shape}")
    if arr.dtype == np.bool_:
        return arr.astype(np.int32)
    numeric = np.asarray(arr, dtype=float)
    if not np.all(np.isfinite(numeric)) or not np.all((numeric == 0.0) | (numeric == 1.0)):
        raise ValueError(f"{name} must contain only boolean or 0/1 validity entries")
    return numeric.astype(np.int32)


def _mask_key(mask: np.ndarray | None, expected_shape: tuple[int, int], *, name: str) -> str:
    if mask is None:
        return "none"
    normalized = _normalize_mask(mask, expected_shape, name=name)
    return hashlib.sha256(normalized.tobytes()).hexdigest()


def _resolve_esmf_method(method: str, mask_policy: MaskPolicy = "fracarea") -> str:
    if method not in ESMF_METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {EXTENDED_METHODS}")
    if mask_policy not in MASK_POLICIES:
        raise ValueError(f"unknown mask_policy {mask_policy!r}; expected one of {MASK_POLICIES}")
    if method == "conservative":
        return "conservative_normed" if mask_policy == "fracarea" else "conservative"
    return ESMF_METHODS[method]


def _engine():
    try:
        return import_module("xesmf")
    except ImportError as error:
        raise EngineUnavailable(
            "the geographic operators need xesmf and esmpy; install the Pixi environment"
        ) from error


def _build(
    method: str,
    source: GeoGrid,
    target: GeoGrid,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
):
    """Declare the policy for one method and let ESMF compute the weights."""
    xe = _engine()
    esmf_method = _resolve_esmf_method(method, mask_policy)
    options: dict[str, object] = {"unmapped_to_nan": True}
    if method == "conservative":
        periodic = False
    else:
        periodic = source.periodic
        if method in ("bilinear", "patch", "bicubic"):
            options["extrap_method"] = None
    return xe.Regridder(
        source.to_dataset(mask=src_mask),
        target.to_dataset(mask=dst_mask),
        esmf_method,
        periodic=periodic,
        **options,
    )


def _regridder(
    method: str,
    source: GeoGrid,
    target: GeoGrid,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> tuple[object, bool]:
    _resolve_esmf_method(method, mask_policy)
    if mask_policy == "fracarea" and src_mask is None and dst_mask is None:
        key = (method, source.key, target.key)
        cached = key in _REGRIDDERS
        if not cached:
            _REGRIDDERS[key] = _build(method, source, target, mask_policy=mask_policy)
        return _REGRIDDERS[key], cached
    src_mkey = _mask_key(src_mask, source.shape, name="src_mask")
    dst_mkey = _mask_key(dst_mask, target.shape, name="dst_mask")
    mkey = (method, mask_policy, source.key, target.key, src_mkey, dst_mkey)
    cached = mkey in _MASKED_REGRIDDERS
    if not cached:
        _MASKED_REGRIDDERS[mkey] = _build(
            method,
            source,
            target,
            mask_policy=mask_policy,
            src_mask=src_mask,
            dst_mask=dst_mask,
        )
    return _MASKED_REGRIDDERS[mkey], cached


def regrid_timed(
    method: ExtendedMethod,
    values: np.ndarray,
    source: GeoGrid,
    target: GeoGrid,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> RegridResult:
    """Apply one method and report weight build and apply times separately.

    Builds cost hundreds of milliseconds and applies a few, so a single
    runtime would change meaning with cache state; ``build_s`` is 0.0 and
    ``cached`` is True when the pair's weights were already built.
    """
    data = np.ascontiguousarray(values, dtype=float)
    if data.shape != source.shape:
        raise ValueError(f"values have shape {data.shape}; the source grid is {source.shape}")
    start = perf_counter()
    regridder, cached = _regridder(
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


def regrid_weights(
    method: ExtendedMethod,
    source: GeoGrid,
    target: GeoGrid,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The weights ESMF built for one method, as ``(rows, cols, values, mapped)``.

    ``rows`` and ``cols`` are flat target and source cell indices in row-major
    ``[lat, lon]`` order, and ``mapped`` has the target's shape. xESMF marks an
    unmapped target cell with a NaN entry in its row (``unmapped_to_nan``).
    Those rows carry no weight here and are False in ``mapped``. Reading the
    matrix costs nothing beyond the build, where one call per source basis
    field costs 1 to 30 ms each.
    """
    regridder, _ = _regridder(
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


def nearest_regrid(
    values: np.ndarray,
    source: GeoGrid,
    target: GeoGrid,
    *,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> np.ndarray:
    """ESMF nearest source to destination; periodic as the source declares; unmapped is NaN."""
    return regrid_timed(
        "nearest", values, source, target, src_mask=src_mask, dst_mask=dst_mask
    ).values


def bilinear_regrid(
    values: np.ndarray,
    source: GeoGrid,
    target: GeoGrid,
    *,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> np.ndarray:
    """ESMF bilinear with no extrapolation, so the half cell outside the source centres is NaN."""
    return regrid_timed(
        "bilinear", values, source, target, src_mask=src_mask, dst_mask=dst_mask
    ).values


def patch_regrid(
    values: np.ndarray,
    source: GeoGrid,
    target: GeoGrid,
    *,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> np.ndarray:
    """ESMF higher-order patch recovery with no extrapolation; unmapped cells are NaN."""
    return regrid_timed(
        "patch", values, source, target, src_mask=src_mask, dst_mask=dst_mask
    ).values


def bicubic_regrid(
    values: np.ndarray,
    source: GeoGrid,
    target: GeoGrid,
    *,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Alias for ESMF higher-order ``patch`` recovery (``bicubic`` in Wave-1 taxonomy)."""
    return regrid_timed(
        "bicubic", values, source, target, src_mask=src_mask, dst_mask=dst_mask
    ).values


def conservative_regrid(
    values: np.ndarray,
    source: GeoGrid,
    target: GeoGrid,
    *,
    mask_policy: MaskPolicy = "fracarea",
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> np.ndarray:
    """ESMF first-order conservative under ``FRACAREA`` (default) or ``DESTAREA`` normalization."""
    return regrid_timed(
        "conservative",
        values,
        source,
        target,
        mask_policy=mask_policy,
        src_mask=src_mask,
        dst_mask=dst_mask,
    ).values


OPERATORS = {
    "nearest": nearest_regrid,
    "bilinear": bilinear_regrid,
    "conservative": conservative_regrid,
}
"""The Tier B writer's registry shape: method name to ``(values, source, target)``."""

EXTENDED_OPERATORS = {
    "nearest": nearest_regrid,
    "bilinear": bilinear_regrid,
    "patch": patch_regrid,
    "bicubic": bicubic_regrid,
    "conservative": conservative_regrid,
}
"""Wave-1 operator registry including ESMF higher-order ``patch`` / ``bicubic``."""


def engine_versions() -> dict[str, str]:
    """Installed versions of the engines, recorded in every manifest the operators feed."""
    out: dict[str, str] = {}
    for name in ("xesmf", "esmpy", "pyresample"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "absent"
    return out
