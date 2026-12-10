"""The estates' shared case shape, geometries and exact spherical overlap average.

Every builder of this package (the spectral generator, the MRMS scale-up,
IMERG through Harmony) produces :class:`EstateCase` instances, and
:mod:`terraroute.study.estates.writer` turns them into one schema 0.7
export. The shape is the September writer's ``_PreparedEvent`` made public
and put on :class:`~terraroute.study.operators.geographic.GeoGrid`, so
the library operators regrid it directly (``notes/estates-spec-2026-11-08.md``,
Sections 3 and 5.1).

:func:`spherical_overlap_average` is the exact area-weighted mean of
longitude-latitude boxes on the sphere, the coarsening operator for the
reconstruction and unnested geometries and the reference for the shifted
one. Every Tier B reference is therefore an exact statement independent of
the engine whose candidates it scores.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import xarray as xr

from terraroute.data.products.common import cell_edges, shifted_edges
from terraroute.study.operators.geographic import GeoGrid

Estate = Literal["tier-a", "mrms", "imerg"]
GeometryKind = Literal["shifted", "reconstruction", "unnested"]

_GRID_KINDS: dict[str, tuple[str, str]] = {
    "shifted": ("rectilinear-product-native", "rectilinear-shifted"),
    "reconstruction": ("rectilinear-block-average", "rectilinear-product-native"),
    "unnested": ("rectilinear-overlap-average", "rectilinear-product-native"),
}
_SAFE_ID = re.compile(r"[^a-z0-9-]+")


@dataclass(frozen=True)
class Geometry:
    """How one product field becomes a source and a target, with the 0.6 validity rules.

    ``shifted`` keeps the native grid as the source and moves the target's
    interior edges by half a cell. ``reconstruction`` coarsens ``factor``
    native cells into one source cell, on which nearest and first-order
    conservative are one operator. ``unnested`` lays ``coarse_cells`` source
    cells over every ``factor`` native cells, so the two operators differ.
    """

    kind: GeometryKind
    factor: int = 1
    coarse_cells: int = 1

    def __post_init__(self) -> None:
        if self.kind == "shifted":
            if self.factor != 1 or self.coarse_cells != 1:
                raise ValueError(
                    "shifted geometry keeps the native grid: factor and coarse_cells are 1"
                )
        elif self.kind == "reconstruction":
            if self.factor < 2:
                raise ValueError("reconstruction geometry needs factor >= 2")
            if self.coarse_cells != 1:
                raise ValueError("reconstruction geometry has coarse_cells 1")
        elif self.kind == "unnested":
            if self.coarse_cells < 2 or self.coarse_cells % 2 == 0:
                raise ValueError(
                    "unnested geometry needs an odd coarse_cells >= 3; an even "
                    "count puts native centres on coarse edges and ties nearest"
                )
            if math.gcd(self.factor, self.coarse_cells) != 1:
                raise ValueError(
                    "unnested geometry needs factor and coarse_cells coprime; a "
                    "reducible ratio is another geometry under a new name"
                )
            if self.coarse_cells >= self.factor:
                raise ValueError(
                    "unnested geometry needs coarse_cells smaller than factor so "
                    "the source is coarser than the product"
                )
        else:
            raise ValueError(f"unknown geometry kind {self.kind!r}")

    @property
    def label(self) -> str:
        if self.kind == "shifted":
            return "shifted"
        if self.kind == "reconstruction":
            return f"reconstruction-f{self.factor}"
        return f"unnested-{self.factor}to{self.coarse_cells}"

    @property
    def grid_kinds(self) -> tuple[str, str]:
        """``(src_grid_kind, dst_grid_kind)`` as the label columns name them."""
        return _GRID_KINDS[self.kind]


@dataclass(frozen=True)
class EstateCase:
    """One prepared transformation case: what the writer measures and scores.

    ``coarse`` is the field on ``source`` that a user would hold and every
    method regrids; it is also the only input of the feature columns.
    ``reference`` is the truth on ``target`` and is used only for scoring.
    ``vacuous_methods`` names methods whose prediction is the reference by
    construction; the writer flags their rows rather than dropping them.
    ``attributes`` are written to the pair and to the sidecar as they are.
    """

    estate: Estate
    config_id: str
    family: str
    variable: str
    units: str
    semantics: Literal["intensive", "extensive"]
    source: GeoGrid
    target: GeoGrid
    coarse: np.ndarray
    reference: np.ndarray
    geometry: str
    src_grid_kind: str
    dst_grid_kind: str
    reference_provenance: str
    identity: str
    vacuous_methods: tuple[str, ...] = ()
    attributes: Mapping[str, str | int | float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        coarse = np.ascontiguousarray(self.coarse, dtype=np.float64)
        reference = np.ascontiguousarray(self.reference, dtype=np.float64)
        if coarse.shape != self.source.shape:
            raise ValueError(
                f"coarse has shape {coarse.shape}; the source grid is {self.source.shape}"
            )
        if reference.shape != self.target.shape:
            raise ValueError(
                f"reference has shape {reference.shape}; the target grid is {self.target.shape}"
            )
        if not np.isfinite(reference).any():
            raise ValueError(f"case {self.config_id} has no finite reference cell")
        object.__setattr__(self, "coarse", coarse)
        object.__setattr__(self, "reference", reference)
        object.__setattr__(self, "attributes", dict(self.attributes))

    @property
    def mask(self) -> np.ndarray:
        return np.isfinite(self.reference)

    @property
    def source_resolution_deg(self) -> float:
        return _resolution(self.source)

    @property
    def target_resolution_deg(self) -> float:
        return _resolution(self.target)


def _resolution(grid: GeoGrid) -> float:
    return float(np.median(np.concatenate((np.diff(grid.lat_edges), np.diff(grid.lon_edges)))))


def unnested_edges(native_edges: np.ndarray, factor: int, coarse_cells: int) -> np.ndarray:
    """``coarse_cells`` evenly spaced cells over every ``factor`` native cells (the 0.6 rule)."""
    edges = np.asarray(native_edges, dtype=np.float64)
    runs = (edges.size - 1) // factor
    index = np.arange(runs * coarse_cells + 1) * factor / coarse_cells
    return np.interp(index, np.arange(edges.size), edges)


def axis_overlap_weights(
    source_edges: np.ndarray, target_edges: np.ndarray, *, sine: bool
) -> np.ndarray:
    """Target-by-source overlap shares along one axis; in ``sin(lat)`` for latitude."""
    source = np.deg2rad(source_edges) if sine else np.asarray(source_edges, dtype=np.float64)
    target = np.deg2rad(target_edges) if sine else np.asarray(target_edges, dtype=np.float64)
    lower = np.maximum(target[:-1, None], source[None, :-1])
    upper = np.minimum(target[1:, None], source[None, 1:])
    if sine:
        overlap = np.maximum(np.sin(upper) - np.sin(lower), 0.0)
        extent = np.sin(target[1:]) - np.sin(target[:-1])
    else:
        overlap = np.maximum(upper - lower, 0.0)
        extent = target[1:] - target[:-1]
    weights = overlap / extent[:, None]
    if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-12, rtol=0.0):
        raise ValueError("target grid is not fully covered by the source grid")
    return weights


def spherical_overlap_average(values: np.ndarray, source: GeoGrid, target: GeoGrid) -> np.ndarray:
    """Exact area-weighted mean of ``values`` (cell means on ``source``) over each target box.

    The area of a longitude-latitude box is proportional to its longitude
    span times the difference of the sines of its latitude edges, so the
    weights separate into a longitude overlap share and a sine-of-latitude
    overlap share. A target cell whose support includes a missing source
    cell is NaN; a target that leaves the source raises.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.shape != source.shape:
        raise ValueError(f"values have shape {array.shape}; the source grid is {source.shape}")
    wx = axis_overlap_weights(source.lon_edges, target.lon_edges, sine=False)
    wy = axis_overlap_weights(source.lat_edges, target.lat_edges, sine=True)
    finite = np.isfinite(array)
    numerator = wy @ np.where(finite, array, 0.0) @ wx.T
    support = wy @ finite.astype(np.float64) @ wx.T
    return np.where(np.isclose(support, 1.0, atol=1e-12, rtol=0.0), numerator, np.nan)


def _id_part(value: str) -> str:
    return _SAFE_ID.sub("-", value.strip().lower()).strip("-")


def _canonical(field: xr.DataArray) -> xr.DataArray:
    data = field
    if data.dims != (data["lat"].dims[0], data["lon"].dims[0]):
        data = data.transpose(data["lat"].dims[0], data["lon"].dims[0])
    data = data.rename({data["lat"].dims[0]: "lat", data["lon"].dims[0]: "lon"})
    if data.sizes["lat"] < 2 or data.sizes["lon"] < 2:
        raise ValueError(f"field {dict(data.sizes)} needs at least two cells on each axis")
    for axis in ("lat", "lon"):
        if np.any(np.diff(data[axis].values) < 0):
            data = data.sortby(axis)
    return data


def product_cases(
    *,
    estate: Estate,
    product: str,
    region: str,
    timestamp: datetime,
    field: xr.DataArray,
    units: str,
    variable: str,
    identity: str,
    geometries: Sequence[Geometry],
    family: str,
) -> list[EstateCase]:
    """The cases one cropped product field yields, one per geometry.

    The field is trimmed once, to the least common multiple of the
    geometries' factors on both axes, so every geometry shares the same
    native cells. ``timestamp`` is the observation instant (UTC); the
    config id carries it to the hour.
    """
    data = _canonical(field)
    lcm = 1
    for geometry in geometries:
        lcm = math.lcm(lcm, geometry.factor)
    ny = data.sizes["lat"] - data.sizes["lat"] % lcm
    nx = data.sizes["lon"] - data.sizes["lon"] % lcm
    if ny < lcm or nx < lcm or ny < 2 or nx < 2:
        raise ValueError(f"field {dict(data.sizes)} is too small for factors with lcm {lcm}")
    data = data.isel(lat=slice(0, ny), lon=slice(0, nx))
    native = np.asarray(data.values, dtype=np.float64)
    lat_edges = cell_edges(data["lat"].values)
    lon_edges = cell_edges(data["lon"].values)
    native_grid = GeoGrid(lon_edges, lat_edges)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    timestamp = timestamp.astimezone(UTC)
    stamp = timestamp.strftime("%Y%m%dT%H")
    base_attributes: dict[str, str | int | float] = {
        "product": product,
        "region": region,
        "timestamp": timestamp.isoformat(),
    }
    cases: list[EstateCase] = []
    for geometry in geometries:
        if geometry.kind == "shifted":
            source, target = (
                native_grid,
                GeoGrid(shifted_edges(lon_edges), shifted_edges(lat_edges)),
            )
            coarse = native
            reference = spherical_overlap_average(native, source, target)
            vacuous: tuple[str, ...] = ("conservative",)
        elif geometry.kind == "reconstruction":
            source = GeoGrid(lon_edges[:: geometry.factor], lat_edges[:: geometry.factor])
            target = native_grid
            coarse = spherical_overlap_average(native, native_grid, source)
            reference = native
            vacuous = ()
        else:
            source = GeoGrid(
                unnested_edges(lon_edges, geometry.factor, geometry.coarse_cells),
                unnested_edges(lat_edges, geometry.factor, geometry.coarse_cells),
            )
            target = native_grid
            coarse = spherical_overlap_average(native, native_grid, source)
            reference = native
            vacuous = ()
        attributes = dict(base_attributes, geometry=geometry.label, factor=geometry.factor)
        if geometry.kind == "unnested":
            attributes["coarse_cells"] = geometry.coarse_cells
        src_kind, dst_kind = geometry.grid_kinds
        cases.append(
            EstateCase(
                estate=estate,
                config_id="-".join((_id_part(product), _id_part(region), stamp, geometry.label)),
                family=family,
                variable=variable,
                units=units,
                semantics="extensive",
                source=source,
                target=target,
                coarse=coarse,
                reference=reference,
                geometry=geometry.label,
                src_grid_kind=src_kind,
                dst_grid_kind=dst_kind,
                reference_provenance="product-self-reference",
                identity=identity,
                vacuous_methods=vacuous,
                attributes=attributes,
            )
        )
    return cases
