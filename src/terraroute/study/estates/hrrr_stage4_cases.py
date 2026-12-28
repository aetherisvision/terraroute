"""Wave-1 NOAA HRRR and NCEP Stage IV case builders & sharded Schema 0.8 writer.

Builds :class:`~terraroute.study.estates.cases.EstateCase` collections for:

* **NOAA HRRR** (3 km LCC on the NCEP sphere ``R = 6,371,229 m`` with
  ``+nadgrids=@null``): rotated Earth-relative 10-m horizontal wind vectors
  (``semantics="vector"``, ``uvRelativeToGrid = 1``) and surface downward
  shortwave radiation ``DSWRF`` (``semantics="flux_extensive"``).
* **NCEP Stage IV HRAP** (4.7625 km Polar Stereographic on the HRAP sphere
  ``R = 6,371,200 m`` with ``+nadgrids=@null``): hourly accumulated
  precipitation (``semantics="flux_extensive"``, ``units="mm"``).

Every entrypoint validates the spatial window and UTC timestamp against
:class:`~terraroute.study.holdout_wave1.Wave1HoldoutGuard` before fetching or
constructing any case, stratifies all-dry/flat scenes (``std(coarse) < eps``)
separately from active synoptic weather events, and writes sharded Schema 0.8
estates strictly below :data:`~terraroute.data.contract.MAX_ESTATE_OBJECTS`
(``500`` objects).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from terraroute.data.contract import MAX_ESTATE_OBJECTS
from terraroute.data.products.common import SpatialWindow, shifted_edges
from terraroute.data.products.hrrr_stage4 import (
    DEFAULT_COALESCE_GAP_BYTES,
    DEFAULT_FLAT_STD_EPS,
    DEFAULT_HRRR_TARGETS,
    DEFAULT_WET_THRESHOLD_MM,
    FieldQCReport,
    HRRRBundle,
    HRRRVariableSpec,
    Opener,
    RangeOpener,
    Stage4Field,
    build_stage4_url,
    classify_field_activity,
    classify_vector_activity,
    decode_hrrr_grib2_messages,
    decode_stage4_grib2,
    fetch_hrrr_subset,
    fetch_stage4,
)
from terraroute.study.estates.cases import (
    WAVE1_GEOMETRIES,
    EstateCase,
    Geometry,
    spherical_overlap_average,
    unnested_edges,
)
from terraroute.study.estates.mrms_scaleup import family
from terraroute.study.estates.writer import SCHEMA_VERSION_08, EstateWriter
from terraroute.study.holdout_wave1 import Wave1HoldoutGuard
from terraroute.study.operators.geographic import GeoGrid
from terraroute.study.operators.projected import (
    ProjectedGrid,
    check_proj4_datum_policy,
    validate_datum_policy,
)

HRRR_WAVE1_GEOMETRIES: tuple[Geometry, ...] = WAVE1_GEOMETRIES
STAGE4_WAVE1_GEOMETRIES: tuple[Geometry, ...] = WAVE1_GEOMETRIES

_SAFE_ID = re.compile(r"[^a-z0-9-]+")


def _id_part(value: str) -> str:
    return _SAFE_ID.sub("-", value.strip().lower()).strip("-")


@dataclass(frozen=True)
class StratifiedEstateBatch:
    """Estate cases partitioned into active weather vs. all-dry/flat QC scenes."""

    active_cases: tuple[EstateCase, ...]
    dry_or_flat_cases: tuple[EstateCase, ...]
    qc_reports: Mapping[str, FieldQCReport]

    @property
    def all_cases(self) -> tuple[EstateCase, ...]:
        return (*self.active_cases, *self.dry_or_flat_cases)

    def summary(self) -> dict[str, int]:
        n_all_dry = sum(1 for r in self.qc_reports.values() if r.activity_class == "all_dry")
        n_flat = sum(1 for r in self.qc_reports.values() if r.activity_class == "flat")
        return {
            "active": len(self.active_cases),
            "all_dry": n_all_dry,
            "flat": n_flat,
            "dry_or_flat": len(self.dry_or_flat_cases),
            "total": len(self.active_cases) + len(self.dry_or_flat_cases),
        }


def _crop_projected_arrays_to_geogrid(
    grid: ProjectedGrid,
    window: SpatialWindow,
    arrays: Sequence[np.ndarray],
    *,
    lcm: int,
) -> tuple[GeoGrid, list[np.ndarray], float]:
    """Crop ``ProjectedGrid`` arrays to ``window`` and return a trimmed ``GeoGrid``.

    Returns ``(native_geo_grid, cropped_arrays, max_abs_meridian_convergence_deg)``.
    """
    lon_c, lat_c = grid.lon_lat_centers()
    inside = (
        (lat_c >= window.lat_min)
        & (lat_c <= window.lat_max)
        & (lon_c >= window.lon_min)
        & (lon_c <= window.lon_max)
    )
    if inside.any():
        rows, cols = np.nonzero(inside)
        j0, j1 = int(rows.min()), int(rows.max()) + 1
        i0, i1 = int(cols.min()), int(cols.max()) + 1
    else:
        # Check if the projected grid's bounding box overlaps the window at all.
        if (
            float(lat_c.max()) < window.lat_min
            or float(lat_c.min()) > window.lat_max
            or float(lon_c.max()) < window.lon_min
            or float(lon_c.min()) > window.lon_max
        ):
            raise ValueError(
                f"projected grid does not overlap window {window.region!r} "
                f"(lat [{lat_c.min():.2f}, {lat_c.max():.2f}], "
                f"lon [{lon_c.min():.2f}, {lon_c.max():.2f}])"
            )
        j0, j1 = 0, grid.shape[0]
        i0, i1 = 0, grid.shape[1]

    ny_raw = j1 - j0
    nx_raw = i1 - i0
    ny = ny_raw - (ny_raw % lcm)
    nx = nx_raw - (nx_raw % lcm)
    if ny < lcm or nx < lcm or ny < 2 or nx < 2:
        raise ValueError(
            f"cropped projected window {window.region!r} shape {(ny_raw, nx_raw)} "
            f"is too small for geometry factor lcm={lcm}"
        )

    j_slice = slice(j0, j0 + ny)
    i_slice = slice(i0, i0 + nx)
    cropped = [np.ascontiguousarray(arr[j_slice, i_slice], dtype=np.float64) for arr in arrays]

    lon_b, lat_b = grid.lon_lat_corners()
    sub_lon_b = lon_b[j0 : j0 + ny + 1, i0 : i0 + nx + 1]
    sub_lat_b = lat_b[j0 : j0 + ny + 1, i0 : i0 + nx + 1]
    lon_min = max(window.lon_min, float(np.min(sub_lon_b)))
    lon_max = min(window.lon_max, float(np.max(sub_lon_b)))
    lat_min = max(window.lat_min, float(np.min(sub_lat_b)))
    lat_max = min(window.lat_max, float(np.max(sub_lat_b)))
    if not (lon_min < lon_max and lat_min < lat_max):
        lon_min, lon_max = window.lon_min, window.lon_max
        lat_min, lat_max = window.lat_min, window.lat_max

    native_geo = GeoGrid(
        np.linspace(lon_min, lon_max, nx + 1),
        np.linspace(lat_min, lat_max, ny + 1),
    )
    conv_sub = grid.meridian_convergence_deg()[j_slice, i_slice]
    max_conv = float(np.max(np.abs(conv_sub)))
    return native_geo, cropped, max_conv


def _geometry_grids(
    native_grid: GeoGrid, geometry: Geometry
) -> tuple[GeoGrid, GeoGrid, tuple[str, ...]]:
    lon_edges = native_grid.lon_edges
    lat_edges = native_grid.lat_edges
    if geometry.kind == "shifted":
        return (
            native_grid,
            GeoGrid(shifted_edges(lon_edges), shifted_edges(lat_edges)),
            ("conservative",),
        )
    if geometry.kind in ("reconstruction", "refinement"):
        return (
            GeoGrid(lon_edges[:: geometry.factor], lat_edges[:: geometry.factor]),
            native_grid,
            (),
        )
    if geometry.kind == "coarsening":
        return (
            native_grid,
            GeoGrid(lon_edges[:: geometry.factor], lat_edges[:: geometry.factor]),
            (),
        )
    return (
        GeoGrid(
            unnested_edges(lon_edges, geometry.factor, geometry.coarse_cells),
            unnested_edges(lat_edges, geometry.factor, geometry.coarse_cells),
        ),
        native_grid,
        (),
    )


def _apply_geometry_array(
    native: np.ndarray, native_grid: GeoGrid, source: GeoGrid, target: GeoGrid, geometry: Geometry
) -> tuple[np.ndarray, np.ndarray]:
    if geometry.kind == "shifted":
        return native, spherical_overlap_average(native, source, target)
    if geometry.kind == "coarsening":
        return native, spherical_overlap_average(native, native_grid, target)
    return spherical_overlap_average(native, native_grid, source), native


def _qc_attrs(report: FieldQCReport) -> dict[str, str | int | float]:
    return {
        "activity_class": report.activity_class,
        "is_active": 1 if report.is_active else 0,
        "is_all_dry": 1 if report.is_all_dry else 0,
        "is_flat": 1 if report.is_flat else 0,
        "std_coarse": report.std_coarse if np.isfinite(report.std_coarse) else -1.0,
        "wet_fraction": report.wet_fraction,
        "qc_flat_eps": report.eps,
        "qc_reason": report.reason,
    }


def hrrr_cases_from_bundle(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    timestamp: datetime,
    bundle: HRRRBundle,
    identity: str,
    *,
    geometries: Sequence[Geometry] = HRRR_WAVE1_GEOMETRIES,
    include_winds: bool = True,
    include_dswrf: bool = True,
    flat_std_eps: float = DEFAULT_FLAT_STD_EPS,
) -> StratifiedEstateBatch:
    """Build Wave-1 Schema 0.8 HRRR cases (10-m rotated winds + DSWRF) behind the guard."""
    guard.check_window(window, product="hrrr")
    guard.check_time("hrrr", timestamp)
    if not geometries:
        raise ValueError("geometries must be non-empty")
    if not (include_winds or include_dswrf):
        raise ValueError("at least one of include_winds or include_dswrf must be True")
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    ts_utc = timestamp.astimezone(UTC)

    check_proj4_datum_policy(
        bundle.grid.proj4,
        earth_radius_m=bundle.grid.earth_radius_m,
        datum_policy="nadgrids_null",
    )
    validate_datum_policy(bundle.grid.proj4, datum_policy="nadgrids_null")

    lcm = 1
    for geom in geometries:
        lcm = math.lcm(lcm, geom.factor)

    native_grid, cropped, max_conv_deg = _crop_projected_arrays_to_geogrid(
        bundle.grid,
        window,
        (bundle.u_east, bundle.v_north, bundle.dswrf),
        lcm=lcm,
    )
    u_native, v_native, dswrf_native = cropped

    stamp = ts_utc.strftime("%Y%m%dT%H")
    fam = family("hrrr", window.region, ts_utc)
    active: list[EstateCase] = []
    dry_or_flat: list[EstateCase] = []
    qc_reports: dict[str, FieldQCReport] = {}

    for geom in geometries:
        source, target, vacuous = _geometry_grids(native_grid, geom)
        src_kind, dst_kind = geom.grid_kinds

        if include_winds:
            u_coarse, u_ref = _apply_geometry_array(u_native, native_grid, source, target, geom)
            v_coarse, v_ref = _apply_geometry_array(v_native, native_grid, source, target, geom)
            speed_coarse = np.hypot(u_coarse, v_coarse)
            speed_ref = np.hypot(u_ref, v_ref)
            qc = classify_vector_activity(u_coarse, v_coarse, eps=flat_std_eps)
            cfg_id = "-".join(("hrrr", "wind10m", _id_part(window.region), stamp, geom.label))
            attrs: dict[str, str | int | float] = {
                "product": "hrrr",
                "region": window.region,
                "timestamp": ts_utc.isoformat(),
                "geometry": geom.label,
                "factor": geom.factor,
                "uv_relative_to_grid": 1 if bundle.uv_relative_to_grid else 0,
                "rotated_to_earth_relative": 1,
                "meridian_convergence_max_deg": max_conv_deg,
                **_qc_attrs(qc),
            }
            if geom.kind == "unnested":
                attrs["coarse_cells"] = geom.coarse_cells
            case = EstateCase(
                estate="hrrr",
                config_id=cfg_id,
                family=fam,
                variable="wind_10m",
                units=bundle.wind_units,
                semantics="vector",
                source=source,
                target=target,
                coarse=speed_coarse,
                reference=speed_ref,
                geometry=geom.label,
                src_grid_kind=f"lcc-{src_kind}",
                dst_grid_kind=dst_kind,
                reference_provenance="product-self-reference",
                identity=identity,
                vacuous_methods=vacuous,
                attributes=attrs,
                src_crs=bundle.crs,
                dst_crs="EPSG:4326",
                src_datum=bundle.datum,
                dst_datum="WGS84",
                u_coarse=u_coarse,
                v_coarse=v_coarse,
                u_reference=u_ref,
                v_reference=v_ref,
            )
            qc_reports[cfg_id] = qc
            (active if qc.is_active else dry_or_flat).append(case)

        if include_dswrf:
            rad_coarse, rad_ref = _apply_geometry_array(
                dswrf_native, native_grid, source, target, geom
            )
            qc = classify_field_activity(rad_coarse, eps=flat_std_eps, precipitation=False)
            cfg_id = "-".join(("hrrr", "dswrf", _id_part(window.region), stamp, geom.label))
            attrs = {
                "product": "hrrr",
                "region": window.region,
                "timestamp": ts_utc.isoformat(),
                "geometry": geom.label,
                "factor": geom.factor,
                "uv_relative_to_grid": 0,
                "meridian_convergence_max_deg": max_conv_deg,
                **_qc_attrs(qc),
            }
            if geom.kind == "unnested":
                attrs["coarse_cells"] = geom.coarse_cells
            case = EstateCase(
                estate="hrrr",
                config_id=cfg_id,
                family=fam,
                variable="DSWRF",
                units=bundle.dswrf_units,
                semantics="flux_extensive",
                source=source,
                target=target,
                coarse=rad_coarse,
                reference=rad_ref,
                geometry=geom.label,
                src_grid_kind=f"lcc-{src_kind}",
                dst_grid_kind=dst_kind,
                reference_provenance="product-self-reference",
                identity=identity,
                vacuous_methods=vacuous,
                attributes=attrs,
                src_crs=bundle.crs,
                dst_crs="EPSG:4326",
                src_datum=bundle.datum,
                dst_datum="WGS84",
            )
            qc_reports[cfg_id] = qc
            (active if qc.is_active else dry_or_flat).append(case)

    return StratifiedEstateBatch(
        active_cases=tuple(active),
        dry_or_flat_cases=tuple(dry_or_flat),
        qc_reports=qc_reports,
    )


def stage4_cases_from_field(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    timestamp: datetime,
    field: Stage4Field,
    identity: str,
    *,
    geometries: Sequence[Geometry] = STAGE4_WAVE1_GEOMETRIES,
    flat_std_eps: float = DEFAULT_FLAT_STD_EPS,
    wet_threshold_mm: float = DEFAULT_WET_THRESHOLD_MM,
) -> StratifiedEstateBatch:
    """Build Wave-1 Schema 0.8 NCEP Stage IV cases (``flux_extensive``, ``mm``) behind guard."""
    guard.check_window(window, product="stage4")
    guard.check_time("stage4", timestamp)
    if not geometries:
        raise ValueError("geometries must be non-empty")
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware (UTC)")
    ts_utc = timestamp.astimezone(UTC)

    check_proj4_datum_policy(
        field.grid.proj4,
        earth_radius_m=field.grid.earth_radius_m,
        datum_policy="nadgrids_null",
    )
    validate_datum_policy(field.grid.proj4, datum_policy="nadgrids_null")

    lcm = 1
    for geom in geometries:
        lcm = math.lcm(lcm, geom.factor)

    native_grid, cropped, max_conv_deg = _crop_projected_arrays_to_geogrid(
        field.grid,
        window,
        (field.values,),
        lcm=lcm,
    )
    precip_native = cropped[0]

    stamp = ts_utc.strftime("%Y%m%dT%H")
    fam = family("stage4", window.region, ts_utc)
    active: list[EstateCase] = []
    dry_or_flat: list[EstateCase] = []
    qc_reports: dict[str, FieldQCReport] = {}

    for geom in geometries:
        source, target, vacuous = _geometry_grids(native_grid, geom)
        src_kind, dst_kind = geom.grid_kinds
        coarse, reference = _apply_geometry_array(precip_native, native_grid, source, target, geom)
        qc = classify_field_activity(
            coarse,
            eps=flat_std_eps,
            wet_threshold=wet_threshold_mm,
            precipitation=True,
        )
        cfg_id = "-".join(("stage4", _id_part(window.region), stamp, geom.label))
        attrs: dict[str, str | int | float] = {
            "product": "stage4",
            "region": window.region,
            "timestamp": ts_utc.isoformat(),
            "geometry": geom.label,
            "factor": geom.factor,
            "meridian_convergence_max_deg": max_conv_deg,
            **_qc_attrs(qc),
        }
        if geom.kind == "unnested":
            attrs["coarse_cells"] = geom.coarse_cells
        case = EstateCase(
            estate="stage4",
            config_id=cfg_id,
            family=fam,
            variable=field.variable,
            units=field.units,
            semantics="flux_extensive",
            source=source,
            target=target,
            coarse=coarse,
            reference=reference,
            geometry=geom.label,
            src_grid_kind=f"polar-stereographic-{src_kind}",
            dst_grid_kind=dst_kind,
            reference_provenance="product-self-reference",
            identity=identity,
            vacuous_methods=vacuous,
            attributes=attrs,
            src_crs=field.crs,
            dst_crs="EPSG:4326",
            src_datum=field.datum,
            dst_datum="WGS84",
        )
        qc_reports[cfg_id] = qc
        (active if qc.is_active else dry_or_flat).append(case)

    return StratifiedEstateBatch(
        active_cases=tuple(active),
        dry_or_flat_cases=tuple(dry_or_flat),
        qc_reports=qc_reports,
    )


def hrrr_cases_for_hour(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    timestamp: datetime,
    cache_dir: str | Path,
    *,
    forecast_hour: int = 0,
    targets: Sequence[HRRRVariableSpec] = DEFAULT_HRRR_TARGETS,
    idx_opener: Opener | None = None,
    range_opener: RangeOpener | None = None,
    coalesce_gap_bytes: int = DEFAULT_COALESCE_GAP_BYTES,
    geometries: Sequence[Geometry] = HRRR_WAVE1_GEOMETRIES,
    include_winds: bool = True,
    include_dswrf: bool = True,
    flat_std_eps: float = DEFAULT_FLAT_STD_EPS,
) -> StratifiedEstateBatch:
    """Guard-checked byte-range fetch, decode, and case generation for one HRRR hour."""
    guard.check_window(window, product="hrrr")
    guard.check_time("hrrr", timestamp)
    subset = fetch_hrrr_subset(
        timestamp,
        cache_dir,
        forecast_hour=forecast_hour,
        targets=targets,
        idx_opener=idx_opener,
        range_opener=range_opener,
        coalesce_gap_bytes=coalesce_gap_bytes,
    )
    bundle = decode_hrrr_grib2_messages(
        subset.raw_bytes,
        timestamp=timestamp,
        identity=subset.plan.grib2_url,
    )
    return hrrr_cases_from_bundle(
        guard,
        window,
        timestamp,
        bundle,
        subset.plan.grib2_url,
        geometries=geometries,
        include_winds=include_winds,
        include_dswrf=include_dswrf,
        flat_std_eps=flat_std_eps,
    )


def stage4_cases_for_hour(
    guard: Wave1HoldoutGuard,
    window: SpatialWindow,
    timestamp: datetime,
    cache_dir: str | Path,
    *,
    opener: Opener | None = None,
    geometries: Sequence[Geometry] = STAGE4_WAVE1_GEOMETRIES,
    flat_std_eps: float = DEFAULT_FLAT_STD_EPS,
    wet_threshold_mm: float = DEFAULT_WET_THRESHOLD_MM,
) -> StratifiedEstateBatch:
    """Guard-checked fetch, Polar Stereographic decode, and case generation for Stage IV."""
    guard.check_window(window, product="stage4")
    guard.check_time("stage4", timestamp)
    url = build_stage4_url(timestamp)
    payload = fetch_stage4(timestamp, cache_dir, opener=opener)
    field = decode_stage4_grib2(payload, timestamp=timestamp, identity=url)
    return stage4_cases_from_field(
        guard,
        window,
        timestamp,
        field,
        url,
        geometries=geometries,
        flat_std_eps=flat_std_eps,
        wet_threshold_mm=wet_threshold_mm,
    )


def write_wave1_sharded_estate(
    out_dir: str | Path,
    cases: Sequence[EstateCase],
    *,
    sweep_id: str,
    generator: str,
    seed: int = 0,
    cases_per_shard: int = 64,
    rows_per_label_shard: int = 50_000,
    timing_repeats: int = 1,
    notes: str = "",
) -> Path:
    """Write ``cases`` as a sharded Schema 0.8 estate strictly under 500 objects."""
    export = EstateWriter(
        out_dir,
        sweep_id=sweep_id,
        generator=generator,
        seed=seed,
        timing_repeats=timing_repeats,
        notes=notes,
        schema_version=SCHEMA_VERSION_08,
        sharded=True,
        cases_per_shard=cases_per_shard,
        rows_per_label_shard=rows_per_label_shard,
    ).write(cases)
    total_objects = sum(1 for p in export.rglob("*") if p.is_file())
    if total_objects >= MAX_ESTATE_OBJECTS:
        raise RuntimeError(
            f"Wave-1 sharded estate at {export} has {total_objects} objects >= {MAX_ESTATE_OBJECTS}"
        )
    return export


__all__ = [
    "HRRR_WAVE1_GEOMETRIES",
    "STAGE4_WAVE1_GEOMETRIES",
    "StratifiedEstateBatch",
    "hrrr_cases_for_hour",
    "hrrr_cases_from_bundle",
    "stage4_cases_for_hour",
    "stage4_cases_from_field",
    "write_wave1_sharded_estate",
]
