"""Unified geostationary (GOES-18/19 ABI) and polar-swath (VIIRS) operator facade.

Provides a single typed entry point tying together:
* ``geos.py`` (GOES-18/19 ABI fixed-grid transforms, space masking, VZA/limb covariates)
* ``parallax.py`` (cloud-top parallax geolocation shift & occlusion-fold risk)
* ``swath.py`` (polar-orbiting VIIRS irregular 2-D swath geometry & bowtie diagnostics)

without duplicating coordinate math or resampling logic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import Literal

import numpy as np

from terraroute.study.operators.geographic import RegridResult
from terraroute.study.operators.geos import GeosGrid, regrid_geos
from terraroute.study.operators.parallax import (
    ParallaxDisplacement,
    apply_parallax_shift_to_grid,
    compute_geos_parallax,
)
from terraroute.study.operators.projected import GridLike
from terraroute.study.operators.swath import (
    SwathGrid,
    SwathMethod,
    analyze_swath_geometry,
    regrid_swath,
)

LOGGER = logging.getLogger(__name__)

SatelliteGrid = GeosGrid | SwathGrid
SensorFamily = Literal["geos", "swath"]


@dataclass(frozen=True)
class SatelliteOperatorReport:
    """Unified output and distortion diagnostic summary for a satellite regrid call."""

    sensor_family: SensorFamily
    method: SwathMethod
    regrid_result: RegridResult
    valid_source_fraction: float
    mapped_target_fraction: float
    max_viewing_zenith_deg: float
    max_footprint_elongation: float
    off_disk_or_bowtie_fraction: float
    parallax_max_shift_m: float | None
    parallax_occlusion_fold_fraction: float | None
    wall_time_ms: float


def satellite_engine_versions() -> dict[str, str | None]:
    """Return installed versions of satellite-operator dependencies (None if absent)."""
    versions: dict[str, str | None] = {}
    for pkg in ("pyresample", "pyproj", "numpy", "scipy"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    return versions


def satellite_distortion_covariates(
    source: SatelliteGrid,
    *,
    cloud_top_height_m: float | np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Extract pre-execution geometric distortion covariates from a satellite source grid.

    Derived strictly from source viewing geometry (never from target reference
    fields), ready for downstream TerraRoute feature pipelines.
    """
    if isinstance(source, GeosGrid):
        geom = source.viewing_geometry()
        cov: dict[str, np.ndarray | float] = {
            "sensor_family": "geos",  # type: ignore[dict-item]
            "valid_mask": geom.on_disk_mask,
            "viewing_zenith_deg": geom.viewing_zenith_deg,
            "viewing_azimuth_deg": geom.viewing_azimuth_deg,
            "slant_range_m": geom.slant_range_m,
            "footprint_elongation": geom.footprint_elongation,
            "limb_area_stretch": geom.limb_area_stretch,
            "off_disk_fraction": geom.off_disk_fraction,
        }
        if cloud_top_height_m is not None:
            disp = compute_geos_parallax(source, cloud_top_height_m)
            cov["parallax_shift_m"] = disp.horizontal_shift_m
            cov["parallax_max_shift_m"] = disp.max_shift_m
            cov["occlusion_fold_risk"] = disp.occlusion_fold_risk
            cov["occlusion_fold_fraction"] = disp.occlusion_fold_fraction
        return cov

    if isinstance(source, SwathGrid):
        diag = analyze_swath_geometry(source)
        cov = {
            "sensor_family": "swath",  # type: ignore[dict-item]
            "valid_mask": (
                source.valid_mask
                if source.valid_mask is not None
                else (np.isfinite(source.lon_deg) & np.isfinite(source.lat_deg))
            ),
            "across_track_spacing_km": diag.across_track_spacing_km,
            "along_track_spacing_km": diag.along_track_spacing_km,
            "footprint_area_km2": diag.footprint_area_km2,
            "off_nadir_widening_ratio": diag.off_nadir_widening_ratio,
            "bowtie_overlap_mask": diag.bowtie_overlap_mask,
            "bowtie_fraction": diag.bowtie_fraction,
            "valid_fraction": diag.valid_fraction,
            "max_widening_ratio": diag.max_widening_ratio,
            "spacing_cv": diag.spacing_cv,
        }
        if source.viewing_zenith_deg is not None:
            cov["viewing_zenith_deg"] = source.viewing_zenith_deg
        return cov

    raise TypeError(f"unsupported satellite source grid type: {type(source).__name__}")


def regrid_satellite(
    field: np.ndarray,
    source: SatelliteGrid,
    target: GridLike,
    *,
    method: SwathMethod = "nearest",
    cloud_top_height_m: float | np.ndarray | None = None,
    vza_max_deg: float | None = None,
    radius_of_influence_m: float | None = None,
    sigmas_m: float | None = None,
    neighbours: int = 8,
    src_mask: np.ndarray | None = None,
    dst_mask: np.ndarray | None = None,
) -> SatelliteOperatorReport:
    """Regrid a GOES-18/19 ABI or VIIRS swath field onto ``target`` with diagnostics.

    When ``source`` is a ``GeosGrid`` and ``cloud_top_height_m`` is supplied,
    applies cloud-top parallax correction prior to resampling and records the
    resulting displacement and occlusion-fold summary.
    """
    if isinstance(source, GeosGrid):
        geom = source.viewing_geometry()
        parallax_disp: ParallaxDisplacement | None = None

        if cloud_top_height_m is not None:
            eff_mask = geom.on_disk_mask.copy()
            if vza_max_deg is not None:
                eff_mask &= np.isfinite(geom.viewing_zenith_deg) & (
                    geom.viewing_zenith_deg <= vza_max_deg
                )
            if src_mask is not None:
                eff_mask &= np.asarray(src_mask, dtype=bool)
            _, result, parallax_disp = apply_parallax_shift_to_grid(
                field,
                source,
                target,
                cloud_top_height_m,
                method=method,
                radius_of_influence_m=radius_of_influence_m,
                sigmas_m=sigmas_m,
                neighbours=neighbours,
                src_mask=eff_mask,
                dst_mask=dst_mask,
            )
        else:
            result = regrid_geos(
                field,
                source,
                target,
                method=method,
                vza_max_deg=vza_max_deg,
                radius_of_influence_m=radius_of_influence_m,
                sigmas_m=sigmas_m,
                neighbours=neighbours,
                src_mask=src_mask,
                dst_mask=dst_mask,
            )

        max_vza = (
            float(np.nanmax(geom.viewing_zenith_deg))
            if np.any(geom.on_disk_mask)
            else float("nan")
        )
        max_elong = (
            float(np.nanmax(geom.footprint_elongation))
            if np.any(geom.on_disk_mask)
            else float("nan")
        )
        mapped_frac = float(np.mean(np.isfinite(result.values)))
        wall_time_ms = (result.build_s + result.apply_s) * 1000.0
        LOGGER.debug(
            "Regridded GOES fixed-grid field",
            extra={
                "event": "satellite_regrid_geos",
                "method": method,
                "off_disk_fraction": geom.off_disk_fraction,
                "mapped_target_fraction": mapped_frac,
                "wall_time_ms": wall_time_ms,
            },
        )
        return SatelliteOperatorReport(
            sensor_family="geos",
            method=method,
            regrid_result=result,
            valid_source_fraction=float(1.0 - geom.off_disk_fraction),
            mapped_target_fraction=mapped_frac,
            max_viewing_zenith_deg=max_vza,
            max_footprint_elongation=max_elong,
            off_disk_or_bowtie_fraction=geom.off_disk_fraction,
            parallax_max_shift_m=(
                parallax_disp.max_shift_m if parallax_disp is not None else None
            ),
            parallax_occlusion_fold_fraction=(
                parallax_disp.occlusion_fold_fraction if parallax_disp is not None else None
            ),
            wall_time_ms=wall_time_ms,
        )

    if isinstance(source, SwathGrid):
        diag = analyze_swath_geometry(source)
        result = regrid_swath(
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
        max_vza = (
            float(np.nanmax(source.viewing_zenith_deg))
            if source.viewing_zenith_deg is not None
            and np.any(np.isfinite(source.viewing_zenith_deg))
            else float("nan")
        )
        mapped_frac = float(np.mean(np.isfinite(result.values)))
        wall_time_ms = (result.build_s + result.apply_s) * 1000.0
        LOGGER.debug(
            "Regridded polar swath field",
            extra={
                "event": "satellite_regrid_swath",
                "method": method,
                "bowtie_fraction": diag.bowtie_fraction,
                "mapped_target_fraction": mapped_frac,
                "wall_time_ms": wall_time_ms,
            },
        )
        return SatelliteOperatorReport(
            sensor_family="swath",
            method=method,
            regrid_result=result,
            valid_source_fraction=diag.valid_fraction,
            mapped_target_fraction=mapped_frac,
            max_viewing_zenith_deg=max_vza,
            max_footprint_elongation=diag.max_widening_ratio,
            off_disk_or_bowtie_fraction=diag.bowtie_fraction,
            parallax_max_shift_m=None,
            parallax_occlusion_fold_fraction=None,
            wall_time_ms=wall_time_ms,
        )

    raise TypeError(f"unsupported satellite source grid type: {type(source).__name__}")
