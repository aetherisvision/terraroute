"""The estates' shared case shape, geometries and spherical overlap average.

Specified in ``notes/estates-spec-2026-11-08.md`` Sections 3 and 5.1. No
engine is needed here: the overlap average is exact arithmetic on
longitude-latitude boxes, and the geometries are edge constructions.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest
import xarray as xr

from terraroute.data.products.common import _unnested_edges
from terraroute.study.estates.cases import (
    COARSENING_FACTORS,
    WAVE1_GEOMETRIES,
    EstateCase,
    Geometry,
    coarsening_geometries,
    product_cases,
    spherical_overlap_average,
    unnested_edges,
)
from terraroute.study.operators.geographic import GeoGrid, spherical_cell_areas


def _grid(lon_edges, lat_edges) -> GeoGrid:
    return GeoGrid(np.asarray(lon_edges, dtype=float), np.asarray(lat_edges, dtype=float))


def _field(values: np.ndarray, *, lat0: float = 40.0, lon0: float = -100.0, step=0.01):
    values = np.asarray(values, dtype=np.float64)
    ny, nx = values.shape
    return xr.DataArray(
        values,
        dims=("lat", "lon"),
        coords={
            "lat": lat0 + step * (np.arange(ny) + 0.5),
            "lon": lon0 + step * (np.arange(nx) + 0.5),
        },
        name="precipitation",
        attrs={"units": "mm"},
    )


def test_overlap_average_of_a_nested_coarsening_is_the_area_weighted_block_mean():
    source = _grid([0.0, 1.0, 2.0], [40.0, 41.0, 42.0])
    target = _grid([0.0, 2.0], [40.0, 42.0])
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    areas = spherical_cell_areas(source)
    expected = (values * areas).sum() / areas.sum()
    out = spherical_overlap_average(values, source, target)
    assert out.shape == (1, 1)
    assert out[0, 0] == pytest.approx(expected, rel=1e-13)
    # The plain mean is not the answer: the southern row is larger on the sphere.
    assert out[0, 0] < values.mean()


def test_overlap_average_matches_a_hand_computed_half_cell_shift():
    source = _grid([0.0, 1.0, 2.0], [0.0, 1.0])
    target = _grid([0.0, 0.5, 1.5, 2.0], [0.0, 1.0])
    values = np.array([[2.0, 6.0]])
    out = spherical_overlap_average(values, source, target)
    np.testing.assert_allclose(out, [[2.0, 4.0, 6.0]], rtol=0, atol=1e-13)


def test_overlap_average_refuses_a_target_outside_the_source_and_propagates_missing_cells():
    source = _grid([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    inside = _grid([0.0, 2.0], [0.0, 2.0])
    values = np.array([[1.0, np.nan], [1.0, 1.0]])
    out = spherical_overlap_average(values, source, inside)
    assert np.isnan(out[0, 0])
    with pytest.raises(ValueError, match="not fully covered"):
        spherical_overlap_average(values, source, _grid([0.0, 3.0], [0.0, 2.0]))


def test_unnested_edges_follow_the_september_rule():
    native = np.linspace(0.0, 1.2, 13)
    np.testing.assert_allclose(unnested_edges(native, 4, 3), _unnested_edges(native, 4, 3))
    assert len(unnested_edges(native, 4, 3)) == 3 * 3 + 1


@pytest.mark.parametrize(
    ("kind", "kwargs", "message"),
    [
        ("shifted", {"factor": 2}, "shifted"),
        ("reconstruction", {"factor": 1}, "reconstruction"),
        ("unnested", {"factor": 4, "coarse_cells": 2}, "odd"),
        ("unnested", {"factor": 6, "coarse_cells": 3}, "coprime"),
        ("unnested", {"factor": 3, "coarse_cells": 5}, "smaller"),
    ],
)
def test_geometry_rejects_the_shapes_the_september_writer_rejects(kind, kwargs, message):
    with pytest.raises(ValueError, match=message):
        Geometry(kind, **kwargs)


def test_geometry_labels_and_grid_kinds():
    assert Geometry("shifted").label == "shifted"
    assert Geometry("reconstruction", factor=4).label == "reconstruction-f4"
    assert Geometry("unnested", factor=4, coarse_cells=3).label == "unnested-4to3"
    assert Geometry("unnested", factor=4, coarse_cells=3).grid_kinds == (
        "rectilinear-overlap-average",
        "rectilinear-product-native",
    )


def test_product_cases_build_every_geometry_from_one_trimmed_field():
    values = np.arange(13 * 15, dtype=float).reshape(13, 15)
    field = _field(values)
    geometries = (
        Geometry("shifted"),
        Geometry("reconstruction", factor=2),
        Geometry("unnested", factor=4, coarse_cells=3),
    )
    cases = product_cases(
        estate="mrms",
        product="mrms",
        region="kansas",
        timestamp=datetime(2025, 5, 6, 16, tzinfo=UTC),
        field=field,
        units="mm",
        variable="precipitation",
        identity="https://example.invalid/mrms",
        geometries=geometries,
        family="mrms-kansas-MAM-2025",
    )
    assert [case.geometry for case in cases] == ["shifted", "reconstruction-f2", "unnested-4to3"]
    assert all(isinstance(case, EstateCase) for case in cases)
    # 13 by 15 trims to the least common multiple of the factors, 4, on both axes.
    assert cases[0].target.shape == (12, 12)
    shifted, reconstruction, unnested = cases
    assert shifted.source.shape == shifted.target.shape == (12, 12)
    assert reconstruction.source.shape == (6, 6)
    assert unnested.source.shape == (9, 9)
    assert shifted.vacuous_methods == ("conservative",)
    assert reconstruction.vacuous_methods == ()
    # The reconstruction coarse field is the exact spherical block mean of the reference.
    expected = spherical_overlap_average(
        reconstruction.reference, reconstruction.target, reconstruction.source
    )
    np.testing.assert_allclose(reconstruction.coarse, expected, rtol=0, atol=1e-12)
    # The shifted reference is the overlap average of the native field on the shifted grid.
    expected = spherical_overlap_average(shifted.coarse, shifted.source, shifted.target)
    np.testing.assert_allclose(shifted.reference, expected, rtol=0, atol=1e-12)
    assert shifted.config_id == "mrms-kansas-20250506T16-shifted"
    assert shifted.attributes["product"] == "mrms"
    assert shifted.attributes["timestamp"] == "2025-05-06T16:00:00+00:00"
    assert unnested.attributes["coarse_cells"] == 3
    assert shifted.reference_provenance == "product-self-reference"
    assert shifted.semantics == "extensive"
    assert math.isclose(shifted.source_resolution_deg, 0.01, rel_tol=1e-9)
    assert math.isclose(unnested.source_resolution_deg, 0.01 * 4 / 3, rel_tol=1e-9)


def test_product_cases_refuse_a_field_too_small_for_the_factors():
    with pytest.raises(ValueError, match="too small"):
        product_cases(
            estate="imerg",
            product="imerg",
            region="kansas",
            timestamp=datetime(2025, 5, 6, tzinfo=UTC),
            field=_field(np.ones((3, 3)), step=0.1),
            units="mm/day",
            variable="precipitation",
            identity="https://example.invalid/imerg",
            geometries=(Geometry("reconstruction", factor=4),),
            family="imerg-kansas-MAM-2025",
        )


def test_wave1_coarsening_refinement_unnested_and_shifted_product_cases():
    assert COARSENING_FACTORS == (2, 4, 8)
    assert [g.label for g in coarsening_geometries()] == [
        "coarsening-f2",
        "coarsening-f4",
        "coarsening-f8",
    ]
    assert {g.kind for g in WAVE1_GEOMETRIES} == {
        "shifted",
        "coarsening",
        "refinement",
        "unnested",
    }

    with pytest.raises(ValueError, match="coarsening"):
        Geometry("coarsening", factor=1)
    with pytest.raises(ValueError, match="refinement"):
        Geometry("refinement", factor=1)

    values = np.arange(24 * 24, dtype=float).reshape(24, 24)
    cases = product_cases(
        estate="mrms",
        product="mrms",
        region="kansas",
        timestamp=datetime(2025, 5, 6, 16, tzinfo=UTC),
        field=_field(values),
        units="mm",
        variable="precipitation",
        identity="https://example.invalid/mrms",
        geometries=WAVE1_GEOMETRIES,
        family="mrms-kansas-MAM-2025",
        semantics="flux_extensive",
        src_crs="EPSG:4326",
        dst_crs="EPSG:4326",
    )
    by_geom = {c.geometry: c for c in cases}
    assert by_geom["shifted"].vacuous_methods == ("conservative",)
    assert by_geom["shifted"].operation_direction == "same_scale_shift"

    for factor in (2, 4, 8):
        c = by_geom[f"coarsening-f{factor}"]
        assert c.source.shape == (24, 24)
        assert c.target.shape == (24 // factor, 24 // factor)
        assert c.operation_direction == "coarsening"
        assert c.vacuous_methods == ()
        assert c.semantics == "flux_extensive"
        expected = spherical_overlap_average(c.coarse, c.source, c.target)
        np.testing.assert_allclose(c.reference, expected, rtol=0, atol=1e-12)

    assert by_geom["refinement-f2"].source.shape == (12, 12)
    assert by_geom["refinement-f2"].target.shape == (24, 24)
    assert by_geom["refinement-f2"].operation_direction == "refinement"
    assert by_geom["unnested-4to3"].source.shape == (18, 18)
    assert by_geom["unnested-4to3"].target.shape == (24, 24)
    assert by_geom["unnested-4to3"].operation_direction == "refinement"


def test_vector_estate_case_validates_component_arrays():
    src = _grid(np.linspace(-2.0, 2.0, 9), np.linspace(35.0, 39.0, 9))
    dst = _grid(np.linspace(-2.0, 2.0, 5), np.linspace(35.0, 39.0, 5))
    u_src = np.ones(src.shape) * 3.0
    v_src = np.ones(src.shape) * 4.0
    u_ref = np.ones(dst.shape) * 3.0
    v_ref = np.ones(dst.shape) * 4.0

    vec = EstateCase(
        estate="hrrr",
        config_id="hrrr-wind-coarsen-f2",
        family="hrrr-conus-2025",
        variable="wind_10m",
        units="m/s",
        semantics="vector",
        source=src,
        target=dst,
        coarse=np.hypot(u_src, v_src),
        reference=np.hypot(u_ref, v_ref),
        geometry="coarsening-f2",
        src_grid_kind="rectilinear-product-native",
        dst_grid_kind="rectilinear-coarsened",
        reference_provenance="product-self-reference",
        identity="https://example.invalid/hrrr",
        u_coarse=u_src,
        v_coarse=v_src,
        u_reference=u_ref,
        v_reference=v_ref,
    )
    assert vec.is_vector
    assert vec.operation_direction == "coarsening"

    with pytest.raises(ValueError, match="u_coarse, v_coarse"):
        EstateCase(
            estate="hrrr",
            config_id="hrrr-bad",
            family="hrrr-conus-2025",
            variable="wind_10m",
            units="m/s",
            semantics="vector",
            source=src,
            target=dst,
            coarse=np.hypot(u_src, v_src),
            reference=np.hypot(u_ref, v_ref),
            geometry="coarsening-f2",
            src_grid_kind="rectilinear-product-native",
            dst_grid_kind="rectilinear-coarsened",
            reference_provenance="product-self-reference",
            identity="https://example.invalid/hrrr",
            u_coarse=u_src,
        )
