"""TDD unit, BDD, integration, and regression tests for pure-MIT HEALPix operators.

Covers:
1. Exact ``RING`` <-> ``NESTED`` index bijection for power-of-two ``nside in (1, 2, 4, 8, 16)``,
   ``pix2ang`` / ``ang2pix`` round-trips, equal-area ``cell_area_sr`` and ``cell_area_km2``.
2. Exact ``ud_grade`` global integral conservation (``<= 1e-12``) for coarsening and
   refinement in both intensive and extensive modes, and in both ``RING`` and ``NESTED``.
3. ``bilinear_healpix`` smooth spherical harmonic accuracy on 2-D lat/lon grids and 1-D
   PointLists, plus singularity-free pole evaluation at ``+/-90`` deg.
4. ``healpix_conservative`` spherical polygon overlap remap comparing 4-vertex chordal
   quads (``densify_steps=1``) vs. boundary-densified polygons (``densify_steps=8``) and
   quantifying the ~10% polar-cap chordal area defect.
5. NaN mask handling, fail-closed non-power-of-two ``nside`` refusal, metric topology
   feature extraction, MIT/GPL isolation (``"healpy" not in sys.modules``), and joint
   ``omni_gridder`` HEALPix + Zarr v3 translation.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from terraroute.integrations.omni_gridder import (
    OG_NETCDF_HDF5_BACKEND_ENV,
    OG_PURE_RUST_HDF5_BACKEND,
    AdvisorDecision,
    JointContractError,
    RectShardingSpec,
    translate_advisor_decision_to_omni_gridder,
)
from terraroute.study.operators.geographic import EARTH_RADIUS_KM
from terraroute.study.operators.healpix import (
    HealpixConservativeResult,
    ang2pix,
    bilinear_healpix,
    cell_area_km2,
    cell_area_sr,
    extract_healpix_topology_features,
    healpix_conservative,
    nest_to_ring,
    nside2npix,
    pix2ang,
    ring_to_nest,
    ud_grade,
)

# ---------------------------------------------------------------------------
# Unit tests: license isolation, indexing bijection, geometry, and fail-closed
# ---------------------------------------------------------------------------


def test_mit_gpl_isolation_no_healpy_imported() -> None:
    """Pure MIT/Apache implementation must never import GPL ``healpy``."""
    assert "healpy" not in sys.modules


@pytest.mark.parametrize("nside", [1, 2, 4, 8, 16])
def test_ring_nest_exact_bijection(nside: int) -> None:
    """``ring_to_nest`` and ``nest_to_ring`` form an exact bijection over ``0..npix-1``."""
    npix = nside2npix(nside)
    assert npix == 12 * nside * nside

    all_pix = np.arange(npix, dtype=np.int64)
    as_nest = ring_to_nest(nside, all_pix)
    as_ring = nest_to_ring(nside, all_pix)

    assert as_nest.shape == (npix,)
    assert as_ring.shape == (npix,)
    assert np.array_equal(np.sort(as_nest), all_pix)
    assert np.array_equal(np.sort(as_ring), all_pix)
    assert np.array_equal(nest_to_ring(nside, as_nest), all_pix)
    assert np.array_equal(ring_to_nest(nside, as_ring), all_pix)


@pytest.mark.parametrize("nside", [1, 2, 4, 8])
def test_pix2ang_ang2pix_roundtrip_and_equal_area(nside: int) -> None:
    """``pix2ang`` and ``ang2pix`` round-trip every pixel in RING and NESTED."""
    npix = nside2npix(nside)
    all_pix = np.arange(npix, dtype=np.int64)

    lon_ring, lat_ring = pix2ang(nside, all_pix, ordering="RING")
    lon_nest, lat_nest = pix2ang(nside, all_pix, ordering="NESTED")

    assert np.all((lon_ring >= 0.0) & (lon_ring < 360.0))
    assert np.all((lat_ring >= -90.0) & (lat_ring <= 90.0))

    # RING and NESTED coordinates must agree under index bijection
    nest_idx = ring_to_nest(nside, all_pix)
    assert np.allclose(lon_ring, lon_nest[nest_idx], atol=1e-12)
    assert np.allclose(lat_ring, lat_nest[nest_idx], atol=1e-12)

    # Exact round-trip back to pixel index
    recovered_ring = ang2pix(nside, lon_ring, lat_ring, ordering="RING")
    recovered_nest = ang2pix(nside, lon_nest, lat_nest, ordering="NESTED")
    assert np.array_equal(recovered_ring, all_pix)
    assert np.array_equal(recovered_nest, all_pix)

    # Exact equal-area steradians and km^2
    area_sr = cell_area_sr(nside)
    area_km2 = cell_area_km2(nside)
    assert math.isclose(area_sr * npix, 4.0 * math.pi, rel_tol=1e-14)
    assert math.isclose(
        area_km2 * npix,
        4.0 * math.pi * EARTH_RADIUS_KM * EARTH_RADIUS_KM,
        rel_tol=1e-14,
    )


@pytest.mark.parametrize("bad_nside", [0, -1, -4, 3, 5, 6, 12, 15, True, False, 2.5])
def test_fail_closed_refuses_non_power_of_two_nside(bad_nside: object) -> None:
    """Non-power-of-two, non-positive, or non-integer ``nside`` fails closed with ValueError."""
    with pytest.raises(ValueError, match="power of two"):
        nside2npix(bad_nside)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="power of two"):
        extract_healpix_topology_features(bad_nside, ordering="NESTED")  # type: ignore[arg-type]


def test_fail_closed_refuses_invalid_ordering() -> None:
    """Unknown ordering strings fail closed with ValueError."""
    with pytest.raises(ValueError, match="ordering"):
        pix2ang(4, np.array([0]), ordering="INVALID")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Unit & BDD tests: ud_grade exact mass/integral conservation & NaN masks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ordering", ["NESTED", "RING"])
@pytest.mark.parametrize(("nside_in", "nside_out"), [(16, 4), (8, 2), (2, 8), (4, 16), (4, 4)])
def test_ud_grade_exact_conservation_intensive_and_extensive(
    ordering: str,
    nside_in: int,
    nside_out: int,
) -> None:
    """``ud_grade`` conserves global area-weighted integral (intensive) and sum (extensive)."""
    rng = np.random.default_rng(42 + nside_in + nside_out)
    npix_in = nside2npix(nside_in)
    values = rng.uniform(0.5, 10.0, size=npix_in)

    # Intensive: sum(v * A_cell) conserved to <= 1e-12
    out_int = ud_grade(values, nside_in, nside_out, ordering=ordering, extensive=False)
    assert out_int.shape == (nside2npix(nside_out),)
    int_in = float(np.sum(values) * cell_area_sr(nside_in))
    int_out = float(np.sum(out_int) * cell_area_sr(nside_out))
    rel_err_int = abs(int_out - int_in) / abs(int_in)
    assert rel_err_int <= 1e-12

    # Extensive (cell-total): sum(v) conserved to <= 1e-12
    out_ext = ud_grade(values, nside_in, nside_out, ordering=ordering, extensive=True)
    assert out_ext.shape == (nside2npix(nside_out),)
    sum_in = float(np.sum(values))
    sum_out = float(np.sum(out_ext))
    rel_err_ext = abs(sum_out - sum_in) / abs(sum_in)
    assert rel_err_ext <= 1e-12


def test_ud_grade_preserves_nan_masks() -> None:
    """Fully masked parent cells remain NaN; partially masked parents average/sum finite kids."""
    nside_in, nside_out = 4, 2
    values = np.ones(nside2npix(nside_in), dtype=np.float64)
    # Parent 0 in NESTED has children 0, 1, 2, 3 -> mask all 4
    values[0:4] = np.nan
    # Parent 1 in NESTED has children 4, 5, 6, 7 -> mask 2 of 4, set remaining to 5.0
    values[4:6] = np.nan
    values[6:8] = 5.0

    coarse_int = ud_grade(values, nside_in, nside_out, ordering="NESTED", extensive=False)
    assert np.isnan(coarse_int[0])
    assert math.isclose(coarse_int[1], 5.0, rel_tol=1e-14)
    assert math.isclose(coarse_int[2], 1.0, rel_tol=1e-14)

    coarse_ext = ud_grade(values, nside_in, nside_out, ordering="NESTED", extensive=True)
    assert np.isnan(coarse_ext[0])
    assert math.isclose(coarse_ext[1], 10.0, rel_tol=1e-14)

    # Refinement propagates NaN to all 4 children
    refined = ud_grade(coarse_int, nside_out, nside_in, ordering="NESTED", extensive=False)
    assert np.all(np.isnan(refined[0:4]))
    assert np.allclose(refined[4:8], 5.0)


# ---------------------------------------------------------------------------
# Unit & BDD tests: bilinear_healpix smooth spherical harmonics & poles
# ---------------------------------------------------------------------------


def _smooth_spherical_harmonic(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Smooth low-degree spherical harmonic test field: 2 + Y_2^0 + 0.5 * Re(Y_2^1)."""
    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)
    sin_lat = np.sin(lat_rad)
    cos_lat = np.cos(lat_rad)
    y20 = 0.5 * (3.0 * sin_lat**2 - 1.0)
    y21 = sin_lat * cos_lat * np.cos(lon_rad)
    return 2.0 + y20 + 0.5 * y21


@pytest.mark.parametrize("ordering", ["RING", "NESTED"])
def test_bilinear_healpix_smooth_spherical_harmonic_accuracy(ordering: str) -> None:
    """Two-ring 4-pixel bilinear interpolation accurately reproduces smooth spherical harmonics."""
    nside = 16
    all_pix = np.arange(nside2npix(nside), dtype=np.int64)
    src_lon, src_lat = pix2ang(nside, all_pix, ordering=ordering)
    src_vals = _smooth_spherical_harmonic(src_lon, src_lat)

    # 2-D regular lat/lon grid including high latitudes
    lats_1d = np.linspace(-85.0, 85.0, 19)
    lons_1d = np.linspace(0.0, 350.0, 36)
    lon_2d, lat_2d = np.meshgrid(lons_1d, lats_1d)

    interp_2d = bilinear_healpix(src_vals, nside, lat_2d, lon_2d, ordering=ordering)
    assert interp_2d.shape == lat_2d.shape
    truth_2d = _smooth_spherical_harmonic(lon_2d, lat_2d)
    rmse = float(np.sqrt(np.mean((interp_2d - truth_2d) ** 2)))
    assert rmse < 0.015

    # 1-D PointList including exact North and South Poles (no polar singularity)
    pole_lats = np.array([90.0, 90.0, 90.0, -90.0, -90.0, 0.0])
    pole_lons = np.array([0.0, 90.0, 215.0, 10.0, 270.0, 180.0])
    interp_pts = bilinear_healpix(src_vals, nside, pole_lats, pole_lons, ordering=ordering)
    assert interp_pts.shape == (6,)
    assert np.all(np.isfinite(interp_pts))
    # Exact pole value must be azimuth-invariant
    assert np.allclose(interp_pts[0:3], interp_pts[0], atol=1e-14)
    assert np.allclose(interp_pts[3:5], interp_pts[3], atol=1e-14)
    # Accurate against truth at poles (Y_2^0(+-90) = 1.0 -> truth = 3.0)
    assert abs(interp_pts[0] - 3.0) < 0.02
    assert abs(interp_pts[3] - 3.0) < 0.02


def test_bilinear_healpix_handles_nan_masks() -> None:
    """``bilinear_healpix`` returns NaN where all stencil neighbors are NaN."""
    nside = 4
    vals = np.full(nside2npix(nside), np.nan, dtype=np.float64)
    out = bilinear_healpix(vals, nside, np.array([0.0, 45.0, 90.0]), np.array([0.0, 120.0, 0.0]))
    assert np.all(np.isnan(out))


# ---------------------------------------------------------------------------
# Unit & BDD tests: healpix_conservative polar-cap chordal area defect
# ---------------------------------------------------------------------------


def test_bdd_healpix_conservative_polar_chordal_defect_densified_vs_chordal() -> None:
    """Given a HEALPix field, 4-vertex chordal quads exhibit ~10% polar area defect while
    densify_steps=8 reduces the polar chordal defect by >40x and improves conservation.
    """
    nside_in, nside_out = 8, 4
    all_pix = np.arange(nside2npix(nside_in), dtype=np.int64)
    _, lat_deg = pix2ang(nside_in, all_pix, ordering="NESTED")
    # Polar-concentrated positive field to expose polar-cap weighting defect
    values = 1.0 + 10.0 * np.exp(-((90.0 - np.abs(lat_deg)) / 10.0) ** 2)

    res_chordal = healpix_conservative(
        values, nside_in, nside_out, ordering="NESTED", densify_steps=1
    )
    res_dense = healpix_conservative(
        values, nside_in, nside_out, ordering="NESTED", densify_steps=8
    )

    assert isinstance(res_chordal, HealpixConservativeResult)
    assert isinstance(res_dense, HealpixConservativeResult)
    assert res_chordal.values.shape == (nside2npix(nside_out),)
    assert res_dense.values.shape == (nside2npix(nside_out),)

    # 4-vertex chordal quad at the pole has ~10% area defect (1 - 2*sqrt(2)/pi ~= 0.09968)
    assert 0.08 < res_chordal.chordal_area_defect_frac < 0.12
    # Boundary-densified polygon (densify_steps=8) reduces defect by >40x
    assert res_dense.chordal_area_defect_frac < 0.0025
    assert res_dense.chordal_area_defect_frac < res_chordal.chordal_area_defect_frac / 40.0
    # Densified conservative remap has strictly smaller conservation defect on polar field
    assert res_dense.conservation_defect_rel < res_chordal.conservation_defect_rel

    # Constant field is conserved to machine precision regardless of densification
    const_res = healpix_conservative(
        np.full(nside2npix(nside_in), 3.5),
        nside_in,
        nside_out,
        ordering="NESTED",
        densify_steps=8,
    )
    assert np.allclose(const_res.values, 3.5, atol=1e-13)
    assert const_res.conservation_defect_rel <= 1e-12


def test_healpix_conservative_nan_mask_and_refinement() -> None:
    """``healpix_conservative`` preserves NaN masks and supports refinement."""
    nside_in, nside_out = 4, 8
    values = np.full(nside2npix(nside_in), 2.0, dtype=np.float64)
    values[0] = np.nan

    res = healpix_conservative(values, nside_in, nside_out, ordering="NESTED", densify_steps=4)
    assert res.values.shape == (nside2npix(nside_out),)
    assert np.all(np.isnan(res.values[0:4]))
    assert np.allclose(res.values[4:], 2.0)
    assert res.conservation_defect_rel <= 1e-12


# ---------------------------------------------------------------------------
# Unit tests: topology feature extraction
# ---------------------------------------------------------------------------


def test_extract_healpix_topology_features_metric_units() -> None:
    """Topology features return exact metric units and polar chordal area defect."""
    feats = extract_healpix_topology_features(nside=16, ordering="NESTED")
    assert feats["nside"] == 16
    assert feats["npix"] == 12 * 16 * 16
    assert feats["ordering"] == "NESTED"
    expected_area_km2 = 4.0 * math.pi * EARTH_RADIUS_KM**2 / (12 * 16 * 16)
    assert math.isclose(feats["cell_area_km2"], expected_area_km2, rel_tol=1e-14)
    assert math.isclose(feats["nominal_spacing_km"], math.sqrt(expected_area_km2), rel_tol=1e-14)
    assert 0.08 < feats["polar_chordal_defect_frac"] < 0.12


# ---------------------------------------------------------------------------
# Integration tests: joint omni_gridder HEALPix + Zarr v3 translation
# ---------------------------------------------------------------------------


def test_integration_omni_gridder_healpix_zarr3_translation() -> None:
    """``translate_advisor_decision_to_omni_gridder`` validates HEALPix + Zarr v3 requests."""
    decision = AdvisorDecision(
        config_id="healpix_global_t2m_001",
        regime="healpix-global",
        variable="t2m",
        method="bilinear_healpix",
        semantics="smooth_intensive",
        src_crs="EPSG:4326",
        dst_crs="EPSG:4326",
        src_grid_kind="healpix",
        dst_grid_kind="rectilinear",
        healpix_nside=32,
        healpix_ordering="RING",
        predicted_q10=0.008,
        predicted_q50=0.015,
        predicted_q90=0.029,
        cqr_upper=0.034,
        in_envelope=True,
    )
    req = translate_advisor_decision_to_omni_gridder(decision, output_format="zarr3")
    assert req.method == "bilinear_healpix"
    assert req.output_format == "zarr3"
    assert req.src_grid_kind == "healpix"
    assert req.dst_grid_kind == "rectilinear"
    assert req.healpix_nside == 32
    assert req.healpix_ordering == "RING"
    assert req.env[OG_NETCDF_HDF5_BACKEND_ENV] == OG_PURE_RUST_HDF5_BACKEND

    params = req.to_og_job_params()
    assert params["method"] == "bilinear_healpix"
    assert params["output_format"] == "zarr3"
    assert params["src_grid_kind"] == "healpix"
    assert params["dst_grid_kind"] == "rectilinear"
    assert params["healpix_nside"] == 32
    assert params["healpix_ordering"] == "RING"

    # Conservative flux on HEALPix -> HEALPix with ud_grade and Zarr v3
    flux_decision = AdvisorDecision(
        config_id="healpix_precip_002",
        regime="healpix-global",
        variable="precip_rate",
        method="healpix_conservative",
        semantics="flux_extensive",
        src_crs="EPSG:4326",
        dst_crs="EPSG:4326",
        src_grid_kind="healpix",
        dst_grid_kind="healpix",
        healpix_nside=16,
        healpix_ordering="NESTED",
        predicted_q10=0.002,
        predicted_q50=0.005,
        predicted_q90=0.011,
        in_envelope=True,
    )
    flux_req = translate_advisor_decision_to_omni_gridder(flux_decision, output_format="zarr3")
    assert flux_req.method == "ud_grade"
    assert flux_req.quantity_class == "extensive"
    assert flux_req.output_format == "zarr3"
    assert flux_req.src_grid_kind == "healpix"
    assert flux_req.dst_grid_kind == "healpix"

    # Fail-closed: non-power-of-two healpix_nside refused
    with pytest.raises(JointContractError, match="invalid-healpix-nside"):
        translate_advisor_decision_to_omni_gridder(
            decision,
            healpix_nside=12,
        )

    # Fail-closed: rectangular sharding refused on HEALPix grids
    with pytest.raises(JointContractError, match="shard-"):
        translate_advisor_decision_to_omni_gridder(
            flux_decision,
            sharding=RectShardingSpec(tile_shape=(64, 64), dst_halo=0),
        )
