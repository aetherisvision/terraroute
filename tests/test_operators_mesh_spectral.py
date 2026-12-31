"""TDD unit, BDD, and integration tests for UGRID mesh and spherical harmonic operators.

Covers:
* Unstructured UGRID CSR / padded mesh operators (`mesh_nearest`, `mesh_bilinear`,
  `mesh_patch`, `mesh_conservative`, `mesh_conservative2`) across cubed-sphere
  quad and icosahedral triangular topologies.
* Exact integral mass conservation (``<= 1e-12`` relative defect) for 1st- and
  2nd-order conservative spherical cell-overlap remapping.
* Smooth-field accuracy hierarchy (nearest > bilinear > patch RMSE;
  conservative > conservative2 RMSE).
* Real spherical harmonic ($Y_l^m$) exact recovery of pure $Y_2^1$ and $Y_3^2$
  modes on regular and reduced Gaussian grids, plus Gibbs ringing detection on
  a sharp step front.
* Fail-closed refusals on malformed UGRID connectivity and invalid spectral
  truncation ``t_max``.
* Structured JSON logging emission via ``terraroute.logging_utils``.
"""

from __future__ import annotations

import io
import json
import logging

import numpy as np
import pytest

from terraroute.logging_utils import configure_structured_logging
from terraroute.study.operators.mesh import (
    MeshOperatorError,
    MeshRemapResult,
    UgridMeshSpec,
    mesh_bilinear,
    mesh_conservative,
    mesh_conservative2,
    mesh_nearest,
    mesh_patch,
)
from terraroute.study.operators.spectral import (
    SpectralOperatorError,
    SpectralRemapResult,
    evaluate_real_sph_harm,
    spherical_harmonic_regrid,
)


def _xyz_to_lonlat_deg(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert unit-sphere Cartesian coordinates ``(N, 3)`` to ``(lon_deg, lat_deg)``."""
    norms = np.linalg.norm(xyz, axis=1, keepdims=True)
    unit = xyz / norms
    lon_deg = np.degrees(np.arctan2(unit[:, 1], unit[:, 0]))
    lat_deg = np.degrees(np.arcsin(np.clip(unit[:, 2], -1.0, 1.0)))
    return lon_deg, lat_deg


def _rotation_matrix(alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Return a 3x3 Z-Y-X Euler rotation matrix for angles in radians."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta), np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cg, -sg], [0.0, sg, cg]])
    return rz @ ry @ rx


def _build_cubed_sphere_mesh(
    n_per_edge: int,
    *,
    rot_angles_rad: tuple[float, float, float] = (0.0, 0.0, 0.0),
    use_csr: bool = False,
) -> UgridMeshSpec:
    """Build a watertight global cubed-sphere quad UGRID mesh with ``6 * n^2`` faces."""
    rot = _rotation_matrix(*rot_angles_rad)
    # 6 cube faces: (center_normal, u_axis, v_axis) oriented so (u x v) == normal (CCW outward)
    panels = [
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
        (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
    ]

    node_map: dict[tuple[int, int, int], int] = {}
    node_coords: list[np.ndarray] = []
    faces: list[list[int]] = []
    grid = np.linspace(-1.0, 1.0, n_per_edge + 1)

    def _get_node(pt: np.ndarray) -> int:
        key = tuple(np.round(pt * 1e6).astype(int).tolist())
        if key not in node_map:
            node_map[key] = len(node_coords)
            node_coords.append(pt)
        return node_map[key]

    for normal, u_ax, v_ax in panels:
        for i in range(n_per_edge):
            for j in range(n_per_edge):
                corners = [
                    normal + grid[i] * u_ax + grid[j] * v_ax,
                    normal + grid[i + 1] * u_ax + grid[j] * v_ax,
                    normal + grid[i + 1] * u_ax + grid[j + 1] * v_ax,
                    normal + grid[i] * u_ax + grid[j + 1] * v_ax,
                ]
                face_ids = [_get_node(c) for c in corners]
                faces.append(face_ids)

    xyz = np.asarray(node_coords, dtype=np.float64)
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    xyz = xyz @ rot.T
    lon_deg, lat_deg = _xyz_to_lonlat_deg(xyz)

    if use_csr:
        offsets = np.arange(0, 4 * len(faces) + 1, 4, dtype=np.int64)
        indices = np.asarray([idx for f in faces for idx in f], dtype=np.int64)
        return UgridMeshSpec(
            node_lon_deg=lon_deg,
            node_lat_deg=lat_deg,
            face_node_connectivity=indices,
            face_node_offsets=offsets,
            mesh_topology="cubed_sphere",
        )
    return UgridMeshSpec(
        node_lon_deg=lon_deg,
        node_lat_deg=lat_deg,
        face_node_connectivity=np.asarray(faces, dtype=np.int64),
        mesh_topology="cubed_sphere",
    )


def _build_icosahedral_mesh(subdivisions: int = 1) -> UgridMeshSpec:
    """Build a watertight global icosahedral triangular mesh (ICON-like topology)."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    tris = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]

    vert_list = [v for v in verts]
    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}
        new_tris: list[tuple[int, int, int]] = []

        def _midpoint(
            i: int,
            j: int,
            cache: dict[tuple[int, int], int] = mid_cache,
        ) -> int:
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = vert_list[i] + vert_list[j]
                m = m / np.linalg.norm(m)
                cache[key] = len(vert_list)
                vert_list.append(m)
            return cache[key]

        for a, b, c in tris:
            ab = _midpoint(a, b)
            bc = _midpoint(b, c)
            ca = _midpoint(c, a)
            new_tris.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        tris = new_tris

    xyz = np.asarray(vert_list, dtype=np.float64)
    # Ensure outward CCW winding on every triangle
    oriented: list[tuple[int, int, int]] = []
    for a, b, c in tris:
        if np.dot(xyz[a], np.cross(xyz[b], xyz[c])) < 0.0:
            oriented.append((a, c, b))
        else:
            oriented.append((a, b, c))

    lon_deg, lat_deg = _xyz_to_lonlat_deg(xyz)
    return UgridMeshSpec(
        node_lon_deg=lon_deg,
        node_lat_deg=lat_deg,
        face_node_connectivity=np.asarray(oriented, dtype=np.int64),
        mesh_topology="triangular_icon",
    )


def _smooth_sphere_field(mesh: UgridMeshSpec) -> np.ndarray:
    """Evaluate a smooth positive analytic field at mesh face centroids."""
    xyz = mesh.face_centroids_xyz()
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    return 3.0 + 1.2 * z + 0.8 * (x**2 - y**2) + 0.5 * x * y * z


# ---------------------------------------------------------------------------
# Unstructured UGRID Mesh Tests
# ---------------------------------------------------------------------------


def test_ugrid_mesh_areas_sum_to_4pi() -> None:
    """Given watertight global quad and triangular meshes, total area equals 4*pi sr."""
    quad_mesh = _build_cubed_sphere_mesh(4, use_csr=True)
    tri_mesh = _build_icosahedral_mesh(subdivisions=1)
    assert quad_mesh.n_faces == 96
    assert tri_mesh.n_faces == 80
    assert np.isclose(np.sum(quad_mesh.face_areas()), 4.0 * np.pi, rtol=1e-12, atol=1e-12)
    assert np.isclose(np.sum(tri_mesh.face_areas()), 4.0 * np.pi, rtol=1e-12, atol=1e-12)


def test_mesh_conservative_preserves_mass_within_1e12() -> None:
    """Given global UGRID meshes, 1st-order conservative remapping conserves mass <= 1e-12."""
    src_mesh = _build_cubed_sphere_mesh(4, use_csr=True)
    dst_mesh = _build_icosahedral_mesh(subdivisions=1)
    src_values = _smooth_sphere_field(src_mesh)

    result = mesh_conservative(src_mesh, dst_mesh, src_values)

    assert isinstance(result, MeshRemapResult)
    assert result.method == "conservative"
    assert result.values.shape == (dst_mesh.n_faces,)
    assert result.nan_count == 0
    assert result.unmapped_frac == 0.0
    assert result.conservation_defect_rel <= 1e-12

    src_integral = float(np.sum(src_mesh.face_areas() * src_values))
    dst_integral = float(np.sum(dst_mesh.face_areas() * result.values))
    assert abs(dst_integral - src_integral) / abs(src_integral) <= 1e-12


def test_mesh_conservative2_improves_rmse_and_preserves_mass() -> None:
    """2nd-order conservative beats 1st-order RMSE on smooth flux while conserving mass <= 1e-12."""
    src_mesh = _build_cubed_sphere_mesh(5, rot_angles_rad=(0.25, -0.15, 0.35))
    dst_mesh = _build_cubed_sphere_mesh(6, rot_angles_rad=(-0.2, 0.3, -0.1), use_csr=True)
    src_values = _smooth_sphere_field(src_mesh)
    dst_truth = _smooth_sphere_field(dst_mesh)

    res1 = mesh_conservative(src_mesh, dst_mesh, src_values)
    res2 = mesh_conservative2(src_mesh, dst_mesh, src_values)

    assert res2.method == "conservative2"
    assert res2.nan_count == 0
    assert res2.conservation_defect_rel <= 1e-12

    rmse1 = float(np.sqrt(np.mean((res1.values - dst_truth) ** 2)))
    rmse2 = float(np.sqrt(np.mean((res2.values - dst_truth) ** 2)))
    assert rmse2 < rmse1


def test_mesh_bilinear_and_patch_smooth_field_accuracy_hierarchy() -> None:
    """On a smooth spherical field, RMSE improves monotonically: nearest > bilinear > patch."""
    src_mesh = _build_icosahedral_mesh(subdivisions=2)
    dst_mesh = _build_cubed_sphere_mesh(5, rot_angles_rad=(0.3, 0.2, -0.25))
    src_values = _smooth_sphere_field(src_mesh)
    dst_truth = _smooth_sphere_field(dst_mesh)

    res_nn = mesh_nearest(src_mesh, dst_mesh, src_values)
    res_bl = mesh_bilinear(src_mesh, dst_mesh, src_values)
    res_pt = mesh_patch(src_mesh, dst_mesh, src_values)

    assert res_nn.method == "nearest"
    assert res_bl.method == "bilinear"
    assert res_pt.method == "patch"
    assert res_nn.nan_count == 0
    assert res_bl.nan_count == 0
    assert res_pt.nan_count == 0

    rmse_nn = float(np.sqrt(np.mean((res_nn.values - dst_truth) ** 2)))
    rmse_bl = float(np.sqrt(np.mean((res_bl.values - dst_truth) ** 2)))
    rmse_pt = float(np.sqrt(np.mean((res_pt.values - dst_truth) ** 2)))

    assert rmse_bl < rmse_nn
    assert rmse_pt < rmse_bl


def test_mesh_all_methods_preserve_constant_field() -> None:
    """All five mesh operators reproduce a constant field to machine precision."""
    src_mesh = _build_cubed_sphere_mesh(3)
    dst_mesh = _build_icosahedral_mesh(subdivisions=1)
    src_const = np.full(src_mesh.n_faces, 288.15, dtype=np.float64)

    for fn in (mesh_nearest, mesh_bilinear, mesh_patch, mesh_conservative, mesh_conservative2):
        res = fn(src_mesh, dst_mesh, src_const)
        assert np.allclose(res.values, 288.15, rtol=1e-11, atol=1e-11)


def test_mesh_padded_mixed_polygon_connectivity() -> None:
    """UGRID 2-D connectivity with fill_value=-1 supports mixed triangle/quad faces."""
    lon = np.array([0.0, 2.0, 2.0, 0.0, 4.0], dtype=np.float64)
    lat = np.array([0.0, 0.0, 2.0, 2.0, 1.0], dtype=np.float64)
    conn = np.array([[0, 1, 2, 3], [1, 4, 2, -1]], dtype=np.int64)
    mesh = UgridMeshSpec(
        node_lon_deg=lon,
        node_lat_deg=lat,
        face_node_connectivity=conn,
        mesh_topology="coastal_fem",
    )
    assert mesh.n_faces == 2
    assert mesh.n_nodes == 5
    res = mesh_nearest(mesh, mesh, np.array([10.0, 20.0]))
    assert np.allclose(res.values, [10.0, 20.0])


def test_mesh_fail_closed_malformed_connectivity() -> None:
    """Malformed UGRID connectivity, coordinates, and topologies fail closed."""
    lon = np.array([0.0, 1.0, 1.0, 0.0])
    lat = np.array([0.0, 0.0, 1.0, 1.0])

    # Out-of-bounds node index
    with pytest.raises(MeshOperatorError, match="out of bounds"):
        UgridMeshSpec(lon, lat, np.array([[0, 1, 99]]))

    # Fewer than 3 vertices on a face
    with pytest.raises(MeshOperatorError, match="at least 3"):
        UgridMeshSpec(lon, lat, np.array([[0, 1, -1]]))

    # Non-monotonic CSR offsets
    with pytest.raises(MeshOperatorError, match="monotonic|CSR"):
        UgridMeshSpec(
            lon,
            lat,
            face_node_connectivity=np.array([0, 1, 2, 0, 2, 3]),
            face_node_offsets=np.array([0, 4, 3]),
        )

    # Latitude out of bounds
    with pytest.raises(MeshOperatorError, match="latitude"):
        UgridMeshSpec(lon, np.array([0.0, 95.0, 1.0, 1.0]), np.array([[0, 1, 2]]))

    # Unknown topology
    with pytest.raises(MeshOperatorError, match="topology"):
        UgridMeshSpec(lon, lat, np.array([[0, 1, 2]]), mesh_topology="unknown_mesh")  # type: ignore[arg-type]

    # Non-positive face_areas_sr
    with pytest.raises(MeshOperatorError, match="face_areas_sr"):
        UgridMeshSpec(lon, lat, np.array([[0, 1, 2]]), face_areas_sr=np.array([-0.1]))

    # Values shape mismatch
    valid_mesh = UgridMeshSpec(lon, lat, np.array([[0, 1, 2, 3]]), mesh_topology="voronoi_mpas")
    with pytest.raises(MeshOperatorError, match="values"):
        mesh_nearest(valid_mesh, valid_mesh, np.array([1.0, 2.0]))


def test_mesh_disjoint_regions_and_clockwise_winding() -> None:
    """Disjoint regional meshes report unmapped_frac=1.0; CW faces orient cleanly."""
    # Clockwise-wound quad around (0, 0)
    src_mesh = UgridMeshSpec(
        node_lon_deg=np.array([0.0, 0.0, 2.0, 2.0]),
        node_lat_deg=np.array([0.0, 2.0, 2.0, 0.0]),
        face_node_connectivity=np.array([[0, 1, 2, 3]]),
        mesh_topology="coastal_fem",
    )
    dst_mesh = UgridMeshSpec(
        node_lon_deg=np.array([60.0, 62.0, 62.0, 60.0]),
        node_lat_deg=np.array([30.0, 30.0, 32.0, 32.0]),
        face_node_connectivity=np.array([[0, 1, 2, 3]]),
        mesh_topology="coastal_fem",
    )
    assert float(src_mesh.face_areas()[0]) > 0.0

    res_cons = mesh_conservative(src_mesh, dst_mesh, np.array([42.0]))
    assert res_cons.unmapped_frac == 1.0
    assert res_cons.nan_count == 1

    res_nn = mesh_nearest(src_mesh, dst_mesh, np.array([42.0]), max_distance_rad=0.05)
    assert res_nn.unmapped_frac == 1.0
    assert res_nn.nan_count == 1


# ---------------------------------------------------------------------------
# Spherical Harmonic Spectral Operator Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("degree,order", [(2, 1), (3, 2), (3, -2)])
def test_spectral_exact_recovery_regular_grid(degree: int, order: int) -> None:
    """Given a pure Y_l^m mode on a regular lat-lon grid, regridding recovers it exactly."""
    src_lats = np.linspace(-82.5, 82.5, 24)
    src_lons = np.linspace(0.0, 360.0, 48, endpoint=False)
    dst_lats = np.linspace(-80.0, 80.0, 19)
    dst_lons = np.linspace(5.0, 365.0, 36, endpoint=False)

    src_lon2d, src_lat2d = np.meshgrid(src_lons, src_lats)
    dst_lon2d, dst_lat2d = np.meshgrid(dst_lons, dst_lats)

    src_field = evaluate_real_sph_harm(degree, order, src_lat2d, src_lon2d)
    dst_truth = evaluate_real_sph_harm(degree, order, dst_lat2d, dst_lon2d)

    result = spherical_harmonic_regrid(
        src_field,
        src_lats,
        src_lons,
        dst_lats,
        dst_lons,
        t_max=6,
        grid_type="regular",
    )

    assert isinstance(result, SpectralRemapResult)
    assert result.t_max == 6
    assert result.values.shape == (len(dst_lats), len(dst_lons))
    assert np.max(np.abs(result.values - dst_truth)) < 1e-10
    assert result.spectral_energy_retained_frac > 0.999
    assert result.gibbs_ringing_detected is False


def test_spectral_exact_recovery_reduced_gaussian_grid() -> None:
    """Given a reduced Gaussian point layout, pure Y_2^1 and Y_3^2 modes recover accurately."""
    ring_lats = np.linspace(-80.0, 80.0, 16)
    src_lat_list: list[float] = []
    src_lon_list: list[float] = []
    for lat in ring_lats:
        n_lon_ring = max(12, int(round(36 * np.cos(np.radians(lat)))))
        lons = np.linspace(0.0, 360.0, n_lon_ring, endpoint=False)
        src_lat_list.extend([float(lat)] * n_lon_ring)
        src_lon_list.extend(lons.tolist())

    src_lats = np.asarray(src_lat_list, dtype=np.float64)
    src_lons = np.asarray(src_lon_list, dtype=np.float64)
    dst_lats = np.array([-60.0, -30.0, 0.0, 30.0, 60.0, 45.0, -45.0])
    dst_lons = np.array([15.0, 75.0, 135.0, 195.0, 255.0, 315.0, 40.0])

    src_field = 1.5 * evaluate_real_sph_harm(2, 1, src_lats, src_lons) - 0.7 * (
        evaluate_real_sph_harm(3, 2, src_lats, src_lons)
    )
    dst_truth = 1.5 * evaluate_real_sph_harm(2, 1, dst_lats, dst_lons) - 0.7 * (
        evaluate_real_sph_harm(3, 2, dst_lats, dst_lons)
    )

    result = spherical_harmonic_regrid(
        src_field,
        src_lats,
        src_lons,
        dst_lats,
        dst_lons,
        t_max=5,
        grid_type="reduced_gaussian",
    )

    assert result.values.shape == dst_lats.shape
    assert np.max(np.abs(result.values - dst_truth)) < 1e-10
    assert result.spectral_energy_retained_frac > 0.999


def test_spectral_detects_gibbs_ringing_on_sharp_step_front() -> None:
    """Truncating a sharp equatorial step front triggers Gibbs overshoot detection."""
    src_lats = np.linspace(-87.5, 87.5, 36)
    src_lons = np.linspace(0.0, 360.0, 72, endpoint=False)
    dst_lats = np.linspace(-87.5, 87.5, 72)
    dst_lons = np.linspace(0.0, 360.0, 72, endpoint=False)

    _, src_lat2d = np.meshgrid(src_lons, src_lats)
    step_field = np.where(src_lat2d >= 0.0, 1.0, 0.0)

    result = spherical_harmonic_regrid(
        step_field,
        src_lats,
        src_lons,
        dst_lats,
        dst_lons,
        t_max=10,
        grid_type="regular",
    )

    assert result.gibbs_ringing_detected is True
    assert result.gibbs_overshoot_abs > 0.04
    assert 0.0 < result.spectral_energy_retained_frac < 1.0


def test_spectral_fail_closed_invalid_t_max_and_inputs() -> None:
    """Invalid t_max, grid_type, non-finite data, and shape mismatches fail closed."""
    src_lats = np.linspace(-80.0, 80.0, 10)
    src_lons = np.linspace(0.0, 360.0, 20, endpoint=False)
    field = np.ones((10, 20), dtype=np.float64)

    with pytest.raises(SpectralOperatorError, match="t_max"):
        spherical_harmonic_regrid(field, src_lats, src_lons, src_lats, src_lons, t_max=-1)

    with pytest.raises(SpectralOperatorError, match="t_max"):
        spherical_harmonic_regrid(field, src_lats, src_lons, src_lats, src_lons, t_max=12)

    with pytest.raises(SpectralOperatorError, match="grid_type"):
        spherical_harmonic_regrid(
            field,
            src_lats,
            src_lons,
            src_lats,
            src_lons,
            t_max=3,
            grid_type="healpix",  # type: ignore[arg-type]
        )

    bad_field = field.copy()
    bad_field[0, 0] = np.nan
    with pytest.raises(SpectralOperatorError, match="finite"):
        spherical_harmonic_regrid(bad_field, src_lats, src_lons, src_lats, src_lons, t_max=3)


# ---------------------------------------------------------------------------
# Structured JSON Logging Verification
# ---------------------------------------------------------------------------


def test_mesh_and_spectral_emit_structured_json_logs() -> None:
    """Both operators emit structured JSON records with event and severity context."""
    stream = io.StringIO()
    configure_structured_logging(
        "terraroute.study.operators.mesh",
        level=logging.INFO,
        stream=stream,
        trace_id="wave2b-test",
    )
    configure_structured_logging(
        "terraroute.study.operators.spectral",
        level=logging.INFO,
        stream=stream,
        trace_id="wave2b-test",
    )

    src_mesh = _build_cubed_sphere_mesh(2)
    dst_mesh = _build_cubed_sphere_mesh(2, rot_angles_rad=(0.1, 0.1, 0.1))
    mesh_conservative(src_mesh, dst_mesh, np.ones(src_mesh.n_faces))

    lats = np.linspace(-75.0, 75.0, 12)
    lons = np.linspace(0.0, 360.0, 24, endpoint=False)
    spherical_harmonic_regrid(np.ones((12, 24)), lats, lons, lats, lons, t_max=3)

    lines = [json.loads(line) for line in stream.getvalue().strip().splitlines() if line.strip()]
    events = {rec.get("event") for rec in lines}
    assert "mesh_remap_complete" in events
    assert "spectral_remap_complete" in events
    assert all(rec.get("trace_id") == "wave2b-test" for rec in lines)
