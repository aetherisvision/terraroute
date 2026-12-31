"""Unstructured UGRID CSR mesh regridding operators on the unit sphere.

Provides pure MIT/BSD NumPy/SciPy finite-volume and interpolation operators for
unstructured Earth-system meshes (FV3 cubed-sphere, MPAS Voronoi, ICON
triangular, and coastal finite-element meshes) represented in UGRID CSR or
padded 2-D face-node connectivity form:

* :func:`mesh_nearest` — spherical nearest-neighbor face lookup.
* :func:`mesh_bilinear` — local tangent-plane barycentric interpolation on the
  enclosing source-centroid triangle with spherical IDW boundary fallback.
* :func:`mesh_patch` — local least-squares quadratic polynomial recovery on
  the topological 1-ring (expanding to 2-ring if needed) UGRID stencil.
* :func:`mesh_conservative` — 1st-order exact spherical cell-overlap
  conservative remapping via Sutherland-Hodgman great-circle clipping.
* :func:`mesh_conservative2` — 2nd-order gradient-corrected conservative
  remapping preserving exact integral mass conservation.

All coordinates are spherical degrees (EPSG:4326 geographic lon/lat) projected
onto the unit sphere :math:`\\mathbb{S}^2` with areas in steradians. Malformed
UGRID connectivity, invalid coordinates, or shape mismatches fail closed with
:class:`MeshOperatorError`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

LOGGER = logging.getLogger(__name__)

MeshTopology = Literal["cubed_sphere", "voronoi_mpas", "triangular_icon", "coastal_fem"]
MeshRemapMethod = Literal["nearest", "bilinear", "patch", "conservative", "conservative2"]

VALID_MESH_TOPOLOGIES: frozenset[str] = frozenset(
    {"cubed_sphere", "voronoi_mpas", "triangular_icon", "coastal_fem"}
)

_CLIP_EPS = 1e-13
_DEDUP_EPS = 1e-12
_BARY_EPS = 1e-9
_AREA_EPS = 1e-15


class MeshOperatorError(ValueError):
    """Raised when a UGRID mesh specification or remap request fails validation."""


@dataclass(frozen=True)
class MeshRemapResult:
    """Output and conservation/coverage diagnostics for a UGRID mesh remap call.

    Attributes:
        values: Remapped 1-D ``float64`` array of length ``dst_mesh.n_faces``.
        method: Operator method identifier.
        conservation_defect_rel: Relative integral conservation defect
            ``|sum(A_dst * f_dst) - sum(A_src * f_src)| / max(|sum(A_src * f_src)|, 1e-15)``
            evaluated over finite mapped faces.
        unmapped_frac: Fraction of destination faces without valid mapped support.
        nan_count: Number of ``NaN`` entries in ``values``.
    """

    values: np.ndarray
    method: MeshRemapMethod
    conservation_defect_rel: float
    unmapped_frac: float
    nan_count: int


def _lonlat_deg_to_xyz(lon_deg: np.ndarray, lat_deg: np.ndarray) -> np.ndarray:
    """Convert geographic ``(lon_deg, lat_deg)`` arrays to unit-sphere ``(N, 3)`` XYZ."""
    lon_rad = np.radians(lon_deg)
    lat_rad = np.radians(lat_deg)
    cos_lat = np.cos(lat_rad)
    return np.column_stack((cos_lat * np.cos(lon_rad), cos_lat * np.sin(lon_rad), np.sin(lat_rad)))


def _tangent_basis(center_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct a right-handed orthonormal tangent basis ``(e1, e2)`` at ``center_xyz``."""
    ref = np.array([0.0, 0.0, 1.0]) if abs(center_xyz[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, center_xyz)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(center_xyz, e1)
    return e1, e2


def _spherical_triangle_area(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return signed solid angle (steradians) of unit-sphere triangle ``(a, b, c)``.

    Uses the Van Oosterom & Strackee (1983) formula, which avoids catastrophic
    cancellation for small or sliver spherical triangles.
    """
    num = float(np.dot(a, np.cross(b, c)))
    den = 1.0 + float(np.dot(a, b)) + float(np.dot(b, c)) + float(np.dot(c, a))
    return 2.0 * float(np.arctan2(num, den))


def _orient_polygon_ccw(verts: np.ndarray) -> np.ndarray:
    """Ensure a spherical polygon ``(K, 3)`` is counter-clockwise when viewed from outside."""
    signed_area = 0.0
    v0 = verts[0]
    for k in range(1, len(verts) - 1):
        signed_area += _spherical_triangle_area(v0, verts[k], verts[k + 1])
    if signed_area < 0.0:
        return verts[::-1].copy()
    return verts


def _spherical_polygon_area_and_centroid(verts: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute exact spherical area (sr) and unit-sphere area-weighted centroid."""
    if len(verts) < 3:
        return 0.0, np.zeros(3, dtype=np.float64)
    v0 = verts[0]
    total_area = 0.0
    weighted_center = np.zeros(3, dtype=np.float64)
    for k in range(1, len(verts) - 1):
        vk = verts[k]
        vk1 = verts[k + 1]
        tri_area = _spherical_triangle_area(v0, vk, vk1)
        if tri_area > 0.0:
            tri_center = v0 + vk + vk1
            norm = float(np.linalg.norm(tri_center))
            if norm > 0.0:
                weighted_center += tri_area * (tri_center / norm)
            total_area += tri_area
    c_norm = float(np.linalg.norm(weighted_center))
    if total_area <= _AREA_EPS or c_norm <= _AREA_EPS:
        fallback = np.mean(verts, axis=0)
        f_norm = float(np.linalg.norm(fallback))
        return max(total_area, 0.0), (fallback / f_norm if f_norm > 0.0 else v0)
    return total_area, weighted_center / c_norm


def _clip_polygon_against_plane(poly: list[np.ndarray], normal: np.ndarray) -> list[np.ndarray]:
    """Clip a spherical polygon against the half-space ``dot(x, normal) >= 0``."""
    n_verts = len(poly)
    if n_verts < 3:
        return []
    out: list[np.ndarray] = []
    prev = poly[-1]
    d_prev = float(np.dot(prev, normal))
    for curr in poly:
        d_curr = float(np.dot(curr, normal))
        prev_in = d_prev >= -_CLIP_EPS
        curr_in = d_curr >= -_CLIP_EPS
        if prev_in and curr_in:
            out.append(curr)
        elif prev_in and not curr_in:
            inter = abs(d_curr) * prev + abs(d_prev) * curr
            norm = float(np.linalg.norm(inter))
            if norm > _CLIP_EPS:
                out.append(inter / norm)
        elif not prev_in and curr_in:
            inter = abs(d_curr) * prev + abs(d_prev) * curr
            norm = float(np.linalg.norm(inter))
            if norm > _CLIP_EPS:
                out.append(inter / norm)
            out.append(curr)
        prev = curr
        d_prev = d_curr

    # Deduplicate consecutive near-identical vertices
    if len(out) < 3:
        return []
    deduped: list[np.ndarray] = [out[0]]
    for pt in out[1:]:
        if float(np.linalg.norm(pt - deduped[-1])) > _DEDUP_EPS:
            deduped.append(pt)
    if len(deduped) > 1 and float(np.linalg.norm(deduped[0] - deduped[-1])) <= _DEDUP_EPS:
        deduped.pop()
    return deduped if len(deduped) >= 3 else []


def _clip_spherical_polygons(subject: np.ndarray, clip_poly: np.ndarray) -> np.ndarray:
    """Intersect two CCW convex spherical polygons via Sutherland-Hodgman clipping."""
    poly = [subject[i] for i in range(len(subject))]
    n_clip = len(clip_poly)
    for k in range(n_clip):
        edge_normal = np.cross(clip_poly[k], clip_poly[(k + 1) % n_clip])
        norm = float(np.linalg.norm(edge_normal))
        if norm <= _CLIP_EPS:
            continue
        poly = _clip_polygon_against_plane(poly, edge_normal / norm)
        if not poly:
            return np.empty((0, 3), dtype=np.float64)
    return np.asarray(poly, dtype=np.float64)


@dataclass(frozen=True)
class UgridMeshSpec:
    """Validated UGRID unstructured mesh specification on the unit sphere.

    Supports either 2-D padded ``face_node_connectivity`` (with ``fill_value``
    padding for mixed-polygon meshes) or 1-D CSR ``face_node_connectivity``
    paired with ``face_node_offsets``.

    Attributes:
        node_lon_deg: 1-D node longitudes in degrees (finite).
        node_lat_deg: 1-D node latitudes in degrees in ``[-90, 90]``.
        face_node_connectivity: 2-D padded integer array ``(n_faces, max_nodes)``
            or 1-D CSR node index array when ``face_node_offsets`` is provided.
        face_node_offsets: Optional 1-D CSR offset array of length ``n_faces + 1``.
        face_areas_sr: Optional 1-D positive face areas in steradians.
        mesh_topology: Mesh topology identifier (``cubed_sphere``,
            ``voronoi_mpas``, ``triangular_icon``, or ``coastal_fem``).
        fill_value: Padding sentinel for 2-D connectivity (default ``-1``).
    """

    node_lon_deg: np.ndarray
    node_lat_deg: np.ndarray
    face_node_connectivity: np.ndarray
    face_node_offsets: np.ndarray | None = None
    face_areas_sr: np.ndarray | None = None
    mesh_topology: MeshTopology = "triangular_icon"
    fill_value: int = -1
    _csr_offsets: np.ndarray = field(init=False, repr=False)
    _csr_indices: np.ndarray = field(init=False, repr=False)
    _node_xyz: np.ndarray = field(init=False, repr=False)
    _face_areas_cache: np.ndarray = field(init=False, repr=False)
    _face_centroids_cache: np.ndarray = field(init=False, repr=False)
    _face_radii_cache: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.mesh_topology not in VALID_MESH_TOPOLOGIES:
            raise MeshOperatorError(
                f"Unsupported mesh_topology {self.mesh_topology!r}; "
                f"expected one of {sorted(VALID_MESH_TOPOLOGIES)}"
            )

        lon = np.asarray(self.node_lon_deg, dtype=np.float64)
        lat = np.asarray(self.node_lat_deg, dtype=np.float64)
        if lon.ndim != 1 or lat.ndim != 1 or lon.shape != lat.shape:
            raise MeshOperatorError("node_lon_deg and node_lat_deg must be 1-D of equal length")
        if lon.size < 3:
            raise MeshOperatorError("UGRID mesh must contain at least 3 nodes")
        if not (np.all(np.isfinite(lon)) and np.all(np.isfinite(lat))):
            raise MeshOperatorError("node_lon_deg and node_lat_deg must be finite")
        if np.any((lat < -90.0) | (lat > 90.0)):
            raise MeshOperatorError("node_lat_deg latitude must lie within [-90, 90] degrees")

        offsets, indices = self._normalize_connectivity(
            self.face_node_connectivity,
            self.face_node_offsets,
            n_nodes=lon.size,
            fill_value=self.fill_value,
        )
        n_faces = offsets.size - 1

        if self.face_areas_sr is not None:
            areas_in = np.asarray(self.face_areas_sr, dtype=np.float64)
            if areas_in.ndim != 1 or areas_in.size != n_faces:
                raise MeshOperatorError(
                    f"face_areas_sr must be 1-D with length {n_faces}, got shape {areas_in.shape}"
                )
            if not np.all(np.isfinite(areas_in)) or np.any(areas_in <= 0.0):
                raise MeshOperatorError("face_areas_sr must contain finite strictly positive areas")
            provided_areas: np.ndarray | None = areas_in
        else:
            provided_areas = None

        node_xyz = _lonlat_deg_to_xyz(lon, lat)
        centroids = np.empty((n_faces, 3), dtype=np.float64)
        computed_areas = np.empty(n_faces, dtype=np.float64)
        radii = np.empty(n_faces, dtype=np.float64)

        for f_idx in range(n_faces):
            start, end = int(offsets[f_idx]), int(offsets[f_idx + 1])
            verts = _orient_polygon_ccw(node_xyz[indices[start:end]])
            area, centroid = _spherical_polygon_area_and_centroid(verts)
            computed_areas[f_idx] = area
            centroids[f_idx] = centroid
            radii[f_idx] = float(np.max(np.linalg.norm(verts - centroid, axis=1)))

        object.__setattr__(self, "node_lon_deg", lon)
        object.__setattr__(self, "node_lat_deg", lat)
        object.__setattr__(self, "_csr_offsets", offsets)
        object.__setattr__(self, "_csr_indices", indices)
        object.__setattr__(self, "_node_xyz", node_xyz)
        object.__setattr__(
            self,
            "_face_areas_cache",
            provided_areas if provided_areas is not None else computed_areas,
        )
        object.__setattr__(self, "_face_centroids_cache", centroids)
        object.__setattr__(self, "_face_radii_cache", radii)

    @staticmethod
    def _normalize_connectivity(
        connectivity: np.ndarray,
        offsets_in: np.ndarray | None,
        *,
        n_nodes: int,
        fill_value: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate and normalize padded 2-D or 1-D CSR connectivity into CSR arrays."""
        conn = np.asarray(connectivity)
        if not np.issubdtype(conn.dtype, np.integer):
            raise MeshOperatorError("face_node_connectivity must have an integer dtype")
        conn = conn.astype(np.int64, copy=False)

        if offsets_in is not None:
            if conn.ndim != 1:
                raise MeshOperatorError(
                    "face_node_connectivity must be 1-D when face_node_offsets is provided"
                )
            offsets = np.asarray(offsets_in)
            if not np.issubdtype(offsets.dtype, np.integer) or offsets.ndim != 1:
                raise MeshOperatorError("face_node_offsets must be a 1-D integer CSR array")
            offsets = offsets.astype(np.int64, copy=False)
            if offsets.size < 2 or offsets[0] != 0 or offsets[-1] != conn.size:
                raise MeshOperatorError(
                    "CSR face_node_offsets must start at 0 and end at len(face_node_connectivity)"
                )
            counts = np.diff(offsets)
            if np.any(counts < 0):
                raise MeshOperatorError("CSR face_node_offsets must be monotonically increasing")
            if np.any(counts < 3):
                raise MeshOperatorError("Every UGRID face must have at least 3 vertices")
            if np.any((conn < 0) | (conn >= n_nodes)):
                raise MeshOperatorError("CSR face_node_connectivity contains out of bounds indices")
            return offsets, conn

        if conn.ndim != 2 or conn.shape[0] < 1 or conn.shape[1] < 3:
            raise MeshOperatorError(
                "2-D face_node_connectivity must have shape (n_faces >= 1, max_nodes >= 3)"
            )
        csr_offsets = [0]
        csr_indices: list[int] = []
        for row in conn:
            valid = [int(v) for v in row if int(v) != fill_value]
            if len(valid) < 3:
                raise MeshOperatorError("Every UGRID face must have at least 3 vertices")
            if any(v < 0 or v >= n_nodes for v in valid):
                raise MeshOperatorError("face_node_connectivity contains out of bounds indices")
            csr_indices.extend(valid)
            csr_offsets.append(len(csr_indices))
        return np.asarray(csr_offsets, dtype=np.int64), np.asarray(csr_indices, dtype=np.int64)

    @property
    def n_nodes(self) -> int:
        """Return total number of mesh nodes."""
        return int(self.node_lon_deg.size)

    @property
    def n_faces(self) -> int:
        """Return total number of mesh faces."""
        return int(self._csr_offsets.size - 1)

    def csr_connectivity(self) -> tuple[np.ndarray, np.ndarray]:
        """Return normalized ``(offsets, indices)`` CSR connectivity arrays."""
        return self._csr_offsets, self._csr_indices

    def face_vertices_xyz(self, face_idx: int) -> np.ndarray:
        """Return outward CCW unit-sphere vertices ``(K, 3)`` for ``face_idx``."""
        start = int(self._csr_offsets[face_idx])
        end = int(self._csr_offsets[face_idx + 1])
        return _orient_polygon_ccw(self._node_xyz[self._csr_indices[start:end]])

    def face_centroids_xyz(self) -> np.ndarray:
        """Return unit-sphere face centroids ``(n_faces, 3)``."""
        return self._face_centroids_cache

    def face_areas(self) -> np.ndarray:
        """Return face areas ``(n_faces,)`` in steradians."""
        return self._face_areas_cache

    def face_neighbors(self) -> list[np.ndarray]:
        """Build 1-ring vertex-sharing topological face adjacency from CSR connectivity."""
        node_to_faces: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for f_idx in range(self.n_faces):
            start = int(self._csr_offsets[f_idx])
            end = int(self._csr_offsets[f_idx + 1])
            for node_idx in self._csr_indices[start:end]:
                node_to_faces[int(node_idx)].append(f_idx)

        neighbors: list[np.ndarray] = []
        for f_idx in range(self.n_faces):
            start = int(self._csr_offsets[f_idx])
            end = int(self._csr_offsets[f_idx + 1])
            adj: set[int] = set()
            for node_idx in self._csr_indices[start:end]:
                adj.update(node_to_faces[int(node_idx)])
            adj.discard(f_idx)
            neighbors.append(np.asarray(sorted(adj), dtype=np.int64))
        return neighbors


def _validate_source_values(src_mesh: UgridMeshSpec, values: np.ndarray) -> np.ndarray:
    """Validate and coerce cell-centered source ``values`` to 1-D ``float64``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size != src_mesh.n_faces:
        raise MeshOperatorError(
            f"values must be 1-D of length {src_mesh.n_faces}, got shape {arr.shape}"
        )
    return arr


def _build_remap_result(
    src_mesh: UgridMeshSpec,
    dst_mesh: UgridMeshSpec,
    src_values: np.ndarray,
    dst_values: np.ndarray,
    *,
    method: MeshRemapMethod,
    unmapped_mask: np.ndarray,
) -> MeshRemapResult:
    """Compute conservation/coverage diagnostics, emit structured JSON log, and return result."""
    src_valid = np.isfinite(src_values)
    dst_valid = np.isfinite(dst_values)
    src_int = float(np.sum(src_mesh.face_areas()[src_valid] * src_values[src_valid]))
    dst_int = float(np.sum(dst_mesh.face_areas()[dst_valid] * dst_values[dst_valid]))
    defect_rel = abs(dst_int - src_int) / max(abs(src_int), _AREA_EPS)
    unmapped_frac = float(np.mean(unmapped_mask)) if unmapped_mask.size > 0 else 0.0
    nan_count = int(np.sum(~dst_valid))

    LOGGER.info(
        "UGRID mesh remap completed",
        extra={
            "event": "mesh_remap_complete",
            "method": method,
            "src_topology": src_mesh.mesh_topology,
            "dst_topology": dst_mesh.mesh_topology,
            "src_faces": src_mesh.n_faces,
            "dst_faces": dst_mesh.n_faces,
            "conservation_defect_rel": defect_rel,
            "unmapped_frac": unmapped_frac,
            "nan_count": nan_count,
        },
    )
    return MeshRemapResult(
        values=dst_values,
        method=method,
        conservation_defect_rel=defect_rel,
        unmapped_frac=unmapped_frac,
        nan_count=nan_count,
    )


def mesh_nearest(
    src_mesh: UgridMeshSpec,
    dst_mesh: UgridMeshSpec,
    values: np.ndarray,
    *,
    max_distance_rad: float | None = None,
) -> MeshRemapResult:
    """Remap cell-centered UGRID data via spherical nearest-neighbor face lookup.

    Args:
        src_mesh: Source UGRID mesh specification.
        dst_mesh: Destination UGRID mesh specification.
        values: 1-D source field of shape ``(src_mesh.n_faces,)``.
        max_distance_rad: Optional great-circle cutoff distance in radians;
            destination faces farther than this cutoff are left unmapped (``NaN``).

    Returns:
        :class:`MeshRemapResult` with nearest-neighbor remapped values.
    """
    src_vals = _validate_source_values(src_mesh, values)
    tree = cKDTree(src_mesh.face_centroids_xyz())
    dists, idx = tree.query(dst_mesh.face_centroids_xyz(), k=1)
    dst_vals = src_vals[idx].astype(np.float64, copy=True)

    unmapped = ~np.isfinite(dst_vals)
    if max_distance_rad is not None:
        if max_distance_rad <= 0.0:
            raise MeshOperatorError("max_distance_rad must be strictly positive")
        chord_cutoff = 2.0 * np.sin(0.5 * min(max_distance_rad, np.pi))
        too_far = dists > chord_cutoff
        dst_vals[too_far] = np.nan
        unmapped = unmapped | too_far

    return _build_remap_result(
        src_mesh,
        dst_mesh,
        src_vals,
        dst_vals,
        method="nearest",
        unmapped_mask=unmapped,
    )


def _barycentric_weights_origin(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray
) -> np.ndarray | None:
    """Return barycentric weights of ``(0, 0)`` in 2-D triangle ``(p0, p1, p2)`` if enclosed."""
    v0 = p1 - p0
    v1 = p2 - p0
    det = float(v0[0] * v1[1] - v0[1] * v1[0])
    if abs(det) <= 1e-14:
        return None
    w1 = float((-p0[0] * v1[1] + p0[1] * v1[0]) / det)
    w2 = float((v0[0] * (-p0[1]) - v0[1] * (-p0[0])) / det)
    w0 = 1.0 - w1 - w2
    if w0 >= -_BARY_EPS and w1 >= -_BARY_EPS and w2 >= -_BARY_EPS:
        weights = np.clip(np.array([w0, w1, w2], dtype=np.float64), 0.0, 1.0)
        return weights / float(np.sum(weights))
    return None


def mesh_bilinear(
    src_mesh: UgridMeshSpec,
    dst_mesh: UgridMeshSpec,
    values: np.ndarray,
    *,
    k_neighbors: int = 8,
) -> MeshRemapResult:
    """Remap UGRID data via tangent-plane barycentric interpolation with spherical IDW fallback.

    For each destination face centroid, the ``k_neighbors`` nearest finite source
    centroids are projected onto the local tangent plane. If an enclosing source
    triangle exists, exact barycentric weights are evaluated; otherwise, inverse
    squared spherical distance weighting provides a monotone boundary fallback.

    Args:
        src_mesh: Source UGRID mesh specification.
        dst_mesh: Destination UGRID mesh specification.
        values: 1-D source field of shape ``(src_mesh.n_faces,)``.
        k_neighbors: Candidate source centroids queried per destination face (``>= 3``).

    Returns:
        :class:`MeshRemapResult` with bilinear/barycentric remapped values.
    """
    src_vals = _validate_source_values(src_mesh, values)
    if k_neighbors < 3:
        raise MeshOperatorError("k_neighbors must be >= 3 for mesh_bilinear")

    valid_mask = np.isfinite(src_vals)
    valid_indices = np.flatnonzero(valid_mask)
    dst_vals = np.full(dst_mesh.n_faces, np.nan, dtype=np.float64)
    unmapped = np.ones(dst_mesh.n_faces, dtype=bool)
    if valid_indices.size == 0:
        return _build_remap_result(
            src_mesh, dst_mesh, src_vals, dst_vals, method="bilinear", unmapped_mask=unmapped
        )

    valid_xyz = src_mesh.face_centroids_xyz()[valid_indices]
    valid_vals = src_vals[valid_indices]
    k_query = min(k_neighbors, valid_indices.size)
    tree = cKDTree(valid_xyz)
    dst_xyz = dst_mesh.face_centroids_xyz()
    dists, nbrs = tree.query(dst_xyz, k=k_query)
    if k_query == 1:
        dists = dists[:, None]
        nbrs = nbrs[:, None]

    for j in range(dst_mesh.n_faces):
        if dists[j, 0] <= 1e-12:
            dst_vals[j] = valid_vals[nbrs[j, 0]]
            unmapped[j] = False
            continue

        center = dst_xyz[j]
        e1, e2 = _tangent_basis(center)
        pts_xyz = valid_xyz[nbrs[j]]
        delta = pts_xyz - center
        pts_2d = np.column_stack((delta @ e1, delta @ e2))

        found = False
        # Search triangles containing the nearest neighbor first for tightest support
        n_cand = pts_2d.shape[0]
        for a in range(min(3, n_cand)):
            for b in range(a + 1, n_cand):
                for c in range(b + 1, n_cand):
                    w = _barycentric_weights_origin(pts_2d[a], pts_2d[b], pts_2d[c])
                    if w is not None:
                        tri_vals = valid_vals[nbrs[j, [a, b, c]]]
                        dst_vals[j] = float(np.dot(w, tri_vals))
                        unmapped[j] = False
                        found = True
                        break
                if found:
                    break
            if found:
                break

        if not found:
            # Monotone spherical IDW fallback (power=2) for exterior/coastal boundary faces
            inv_w = 1.0 / np.maximum(dists[j] ** 2, 1e-24)
            dst_vals[j] = float(np.dot(inv_w, valid_vals[nbrs[j]]) / np.sum(inv_w))
            unmapped[j] = False

    return _build_remap_result(
        src_mesh, dst_mesh, src_vals, dst_vals, method="bilinear", unmapped_mask=unmapped
    )


def mesh_patch(
    src_mesh: UgridMeshSpec,
    dst_mesh: UgridMeshSpec,
    values: np.ndarray,
    *,
    min_stencil_size: int = 8,
) -> MeshRemapResult:
    """Remap UGRID data via local least-squares quadratic patch recovery on 1-ring stencils.

    For each destination face centroid, builds the topological 1-ring (expanding
    to 2-ring or nearest centroids when fewer than ``min_stencil_size`` finite
    faces are available), projects stencil centroids into the local tangent plane
    centered at the destination centroid, and fits a 2-D quadratic polynomial
    :math:`p(x, y) = c_0 + c_1 x + c_2 y + c_3 x^2 + c_4 xy + c_5 y^2` evaluated
    at the origin ``(0, 0)``.

    Args:
        src_mesh: Source UGRID mesh specification.
        dst_mesh: Destination UGRID mesh specification.
        values: 1-D source field of shape ``(src_mesh.n_faces,)``.
        min_stencil_size: Minimum finite stencil faces for quadratic recovery (``>= 6``).

    Returns:
        :class:`MeshRemapResult` with patch-recovered values.
    """
    src_vals = _validate_source_values(src_mesh, values)
    if min_stencil_size < 6:
        raise MeshOperatorError("min_stencil_size must be >= 6 for quadratic patch recovery")

    valid_mask = np.isfinite(src_vals)
    src_xyz = src_mesh.face_centroids_xyz()
    dst_xyz = dst_mesh.face_centroids_xyz()
    dst_vals = np.full(dst_mesh.n_faces, np.nan, dtype=np.float64)
    unmapped = np.ones(dst_mesh.n_faces, dtype=bool)

    valid_indices = np.flatnonzero(valid_mask)
    if valid_indices.size == 0:
        return _build_remap_result(
            src_mesh, dst_mesh, src_vals, dst_vals, method="patch", unmapped_mask=unmapped
        )

    neighbors = src_mesh.face_neighbors()
    tree = cKDTree(src_xyz[valid_indices])
    _, nearest_valid_pos = tree.query(dst_xyz, k=1)

    for j in range(dst_mesh.n_faces):
        seed = int(valid_indices[int(nearest_valid_pos[j])])
        stencil: set[int] = {seed}
        for nb in neighbors[seed]:
            if valid_mask[nb]:
                stencil.add(int(nb))
        if len(stencil) < min_stencil_size:
            frontier = list(stencil)
            for f_id in frontier:
                for nb in neighbors[f_id]:
                    if valid_mask[nb]:
                        stencil.add(int(nb))
        if len(stencil) < min_stencil_size and valid_indices.size >= min_stencil_size:
            k_fill = min(min_stencil_size, valid_indices.size)
            _, extra_pos = tree.query(dst_xyz[j], k=k_fill)
            for pos in np.atleast_1d(extra_pos):
                stencil.add(int(valid_indices[int(pos)]))

        idx_arr = np.asarray(sorted(stencil), dtype=np.int64)
        center = dst_xyz[j]
        e1, e2 = _tangent_basis(center)
        delta = src_xyz[idx_arr] - center
        x = delta @ e1
        y = delta @ e2
        f_stencil = src_vals[idx_arr]

        if idx_arr.size >= 6:
            design = np.column_stack((np.ones_like(x), x, y, x * x, x * y, y * y))
            dist_sq = x * x + y * y
            scale = float(np.mean(dist_sq)) + 1e-12
            weights = np.sqrt(1.0 / (dist_sq / scale + 0.1))
            coeffs, _, _, _ = np.linalg.lstsq(
                design * weights[:, None], f_stencil * weights, rcond=None
            )
            dst_vals[j] = float(coeffs[0])
        elif idx_arr.size >= 3:
            design = np.column_stack((np.ones_like(x), x, y))
            coeffs, _, _, _ = np.linalg.lstsq(design, f_stencil, rcond=None)
            dst_vals[j] = float(coeffs[0])
        else:
            dst_vals[j] = float(np.mean(f_stencil))
        unmapped[j] = False

    return _build_remap_result(
        src_mesh, dst_mesh, src_vals, dst_vals, method="patch", unmapped_mask=unmapped
    )


@dataclass(frozen=True)
class _OverlapTable:
    """Sparse spherical cell-overlap table between source and destination meshes."""

    src_idx: np.ndarray
    dst_idx: np.ndarray
    areas: np.ndarray
    centroids_xyz: np.ndarray


def _compute_spherical_overlaps(
    src_mesh: UgridMeshSpec, dst_mesh: UgridMeshSpec
) -> _OverlapTable:
    """Compute exact spherical cell-overlap areas and centroids via great-circle clipping."""
    src_centroids = src_mesh.face_centroids_xyz()
    dst_centroids = dst_mesh.face_centroids_xyz()
    src_radii = src_mesh._face_radii_cache
    dst_radii = dst_mesh._face_radii_cache
    max_src_radius = float(np.max(src_radii))

    src_polys = [src_mesh.face_vertices_xyz(i) for i in range(src_mesh.n_faces)]
    tree = cKDTree(src_centroids)

    src_list: list[int] = []
    dst_list: list[int] = []
    area_list: list[float] = []
    centroid_list: list[np.ndarray] = []

    for j in range(dst_mesh.n_faces):
        dst_poly = dst_mesh.face_vertices_xyz(j)
        search_r = float(dst_radii[j]) + max_src_radius + 1e-6
        candidates = tree.query_ball_point(dst_centroids[j], r=search_r)
        for i in candidates:
            clipped = _clip_spherical_polygons(src_polys[i], dst_poly)
            if clipped.shape[0] >= 3:
                area, centroid = _spherical_polygon_area_and_centroid(clipped)
                if area > _AREA_EPS:
                    src_list.append(int(i))
                    dst_list.append(j)
                    area_list.append(area)
                    centroid_list.append(centroid)

    if not area_list:
        return _OverlapTable(
            src_idx=np.empty(0, dtype=np.int64),
            dst_idx=np.empty(0, dtype=np.int64),
            areas=np.empty(0, dtype=np.float64),
            centroids_xyz=np.empty((0, 3), dtype=np.float64),
        )
    return _OverlapTable(
        src_idx=np.asarray(src_list, dtype=np.int64),
        dst_idx=np.asarray(dst_list, dtype=np.int64),
        areas=np.asarray(area_list, dtype=np.float64),
        centroids_xyz=np.asarray(centroid_list, dtype=np.float64),
    )


def mesh_conservative(
    src_mesh: UgridMeshSpec,
    dst_mesh: UgridMeshSpec,
    values: np.ndarray,
) -> MeshRemapResult:
    """Remap UGRID data via 1st-order area-weighted spherical cell-overlap conservation.

    Preserves global integral mass :math:`\\sum_j A_j \\hat{f}_j = \\sum_i A_i f_i`
    to machine precision (``<= 1e-12`` relative defect) for watertight domains.

    Args:
        src_mesh: Source UGRID mesh specification.
        dst_mesh: Destination UGRID mesh specification.
        values: 1-D source field of shape ``(src_mesh.n_faces,)``.

    Returns:
        :class:`MeshRemapResult` with 1st-order conservative remapped values.
    """
    src_vals = _validate_source_values(src_mesh, values)
    overlaps = _compute_spherical_overlaps(src_mesh, dst_mesh)

    num = np.zeros(dst_mesh.n_faces, dtype=np.float64)
    den = np.zeros(dst_mesh.n_faces, dtype=np.float64)

    if overlaps.areas.size > 0:
        valid_ov = np.isfinite(src_vals[overlaps.src_idx])
        s_idx = overlaps.src_idx[valid_ov]
        d_idx = overlaps.dst_idx[valid_ov]
        w_area = overlaps.areas[valid_ov]
        np.add.at(num, d_idx, w_area * src_vals[s_idx])
        np.add.at(den, d_idx, w_area)

    mapped = den > _AREA_EPS
    dst_vals = np.full(dst_mesh.n_faces, np.nan, dtype=np.float64)
    dst_vals[mapped] = num[mapped] / den[mapped]

    return _build_remap_result(
        src_mesh,
        dst_mesh,
        src_vals,
        dst_vals,
        method="conservative",
        unmapped_mask=~mapped,
    )


def _estimate_source_gradients(
    src_mesh: UgridMeshSpec, src_vals: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate tangent-plane linear gradients on each source face from its 1-ring stencil.

    Returns:
        Tuple ``(grads_2d, basis_e1, basis_e2)`` with shapes
        ``(n_faces, 2)``, ``(n_faces, 3)``, and ``(n_faces, 3)``.
    """
    n_faces = src_mesh.n_faces
    centroids = src_mesh.face_centroids_xyz()
    neighbors = src_mesh.face_neighbors()
    valid_mask = np.isfinite(src_vals)

    grads = np.zeros((n_faces, 2), dtype=np.float64)
    e1_all = np.empty((n_faces, 3), dtype=np.float64)
    e2_all = np.empty((n_faces, 3), dtype=np.float64)

    for i in range(n_faces):
        e1, e2 = _tangent_basis(centroids[i])
        e1_all[i] = e1
        e2_all[i] = e2
        if not valid_mask[i]:
            continue
        nbs = [int(nb) for nb in neighbors[i] if valid_mask[nb]]
        if len(nbs) < 2:
            continue
        nb_arr = np.asarray(nbs, dtype=np.int64)
        delta = centroids[nb_arr] - centroids[i]
        dx = delta @ e1
        dy = delta @ e2
        df = src_vals[nb_arr] - src_vals[i]
        design = np.column_stack((dx, dy))
        g, _, _, _ = np.linalg.lstsq(design, df, rcond=None)
        grads[i] = g

    return grads, e1_all, e2_all


def mesh_conservative2(
    src_mesh: UgridMeshSpec,
    dst_mesh: UgridMeshSpec,
    values: np.ndarray,
) -> MeshRemapResult:
    """Remap UGRID data via 2nd-order gradient-corrected spherical conservative overlap.

    Extends :func:`mesh_conservative` with a 1-ring tangent-plane linear
    reconstruction centered on each source cell's area-weighted overlap centroid.
    Centering on the overlap-weighted mean guarantees that the gradient
    correction sums identically to zero across each source cell, achieving
    2nd-order smooth-field accuracy while preserving exact global integral mass
    (``<= 1e-12`` relative defect).

    Args:
        src_mesh: Source UGRID mesh specification.
        dst_mesh: Destination UGRID mesh specification.
        values: 1-D source field of shape ``(src_mesh.n_faces,)``.

    Returns:
        :class:`MeshRemapResult` with 2nd-order conservative remapped values.
    """
    src_vals = _validate_source_values(src_mesh, values)
    overlaps = _compute_spherical_overlaps(src_mesh, dst_mesh)
    grads, e1_all, e2_all = _estimate_source_gradients(src_mesh, src_vals)
    src_centroids = src_mesh.face_centroids_xyz()

    num = np.zeros(dst_mesh.n_faces, dtype=np.float64)
    den = np.zeros(dst_mesh.n_faces, dtype=np.float64)

    if overlaps.areas.size > 0:
        valid_ov = np.isfinite(src_vals[overlaps.src_idx])
        s_idx = overlaps.src_idx[valid_ov]
        d_idx = overlaps.dst_idx[valid_ov]
        w_area = overlaps.areas[valid_ov]
        ov_xyz = overlaps.centroids_xyz[valid_ov]

        delta = ov_xyz - src_centroids[s_idx]
        dx = np.einsum("ij,ij->i", delta, e1_all[s_idx])
        dy = np.einsum("ij,ij->i", delta, e2_all[s_idx])

        # Subtract overlap-area-weighted mean displacement per source cell so
        # sum_j A_{j,i} * grad_i . (d_{j,i} - mean_d_i) == 0 identically.
        src_area_sum = np.zeros(src_mesh.n_faces, dtype=np.float64)
        src_dx_sum = np.zeros(src_mesh.n_faces, dtype=np.float64)
        src_dy_sum = np.zeros(src_mesh.n_faces, dtype=np.float64)
        np.add.at(src_area_sum, s_idx, w_area)
        np.add.at(src_dx_sum, s_idx, w_area * dx)
        np.add.at(src_dy_sum, s_idx, w_area * dy)

        safe_area = np.where(src_area_sum > _AREA_EPS, src_area_sum, 1.0)
        mean_dx = src_dx_sum / safe_area
        mean_dy = src_dy_sum / safe_area

        grad_corr = grads[s_idx, 0] * (dx - mean_dx[s_idx]) + grads[s_idx, 1] * (
            dy - mean_dy[s_idx]
        )
        contrib = w_area * (src_vals[s_idx] + grad_corr)
        np.add.at(num, d_idx, contrib)
        np.add.at(den, d_idx, w_area)

    mapped = den > _AREA_EPS
    dst_vals = np.full(dst_mesh.n_faces, np.nan, dtype=np.float64)
    dst_vals[mapped] = num[mapped] / den[mapped]

    return _build_remap_result(
        src_mesh,
        dst_mesh,
        src_vals,
        dst_vals,
        method="conservative2",
        unmapped_mask=~mapped,
    )
