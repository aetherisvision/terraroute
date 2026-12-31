"""Pure MIT/Apache vectorized spherical HEALPix indexing and regridding operators.

Implements the Hierarchical Equal Area isoLatitude Pixelization (Górski et al.
2005, *ApJ* 622, 759; Calabretta & Roukema 2007, *MNRAS* 381, 865) strictly in
vectorized NumPy with zero GPL dependencies (``healpy`` is never imported).

Provided capabilities:
- Exact ``RING`` <-> ``NESTED`` index bijection (:func:`ring_to_nest`,
  :func:`nest_to_ring`) for any power-of-two ``nside >= 1``.
- Exact pixel-center spherical coordinates (:func:`pix2ang`, :func:`ang2pix`)
  in degrees (``lon_deg`` in ``[0, 360)``, ``lat_deg`` in ``[-90, 90]``) and
  equal-area cell geometry (:func:`nside2npix`, :func:`cell_area_sr`,
  :func:`cell_area_km2`).
- Exact hierarchical ``ud_grade`` coarsening and refinement (:func:`ud_grade`)
  supporting intensive (area-mean / replication) and extensive (cell-total sum
  / equal split) semantics with NaN mask preservation and machine-precision
  global integral conservation.
- Singularity-free two-ring 4-pixel iso-latitude angular bilinear interpolation
  (:func:`bilinear_healpix`) onto arbitrary 2-D lat/lon grids or 1-D PointLists.
- Spherical polygon overlap conservative remapping (:func:`healpix_conservative`)
  comparing 4-vertex chordal spherical quads (``densify_steps=1``) against
  boundary-densified spherical polygons (``densify_steps >= 4``), explicitly
  quantifying the polar-cap chordal area defect (~10% for chordal quads).
- Metric-unit topology feature extraction
  (:func:`extract_healpix_topology_features`).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from terraroute.study.operators.geographic import EARTH_RADIUS_KM

logger = logging.getLogger(__name__)

HealpixOrdering = Literal["RING", "NESTED"]
VALID_ORDERINGS: tuple[HealpixOrdering, ...] = ("RING", "NESTED")

# Górski et al. (2005) base-resolution face offsets for faces 0..11.
_JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int64)
_JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], dtype=np.int64)


@dataclass(frozen=True)
class HealpixConservativeResult:
    """Output and area/conservation diagnostics from :func:`healpix_conservative`.

    Attributes:
        values: Remapped 1-D float64 HEALPix array of length ``12 * nside_out**2``
            in the requested ``ordering``.
        nside_in: Source HEALPix resolution parameter (power of two ``>= 1``).
        nside_out: Destination HEALPix resolution parameter (power of two ``>= 1``).
        ordering: Pixel ordering scheme (``"RING"`` or ``"NESTED"``).
        densify_steps: Number of boundary segments per pixel edge (``1`` = 4-vertex
            chordal spherical quad; ``>= 4`` = boundary-densified spherical polygon).
        chordal_area_defect_frac: Maximum relative spherical polygon area defect
            ``max_p |A_poly(p) - A_exact| / A_exact`` across source pixels
            (attained on the polar-cap pixels touching the poles).
        mean_area_defect_frac: Mean relative spherical polygon area defect across
            all source pixels.
        conservation_defect_rel: Relative global exact-area integral conservation
            defect between input and remapped finite cells (dimensionless).
    """

    values: np.ndarray
    nside_in: int
    nside_out: int
    ordering: HealpixOrdering
    densify_steps: int
    chordal_area_defect_frac: float
    mean_area_defect_frac: float
    conservation_defect_rel: float


def validate_nside(nside: int) -> int:
    """Validate that ``nside`` is a positive integer power of two.

    Args:
        nside: Candidate HEALPix resolution parameter.

    Returns:
        Validated ``int`` ``nside >= 1``.

    Raises:
        ValueError: If ``nside`` is a ``bool``, not an integer, ``< 1``, or not
            a power of two.
    """
    if isinstance(nside, bool) or not isinstance(nside, (int, np.integer)):
        raise ValueError(f"nside must be an integer power of two >= 1, got {nside!r}")
    val = int(nside)
    if val < 1 or (val & (val - 1)) != 0:
        raise ValueError(f"nside must be a positive power of two, got {val}")
    return val


def normalize_ordering(ordering: str) -> HealpixOrdering:
    """Validate and canonicalize a HEALPix pixel ordering name.

    Args:
        ordering: Pixel ordering string (``"RING"`` or ``"NESTED"``, case-insensitive).

    Returns:
        Canonical uppercase ``"RING"`` or ``"NESTED"``.

    Raises:
        ValueError: If ``ordering`` is not ``"RING"`` or ``"NESTED"``.
    """
    if not isinstance(ordering, str):
        raise ValueError(f"ordering must be 'RING' or 'NESTED', got {ordering!r}")
    upper = ordering.strip().upper()
    if upper not in VALID_ORDERINGS:
        raise ValueError(
            f"invalid HEALPix ordering {ordering!r}; expected one of {VALID_ORDERINGS}"
        )
    return upper  # type: ignore[return-value]


def nside2npix(nside: int) -> int:
    """Return total pixel count ``npix = 12 * nside**2`` for a valid ``nside``."""
    n = validate_nside(nside)
    return 12 * n * n


def cell_area_sr(nside: int) -> float:
    """Return exact equal-area HEALPix pixel solid angle ``4*pi / npix`` in steradians."""
    return (4.0 * math.pi) / float(nside2npix(nside))


def cell_area_km2(nside: int, *, radius_km: float = EARTH_RADIUS_KM) -> float:
    """Return exact equal-area HEALPix pixel area in km^2 on a sphere of ``radius_km``."""
    return cell_area_sr(nside) * float(radius_km) * float(radius_km)


def _validate_pix_array(nside: int, pix: np.ndarray | int) -> np.ndarray:
    """Convert pixel indices to int64 array and fail closed on out-of-range indices."""
    npix = nside2npix(nside)
    arr = np.asarray(pix, dtype=np.int64)
    if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) >= npix):
        raise ValueError(f"HEALPix pixel indices must lie in [0, {npix - 1}] for nside={nside}")
    return arr


def _deinterleave_bits(ipf: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """De-interleave Morton (Z-order) bits of ``ipf`` into ``(ix, iy)`` face indices."""
    ix = np.zeros_like(ipf, dtype=np.int64)
    iy = np.zeros_like(ipf, dtype=np.int64)
    for bit in range(order):
        ix |= ((ipf >> (2 * bit)) & 1) << bit
        iy |= ((ipf >> (2 * bit + 1)) & 1) << bit
    return ix, iy


def _interleave_bits(ix: np.ndarray, iy: np.ndarray, order: int) -> np.ndarray:
    """Interleave ``(ix, iy)`` face indices into Morton (Z-order) index ``ipf``."""
    ipf = np.zeros_like(ix, dtype=np.int64)
    for bit in range(order):
        ipf |= ((ix >> bit) & 1) << (2 * bit)
        ipf |= ((iy >> bit) & 1) << (2 * bit + 1)
    return ipf


def _nest_to_xyf(nside: int, pix_nest: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert ``NESTED`` pixel indices into ``(face, ix, iy)``."""
    order = nside.bit_length() - 1
    npface = nside * nside
    face = pix_nest >> (2 * order)
    ipf = pix_nest & (npface - 1)
    ix, iy = _deinterleave_bits(ipf, order)
    return face, ix, iy


def _xyf_to_nest(
    nside: int,
    face: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
) -> np.ndarray:
    """Convert ``(face, ix, iy)`` into ``NESTED`` pixel indices."""
    order = nside.bit_length() - 1
    ipf = _interleave_bits(ix, iy, order)
    return (face << (2 * order)) | ipf


def _ring_to_ring_coords(
    nside: int,
    pix_ring: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decompose ``RING`` indices into ``(iring, iph, nr, kshift)``.

    ``iring`` is 1-based in ``[1, 4*nside - 1]``, ``iph`` is 1-based in
    ``[1, 4*nr]``, ``nr`` is the quarter-ring pixel count, and ``kshift`` is
    ``0`` or ``1``.
    """
    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)

    iring = np.empty_like(pix_ring, dtype=np.int64)
    iph = np.empty_like(pix_ring, dtype=np.int64)
    nr = np.empty_like(pix_ring, dtype=np.int64)
    kshift = np.zeros_like(pix_ring, dtype=np.int64)

    north_mask = pix_ring < ncap
    south_mask = pix_ring >= (npix - ncap)
    eq_mask = ~(north_mask | south_mask)

    if np.any(north_mask):
        p = pix_ring[north_mask]
        ir = np.floor(0.5 * (1.0 + np.sqrt(1.0 + 2.0 * p.astype(np.float64)))).astype(np.int64)
        # Exact integer boundary correction against float64 rounding
        ir -= (2 * ir * (ir - 1) > p).astype(np.int64)
        ir += (2 * ir * (ir + 1) <= p).astype(np.int64)
        iring[north_mask] = ir
        iph[north_mask] = p - 2 * ir * (ir - 1) + 1
        nr[north_mask] = ir

    if np.any(eq_mask):
        p = pix_ring[eq_mask] - ncap
        stride = 4 * nside
        ir = (p // stride) + nside
        iring[eq_mask] = ir
        iph[eq_mask] = (p % stride) + 1
        nr[eq_mask] = nside
        kshift[eq_mask] = (ir - nside) & 1

    if np.any(south_mask):
        p = npix - pix_ring[south_mask]
        irs = np.floor(0.5 * (1.0 + np.sqrt(2.0 * p.astype(np.float64) - 1.0))).astype(np.int64)
        irs -= (2 * irs * (irs - 1) >= p).astype(np.int64)
        irs += (2 * irs * (irs + 1) < p).astype(np.int64)
        iring[south_mask] = 4 * nside - irs
        iph[south_mask] = 4 * irs + 1 - (p - 2 * irs * (irs - 1))
        nr[south_mask] = irs

    return iring, iph, nr, kshift


def _xyf_to_ring(
    nside: int,
    face: np.ndarray,
    ix: np.ndarray,
    iy: np.ndarray,
) -> np.ndarray:
    """Convert ``(face, ix, iy)`` into ``RING`` pixel indices."""
    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)
    jr = _JRLL[face] * nside - ix - iy - 1

    nr = np.empty_like(jr, dtype=np.int64)
    n_before = np.empty_like(jr, dtype=np.int64)
    kshift = np.zeros_like(jr, dtype=np.int64)

    north_mask = jr < nside
    south_mask = jr > (3 * nside)
    eq_mask = ~(north_mask | south_mask)

    if np.any(north_mask):
        jr_n = jr[north_mask]
        nr[north_mask] = jr_n
        n_before[north_mask] = 2 * jr_n * (jr_n - 1)

    if np.any(eq_mask):
        jr_e = jr[eq_mask]
        nr[eq_mask] = nside
        n_before[eq_mask] = ncap + 4 * nside * (jr_e - nside)
        kshift[eq_mask] = (jr_e - nside) & 1

    if np.any(south_mask):
        nr_s = 4 * nside - jr[south_mask]
        nr[south_mask] = nr_s
        n_before[south_mask] = npix - 2 * nr_s * (nr_s + 1)

    jp = (_JPLL[face] * nr + ix - iy + 1 + kshift) >> 1
    ring_len = 4 * nr
    jp = np.where(jp > ring_len, jp - ring_len, jp)
    jp = np.where(jp < 1, jp + ring_len, jp)
    return n_before + jp - 1


def _ring_to_xyf(nside: int, pix_ring: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert ``RING`` pixel indices into ``(face, ix, iy)``."""
    iring, iph, nr, kshift = _ring_to_ring_coords(nside, pix_ring)

    face = np.empty_like(pix_ring, dtype=np.int64)
    ix = np.empty_like(pix_ring, dtype=np.int64)
    iy = np.empty_like(pix_ring, dtype=np.int64)

    north_mask = iring < nside
    south_mask = iring > (3 * nside)
    eq_mask = ~(north_mask | south_mask)

    if np.any(north_mask):
        ir_n = iring[north_mask]
        ip0 = iph[north_mask] - 1
        face[north_mask] = ip0 // ir_n
        ipt = ip0 % ir_n
        ix[north_mask] = nside - ir_n + ipt
        iy[north_mask] = nside - 1 - ipt

    if np.any(south_mask):
        nr_s = nr[south_mask]
        ip0 = iph[south_mask] - 1
        face[south_mask] = 8 + (ip0 // nr_s)
        ipt = ip0 % nr_s
        ix[south_mask] = ipt
        iy[south_mask] = nr_s - 1 - ipt

    if np.any(eq_mask):
        ir_e = iring[eq_mask]
        t = 2 * iph[eq_mask] - 1 - kshift[eq_mask]
        mod8 = 8 * nside
        two_n = 2 * nside
        u = (t - ir_e - 1 + nside) % mod8
        v = (t + ir_e - 1 + nside) % mod8
        q_x = u // two_n
        q_y = v // two_n
        ix[eq_mask] = (u % two_n) >> 1
        iy[eq_mask] = nside - 1 - ((v % two_n) >> 1)

        band = (q_y - q_x) & 3
        # band == 1 -> north faces 0..3; band == 2 -> equatorial faces 4..7;
        # band == 3 -> south faces 8..11
        f_eq = np.where(
            band == 1,
            q_x,
            np.where(band == 2, 4 + ((q_x + 1) & 3), 8 + ((q_x + 1) & 3)),
        )
        face[eq_mask] = f_eq

    return face, ix, iy


def ring_to_nest(nside: int, pix: np.ndarray | int) -> np.ndarray:
    """Convert ``RING`` pixel indices to ``NESTED`` pixel indices.

    Args:
        nside: HEALPix resolution parameter (power of two ``>= 1``).
        pix: Integer or ndarray of ``RING`` indices in ``[0, 12*nside**2 - 1]``.

    Returns:
        ``int64`` ndarray of ``NESTED`` pixel indices with the same shape as ``pix``.
    """
    n = validate_nside(nside)
    arr = _validate_pix_array(n, pix)
    face, ix, iy = _ring_to_xyf(n, arr)
    return _xyf_to_nest(n, face, ix, iy)


def nest_to_ring(nside: int, pix: np.ndarray | int) -> np.ndarray:
    """Convert ``NESTED`` pixel indices to ``RING`` pixel indices.

    Args:
        nside: HEALPix resolution parameter (power of two ``>= 1``).
        pix: Integer or ndarray of ``NESTED`` indices in ``[0, 12*nside**2 - 1]``.

    Returns:
        ``int64`` ndarray of ``RING`` pixel indices with the same shape as ``pix``.
    """
    n = validate_nside(nside)
    arr = _validate_pix_array(n, pix)
    face, ix, iy = _nest_to_xyf(n, arr)
    return _xyf_to_ring(n, face, ix, iy)


def pix2ang(
    nside: int,
    pix: np.ndarray | int,
    ordering: HealpixOrdering = "RING",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact HEALPix pixel-center coordinates ``(lon_deg, lat_deg)``.

    Args:
        nside: HEALPix resolution parameter (power of two ``>= 1``).
        pix: Pixel indices in ``[0, 12*nside**2 - 1]``.
        ordering: Pixel ordering (``"RING"`` or ``"NESTED"``).

    Returns:
        Tuple ``(lon_deg, lat_deg)`` of ``float64`` ndarrays with ``lon_deg`` in
        ``[0, 360)`` and ``lat_deg`` in ``[-90, 90]``.
    """
    n = validate_nside(nside)
    ord_norm = normalize_ordering(ordering)
    arr = _validate_pix_array(n, pix)
    ring_pix = nest_to_ring(n, arr) if ord_norm == "NESTED" else arr

    iring, iph, nr, kshift = _ring_to_ring_coords(n, ring_pix)
    z = np.empty(ring_pix.shape, dtype=np.float64)
    phi = np.empty(ring_pix.shape, dtype=np.float64)

    north_mask = iring < n
    south_mask = iring > (3 * n)
    eq_mask = ~(north_mask | south_mask)
    denom_cap = 3.0 * float(n * n)

    if np.any(north_mask):
        ir_f = iring[north_mask].astype(np.float64)
        z[north_mask] = 1.0 - (ir_f * ir_f) / denom_cap
        phi[north_mask] = (math.pi / (2.0 * ir_f)) * (iph[north_mask].astype(np.float64) - 0.5)

    if np.any(eq_mask):
        ir_f = iring[eq_mask].astype(np.float64)
        z[eq_mask] = (4.0 / 3.0) - (2.0 * ir_f) / (3.0 * float(n))
        s = 0.5 * (1.0 + kshift[eq_mask].astype(np.float64))
        phi[eq_mask] = (math.pi / (2.0 * float(n))) * (iph[eq_mask].astype(np.float64) - s)

    if np.any(south_mask):
        nr_f = nr[south_mask].astype(np.float64)
        z[south_mask] = -1.0 + (nr_f * nr_f) / denom_cap
        phi[south_mask] = (math.pi / (2.0 * nr_f)) * (iph[south_mask].astype(np.float64) - 0.5)

    lat_deg = np.degrees(np.arcsin(np.clip(z, -1.0, 1.0)))
    lon_deg = np.degrees(phi) % 360.0
    return lon_deg, lat_deg


def ang2pix(
    nside: int,
    lon_deg: np.ndarray | float,
    lat_deg: np.ndarray | float,
    ordering: HealpixOrdering = "RING",
) -> np.ndarray:
    """Map spherical coordinates ``(lon_deg, lat_deg)`` to HEALPix pixel indices.

    Args:
        nside: HEALPix resolution parameter (power of two ``>= 1``).
        lon_deg: Longitude(s) in degrees (any real value, wrapped modulo 360).
        lat_deg: Latitude(s) in degrees in ``[-90, 90]``.
        ordering: Desired output pixel ordering (``"RING"`` or ``"NESTED"``).

    Returns:
        ``int64`` ndarray of pixel indices in ``[0, 12*nside**2 - 1]``.

    Raises:
        ValueError: If any ``lat_deg`` lies outside ``[-90, 90]`` or is non-finite.
    """
    n = validate_nside(nside)
    ord_norm = normalize_ordering(ordering)
    lon_arr, lat_arr = np.broadcast_arrays(
        np.asarray(lon_deg, dtype=np.float64),
        np.asarray(lat_deg, dtype=np.float64),
    )
    if lon_arr.size > 0 and (
        not np.all(np.isfinite(lon_arr))
        or not np.all(np.isfinite(lat_arr))
        or float(np.min(lat_arr)) < -90.0
        or float(np.max(lat_arr)) > 90.0
    ):
        raise ValueError("lon_deg and lat_deg must be finite with lat_deg in [-90, 90]")

    lat_rad = np.radians(lat_arr)
    phi = np.radians(lon_arr) % (2.0 * math.pi)
    z = np.sin(lat_rad)
    za = np.abs(z)
    tt = phi / (0.5 * math.pi)

    out_ring = np.empty(lon_arr.shape, dtype=np.int64)
    eq_mask = za <= (2.0 / 3.0)
    cap_mask = ~eq_mask
    npix = 12 * n * n
    ncap = 2 * n * (n - 1)

    if np.any(eq_mask):
        temp1 = float(n) * (0.5 + tt[eq_mask])
        temp2 = float(n) * 0.75 * z[eq_mask]
        jp = np.floor(temp1 - temp2).astype(np.int64)
        jm = np.floor(temp1 + temp2).astype(np.int64)
        ir = n + 1 + jp - jm
        kshift = 1 - (ir & 1)
        ip = ((jp + jm - n + kshift + 1) >> 1) % (4 * n)
        out_ring[eq_mask] = ncap + (ir - 1) * (4 * n) + ip

    if np.any(cap_mask):
        tt_c = tt[cap_mask]
        tp = tt_c - np.floor(tt_c)
        # Use half-angle identity 1 - |sin(lat)| = 2*sin^2((pi/2 - |lat|)/2)
        # to avoid catastrophic cancellation near +-90 deg.
        half_colat = 0.5 * (0.5 * math.pi - np.abs(lat_rad[cap_mask]))
        one_minus_za = 2.0 * np.sin(half_colat) ** 2
        tmp = float(n) * np.sqrt(3.0 * np.maximum(one_minus_za, 0.0))
        jp = np.floor(tp * tmp).astype(np.int64)
        jm = np.floor((1.0 - tp) * tmp).astype(np.int64)
        ir = np.clip(jp + jm + 1, 1, n)
        ip = np.floor(tt_c * ir).astype(np.int64) % (4 * ir)
        z_c = z[cap_mask]
        out_ring[cap_mask] = np.where(
            z_c > 0.0,
            2 * ir * (ir - 1) + ip,
            npix - 2 * ir * (ir + 1) + ip,
        )

    if ord_norm == "NESTED":
        return ring_to_nest(n, out_ring)
    return out_ring


def _xyf_frac_to_unit_vec(
    face: np.ndarray,
    xf: np.ndarray,
    yf: np.ndarray,
) -> np.ndarray:
    """Map continuous base-face coordinates ``(xf, yf) in [0, 1]^2`` to unit vectors in R^3."""
    jr = _JRLL[face].astype(np.float64) - xf - yf
    jpll_f = _JPLL[face].astype(np.float64)

    z = np.empty_like(jr, dtype=np.float64)
    phi = np.zeros_like(jr, dtype=np.float64)

    north_mask = jr < 1.0
    south_mask = jr > 3.0
    eq_mask = ~(north_mask | south_mask)

    if np.any(north_mask):
        jr_n = jr[north_mask]
        z[north_mask] = 1.0 - (jr_n * jr_n) / 3.0
        safe_jr = np.where(jr_n > 0.0, jr_n, 1.0)
        phi_n = (0.25 * math.pi) * (
            jpll_f[north_mask]
            + np.where(jr_n > 0.0, (xf[north_mask] - yf[north_mask]) / safe_jr, 0.0)
        )
        phi[north_mask] = phi_n

    if np.any(eq_mask):
        z[eq_mask] = (4.0 / 3.0) - (2.0 / 3.0) * jr[eq_mask]
        phi[eq_mask] = (0.25 * math.pi) * (jpll_f[eq_mask] + xf[eq_mask] - yf[eq_mask])

    if np.any(south_mask):
        nr_s = 4.0 - jr[south_mask]
        z[south_mask] = -1.0 + (nr_s * nr_s) / 3.0
        safe_nr = np.where(nr_s > 0.0, nr_s, 1.0)
        phi_s = (0.25 * math.pi) * (
            jpll_f[south_mask]
            + np.where(nr_s > 0.0, (xf[south_mask] - yf[south_mask]) / safe_nr, 0.0)
        )
        phi[south_mask] = phi_s

    z_clamped = np.clip(z, -1.0, 1.0)
    sin_theta = np.sqrt(np.maximum(1.0 - z_clamped * z_clamped, 0.0))
    return np.stack([sin_theta * np.cos(phi), sin_theta * np.sin(phi), z_clamped], axis=-1)


def pixel_polygon_areas_sr(
    nside: int,
    *,
    ordering: HealpixOrdering = "NESTED",
    densify_steps: int = 8,
) -> np.ndarray:
    """Compute exact spherical polygon areas (steradians) of HEALPix cells.

    Each pixel boundary is sampled with ``densify_steps`` equal-parameter segments
    along each of its four base-face edges (``4 * densify_steps`` vertices total).
    Setting ``densify_steps=1`` yields the 4-vertex chordal spherical quad;
    setting ``densify_steps >= 4`` densifies the curved polar-cap boundaries.

    Solid angles are evaluated with the van Oosterom & Strackee (1983) spherical
    triangle-fan formula from each pixel center vector.

    Args:
        nside: HEALPix resolution parameter (power of two ``>= 1``).
        ordering: Pixel ordering (``"RING"`` or ``"NESTED"``).
        densify_steps: Segments per edge (integer ``>= 1``).

    Returns:
        1-D ``float64`` array of length ``12 * nside**2`` giving each pixel's
        spherical polygon area in steradians.
    """
    n = validate_nside(nside)
    ord_norm = normalize_ordering(ordering)
    if isinstance(densify_steps, bool) or not isinstance(densify_steps, int) or densify_steps < 1:
        raise ValueError(f"densify_steps must be a positive integer, got {densify_steps!r}")

    npix = nside2npix(n)
    all_pix = np.arange(npix, dtype=np.int64)
    if ord_norm == "NESTED":
        face, ix, iy = _nest_to_xyf(n, all_pix)
    else:
        face, ix, iy = _ring_to_xyf(n, all_pix)

    inv_n = 1.0 / float(n)
    t = np.arange(densify_steps, dtype=np.float64) / float(densify_steps)
    # 4 CCW edges in (dx, dy) within [0, 1]^2:
    # South->East: (t, 0); East->North: (1, t); North->West: (1-t, 1); West->South: (0, 1-t)
    dx = np.concatenate([t, np.ones_like(t), 1.0 - t, np.zeros_like(t)])
    dy = np.concatenate([np.zeros_like(t), t, np.ones_like(t), 1.0 - t])

    face_grid = np.broadcast_to(face[:, None], (npix, dx.size))
    xf = (ix[:, None].astype(np.float64) + dx[None, :]) * inv_n
    yf = (iy[:, None].astype(np.float64) + dy[None, :]) * inv_n

    verts = _xyf_frac_to_unit_vec(face_grid, xf, yf)  # (npix, 4*S, 3)
    centers = _xyf_frac_to_unit_vec(
        face,
        (ix.astype(np.float64) + 0.5) * inv_n,
        (iy.astype(np.float64) + 0.5) * inv_n,
    )  # (npix, 3)

    v1 = verts
    v2 = np.roll(verts, shift=-1, axis=1)
    c = centers[:, None, :]

    # van Oosterom & Strackee (1983): tan(Omega/2) = (c . (v1 x v2)) / (1 + c.v1 + c.v2 + v1.v2)
    cross = np.cross(v1, v2)
    num = np.sum(c * cross, axis=-1)
    den = (
        1.0
        + np.sum(c * v1, axis=-1)
        + np.sum(c * v2, axis=-1)
        + np.sum(v1 * v2, axis=-1)
    )
    tri_areas = 2.0 * np.arctan2(num, den)
    return np.abs(np.sum(tri_areas, axis=1))


def ud_grade(
    values: np.ndarray,
    nside_in: int,
    nside_out: int,
    ordering: HealpixOrdering = "NESTED",
    extensive: bool = False,
) -> np.ndarray:
    """Exact hierarchical HEALPix coarsening or refinement (``ud_grade``).

    For coarsening (``nside_out < nside_in``), each parent aggregates its
    ``4^k`` nested children via mean (``extensive=False``) or sum
    (``extensive=True``). For refinement (``nside_out > nside_in``), each
    parent replicates its value (``extensive=False``) or splits it equally by
    ``1 / 4^k`` (``extensive=True``). NaN masks are preserved: a parent whose
    children are all NaN remains NaN, and a NaN parent refines to NaN children.

    Args:
        values: 1-D array of length ``12 * nside_in**2``.
        nside_in: Source HEALPix ``nside`` (power of two ``>= 1``).
        nside_out: Destination HEALPix ``nside`` (power of two ``>= 1``).
        ordering: Ordering of both input and output arrays (``"NESTED"`` or ``"RING"``).
        extensive: ``False`` for intensive/density fields (conserves area-weighted
            integral), ``True`` for cell-total extensive fields (conserves sum).

    Returns:
        1-D ``float64`` array of length ``12 * nside_out**2`` in ``ordering``.
    """
    n_in = validate_nside(nside_in)
    n_out = validate_nside(nside_out)
    ord_norm = normalize_ordering(ordering)

    arr = np.asarray(values, dtype=np.float64)
    npix_in = nside2npix(n_in)
    if arr.ndim != 1 or arr.shape[0] != npix_in:
        raise ValueError(f"values must be a 1-D array of length {npix_in}, got shape {arr.shape}")

    if ord_norm == "RING":
        ring_for_nest = nest_to_ring(n_in, np.arange(npix_in, dtype=np.int64))
        nest_in = arr[ring_for_nest]
    else:
        nest_in = arr

    if n_out == n_in:
        nest_out = nest_in.copy()
    elif n_out < n_in:
        ratio = (n_in // n_out) ** 2
        blocks = nest_in.reshape(nside2npix(n_out), ratio)
        finite_mask = np.isfinite(blocks)
        valid_counts = np.sum(finite_mask, axis=1)
        safe_blocks = np.where(finite_mask, blocks, 0.0)
        block_sums = np.sum(safe_blocks, axis=1)
        if extensive:
            nest_out = np.where(valid_counts > 0, block_sums, np.nan)
        else:
            nest_out = np.where(
                valid_counts > 0,
                block_sums / np.where(valid_counts > 0, valid_counts, 1),
                np.nan,
            )
    else:
        ratio = (n_out // n_in) ** 2
        if extensive:
            nest_out = np.repeat(nest_in / float(ratio), ratio)
        else:
            nest_out = np.repeat(nest_in, ratio)

    if ord_norm == "RING":
        npix_out = nside2npix(n_out)
        nest_for_ring = ring_to_nest(n_out, np.arange(npix_out, dtype=np.int64))
        result = nest_out[nest_for_ring]
    else:
        result = nest_out

    logger.debug(
        "Completed HEALPix ud_grade",
        extra={
            "event": "healpix_ud_grade",
            "nside_in": n_in,
            "nside_out": n_out,
            "ordering": ord_norm,
            "extensive": extensive,
        },
    )
    return result


def _ring_geometry_table(nside: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute iso-latitude ring colatitudes, offsets, pixel counts, and phase shifts."""
    n_rings = 4 * nside - 1
    rings = np.arange(1, n_rings + 1, dtype=np.int64)
    z = np.empty(n_rings, dtype=np.float64)
    n_before = np.empty(n_rings, dtype=np.int64)
    ring_len = np.empty(n_rings, dtype=np.int64)
    phi0 = np.empty(n_rings, dtype=np.float64)

    north = rings < nside
    south = rings > (3 * nside)
    eq = ~(north | south)
    denom_cap = 3.0 * float(nside * nside)
    npix = 12 * nside * nside
    ncap = 2 * nside * (nside - 1)

    if np.any(north):
        r_n = rings[north]
        r_f = r_n.astype(np.float64)
        z[north] = 1.0 - (r_f * r_f) / denom_cap
        n_before[north] = 2 * r_n * (r_n - 1)
        ring_len[north] = 4 * r_n
        phi0[north] = math.pi / (4.0 * r_f)

    if np.any(eq):
        r_e = rings[eq]
        r_f = r_e.astype(np.float64)
        kshift = (r_e - nside) & 1
        z[eq] = (4.0 / 3.0) - (2.0 * r_f) / (3.0 * float(nside))
        n_before[eq] = ncap + 4 * nside * (r_e - nside)
        ring_len[eq] = 4 * nside
        phi0[eq] = np.where(kshift == 0, math.pi / (4.0 * float(nside)), 0.0)

    if np.any(south):
        nr_s = 4 * nside - rings[south]
        nr_f = nr_s.astype(np.float64)
        z[south] = -1.0 + (nr_f * nr_f) / denom_cap
        n_before[south] = npix - 2 * nr_s * (nr_s + 1)
        ring_len[south] = 4 * nr_s
        phi0[south] = math.pi / (4.0 * nr_f)

    thetas = np.arccos(np.clip(z, -1.0, 1.0))
    return thetas, n_before, ring_len, phi0


def _ring_azimuth_interp(
    ring_values: np.ndarray,
    ring_idx: np.ndarray,
    phi: np.ndarray,
    n_before: np.ndarray,
    ring_len: np.ndarray,
    phi0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return left/right pixel values and weights for azimuthal interpolation on ``ring_idx``."""
    rlen = ring_len[ring_idx]
    dphi = (2.0 * math.pi) / rlen.astype(np.float64)
    u = ((phi - phi0[ring_idx]) % (2.0 * math.pi)) / dphi
    j0 = np.floor(u).astype(np.int64) % rlen
    j1 = (j0 + 1) % rlen
    w1 = u - np.floor(u)
    w0 = 1.0 - w1
    base = n_before[ring_idx]
    v0 = ring_values[base + j0]
    v1 = ring_values[base + j1]
    return v0, v1, w0, w1


def bilinear_healpix(
    values: np.ndarray,
    nside: int,
    target_lats_deg: np.ndarray | float,
    target_lons_deg: np.ndarray | float,
    ordering: HealpixOrdering = "RING",
) -> np.ndarray:
    """Two-ring 4-pixel iso-latitude angular bilinear interpolation on HEALPix.

    Interpolates smoothly onto arbitrary 2-D lat/lon grids or 1-D PointLists
    without polar singularities. Above the northernmost ring (or below the
    southernmost ring), blends continuously toward the 4-pixel polar-cap mean
    so values at ``+/-90`` deg are azimuth-invariant.

    Args:
        values: 1-D source HEALPix array of length ``12 * nside**2``.
        nside: Source HEALPix ``nside`` (power of two ``>= 1``).
        target_lats_deg: Target latitude(s) in degrees in ``[-90, 90]``.
        target_lons_deg: Target longitude(s) in degrees.
        ordering: Pixel ordering of ``values`` (``"RING"`` or ``"NESTED"``).

    Returns:
        ``float64`` ndarray matching the broadcast shape of
        ``(target_lats_deg, target_lons_deg)``.
    """
    n = validate_nside(nside)
    ord_norm = normalize_ordering(ordering)
    npix = nside2npix(n)

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != npix:
        raise ValueError(f"values must be a 1-D array of length {npix}, got shape {arr.shape}")

    if ord_norm == "NESTED":
        nest_for_ring = ring_to_nest(n, np.arange(npix, dtype=np.int64))
        ring_vals = arr[nest_for_ring]
    else:
        ring_vals = arr

    lats, lons = np.broadcast_arrays(
        np.asarray(target_lats_deg, dtype=np.float64),
        np.asarray(target_lons_deg, dtype=np.float64),
    )
    out_shape = lats.shape
    lat_flat = lats.ravel()
    lon_flat = lons.ravel()

    if lat_flat.size > 0 and (
        not np.all(np.isfinite(lat_flat))
        or not np.all(np.isfinite(lon_flat))
        or float(np.min(lat_flat)) < -90.0
        or float(np.max(lat_flat)) > 90.0
    ):
        raise ValueError(
            "target_lats_deg and target_lons_deg must be finite with lats in [-90, 90]"
        )

    theta = np.radians(90.0 - lat_flat)
    phi = np.radians(lon_flat) % (2.0 * math.pi)

    ring_thetas, n_before, ring_len, phi0 = _ring_geometry_table(n)
    n_rings = ring_thetas.size
    out = np.full(lat_flat.shape, np.nan, dtype=np.float64)

    north_cap = theta < ring_thetas[0]
    south_cap = theta > ring_thetas[-1]
    interior = ~(north_cap | south_cap)

    if np.any(interior):
        th_i = theta[interior]
        ph_i = phi[interior]
        hi = np.clip(np.searchsorted(ring_thetas, th_i, side="right"), 1, n_rings - 1)
        lo = hi - 1
        w_theta = (th_i - ring_thetas[lo]) / (ring_thetas[hi] - ring_thetas[lo])
        w_top = 1.0 - w_theta

        v00, v01, wa0, wa1 = _ring_azimuth_interp(ring_vals, lo, ph_i, n_before, ring_len, phi0)
        v10, v11, wb0, wb1 = _ring_azimuth_interp(ring_vals, hi, ph_i, n_before, ring_len, phi0)

        stencil_v = np.stack([v00, v01, v10, v11], axis=-1)
        stencil_w = np.stack([w_top * wa0, w_top * wa1, w_theta * wb0, w_theta * wb1], axis=-1)
        valid = np.isfinite(stencil_v)
        w_sum = np.sum(np.where(valid, stencil_w, 0.0), axis=-1)
        v_sum = np.sum(np.where(valid, stencil_w * stencil_v, 0.0), axis=-1)
        out[interior] = np.where(w_sum > 0.0, v_sum / np.where(w_sum > 0.0, w_sum, 1.0), np.nan)

    if np.any(north_cap):
        th_n = theta[north_cap]
        ph_n = phi[north_cap]
        r0_idx = np.zeros(th_n.shape, dtype=np.int64)
        v0, v1, wa0, wa1 = _ring_azimuth_interp(ring_vals, r0_idx, ph_n, n_before, ring_len, phi0)
        ring0_vals = ring_vals[0:4]
        valid_r0 = np.isfinite(ring0_vals)
        pole_mean = float(np.mean(ring0_vals[valid_r0])) if np.any(valid_r0) else math.nan

        w_ring = th_n / ring_thetas[0]
        w_pole = 1.0 - w_ring
        stencil_v = np.stack([np.full_like(v0, pole_mean), v0, v1], axis=-1)
        stencil_w = np.stack([w_pole, w_ring * wa0, w_ring * wa1], axis=-1)
        valid = np.isfinite(stencil_v)
        w_sum = np.sum(np.where(valid, stencil_w, 0.0), axis=-1)
        v_sum = np.sum(np.where(valid, stencil_w * stencil_v, 0.0), axis=-1)
        out[north_cap] = np.where(w_sum > 0.0, v_sum / np.where(w_sum > 0.0, w_sum, 1.0), np.nan)

    if np.any(south_cap):
        th_s = theta[south_cap]
        ph_s = phi[south_cap]
        rlast_idx = np.full(th_s.shape, n_rings - 1, dtype=np.int64)
        v0, v1, wa0, wa1 = _ring_azimuth_interp(
            ring_vals, rlast_idx, ph_s, n_before, ring_len, phi0
        )
        ring_last_vals = ring_vals[npix - 4 : npix]
        valid_rl = np.isfinite(ring_last_vals)
        pole_mean = float(np.mean(ring_last_vals[valid_rl])) if np.any(valid_rl) else math.nan

        w_ring = (math.pi - th_s) / (math.pi - ring_thetas[-1])
        w_pole = 1.0 - w_ring
        stencil_v = np.stack([np.full_like(v0, pole_mean), v0, v1], axis=-1)
        stencil_w = np.stack([w_pole, w_ring * wa0, w_ring * wa1], axis=-1)
        valid = np.isfinite(stencil_v)
        w_sum = np.sum(np.where(valid, stencil_w, 0.0), axis=-1)
        v_sum = np.sum(np.where(valid, stencil_w * stencil_v, 0.0), axis=-1)
        out[south_cap] = np.where(w_sum > 0.0, v_sum / np.where(w_sum > 0.0, w_sum, 1.0), np.nan)

    return out.reshape(out_shape)


def healpix_conservative(
    values: np.ndarray,
    nside_in: int,
    nside_out: int,
    ordering: HealpixOrdering = "NESTED",
    densify_steps: int = 8,
) -> HealpixConservativeResult:
    """Spherical polygon overlap conservative remap between HEALPix resolutions.

    Weights each hierarchical overlap cell by its spherical polygon area computed
    with ``densify_steps`` segments per edge. Comparing ``densify_steps=1``
    (4-vertex chordal spherical quads) against ``densify_steps >= 4``
    (boundary-densified spherical polygons) exposes and resolves the ~10%
    polar-cap chordal area defect of HEALPix cells touching the poles.

    Args:
        values: 1-D intensive/flux-density source array of length ``12 * nside_in**2``.
        nside_in: Source HEALPix ``nside`` (power of two ``>= 1``).
        nside_out: Destination HEALPix ``nside`` (power of two ``>= 1``).
        ordering: Pixel ordering of both input and output (``"NESTED"`` or ``"RING"``).
        densify_steps: Boundary segments per edge (``1`` = chordal quad; default ``8``).

    Returns:
        :class:`HealpixConservativeResult` carrying remapped values,
        ``chordal_area_defect_frac``, ``mean_area_defect_frac``, and
        ``conservation_defect_rel``.
    """
    n_in = validate_nside(nside_in)
    n_out = validate_nside(nside_out)
    ord_norm = normalize_ordering(ordering)
    npix_in = nside2npix(n_in)
    npix_out = nside2npix(n_out)

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != npix_in:
        raise ValueError(f"values must be a 1-D array of length {npix_in}, got shape {arr.shape}")

    if ord_norm == "RING":
        ring_for_nest = nest_to_ring(n_in, np.arange(npix_in, dtype=np.int64))
        nest_in = arr[ring_for_nest]
    else:
        nest_in = arr

    poly_areas_in = pixel_polygon_areas_sr(n_in, ordering="NESTED", densify_steps=densify_steps)
    exact_area_in = cell_area_sr(n_in)
    exact_area_out = cell_area_sr(n_out)
    rel_area_defects = np.abs(poly_areas_in - exact_area_in) / exact_area_in
    chordal_defect_frac = float(np.max(rel_area_defects))
    mean_defect_frac = float(np.mean(rel_area_defects))

    if n_out == n_in:
        nest_out = nest_in.copy()
    elif n_out < n_in:
        ratio = (n_in // n_out) ** 2
        val_blocks = nest_in.reshape(npix_out, ratio)
        area_blocks = poly_areas_in.reshape(npix_out, ratio)
        finite_mask = np.isfinite(val_blocks)
        w_blocks = np.where(finite_mask, area_blocks, 0.0)
        w_sum = np.sum(w_blocks, axis=1)
        wv_sum = np.sum(np.where(finite_mask, w_blocks * val_blocks, 0.0), axis=1)
        nest_out = np.where(w_sum > 0.0, wv_sum / np.where(w_sum > 0.0, w_sum, 1.0), np.nan)
    else:
        ratio = (n_out // n_in) ** 2
        nest_out = np.repeat(nest_in, ratio)

    # Exact global area-weighted integral conservation defect over finite cells
    finite_in = np.isfinite(nest_in)
    finite_out = np.isfinite(nest_out)
    int_in = float(np.sum(nest_in[finite_in]) * exact_area_in) if np.any(finite_in) else 0.0
    int_out = float(np.sum(nest_out[finite_out]) * exact_area_out) if np.any(finite_out) else 0.0
    denom = max(abs(int_in), 1e-30)
    conservation_defect_rel = (
        abs(int_out - int_in) / denom if (int_in != 0.0 or int_out != 0.0) else 0.0
    )

    if ord_norm == "RING":
        nest_for_ring = ring_to_nest(n_out, np.arange(npix_out, dtype=np.int64))
        out_vals = nest_out[nest_for_ring]
    else:
        out_vals = nest_out

    logger.info(
        "Completed HEALPix spherical polygon conservative remap",
        extra={
            "event": "healpix_conservative_remap",
            "nside_in": n_in,
            "nside_out": n_out,
            "ordering": ord_norm,
            "densify_steps": densify_steps,
            "chordal_area_defect_frac": round(chordal_defect_frac, 6),
            "conservation_defect_rel": conservation_defect_rel,
        },
    )

    return HealpixConservativeResult(
        values=out_vals,
        nside_in=n_in,
        nside_out=n_out,
        ordering=ord_norm,
        densify_steps=densify_steps,
        chordal_area_defect_frac=chordal_defect_frac,
        mean_area_defect_frac=mean_defect_frac,
        conservation_defect_rel=conservation_defect_rel,
    )


def extract_healpix_topology_features(
    nside: int,
    ordering: HealpixOrdering = "NESTED",
) -> dict[str, int | float | str]:
    """Extract metric-unit pre-execution topology features for a HEALPix grid.

    Args:
        nside: HEALPix resolution parameter (power of two ``>= 1``).
        ordering: Pixel ordering scheme (``"RING"`` or ``"NESTED"``).

    Returns:
        Dictionary containing ``nside``, ``npix``, ``ordering``,
        ``cell_area_km2``, ``nominal_spacing_km``, and
        ``polar_chordal_defect_frac`` (exact 4-vertex chordal quad area defect
        at the polar cap).
    """
    n = validate_nside(nside)
    ord_norm = normalize_ordering(ordering)
    npix = nside2npix(n)
    area_km2 = cell_area_km2(n)
    spacing_km = math.sqrt(area_km2)

    # Evaluate the 4-vertex chordal area defect directly on polar face 0 corner pixel
    # (ix=n-1, iy=n-1), which touches the North Pole and attains the global maximum defect.
    exact_sr = cell_area_sr(n)
    inv_n = 1.0 / float(n)
    face_p = np.array([[0, 0, 0, 0]], dtype=np.int64)
    xf_p = np.array([[n - 1, n, n, n - 1]], dtype=np.float64) * inv_n
    yf_p = np.array([[n - 1, n - 1, n, n]], dtype=np.float64) * inv_n
    verts = _xyf_frac_to_unit_vec(face_p, xf_p, yf_p)
    center = _xyf_frac_to_unit_vec(
        np.array([0], dtype=np.int64),
        np.array([(n - 0.5) * inv_n], dtype=np.float64),
        np.array([(n - 0.5) * inv_n], dtype=np.float64),
    )
    v1 = verts
    v2 = np.roll(verts, shift=-1, axis=1)
    c = center[:, None, :]
    num = np.sum(c * np.cross(v1, v2), axis=-1)
    den = 1.0 + np.sum(c * v1, axis=-1) + np.sum(c * v2, axis=-1) + np.sum(v1 * v2, axis=-1)
    polar_chordal_sr = float(abs(np.sum(2.0 * np.arctan2(num, den))))
    polar_chordal_defect_frac = abs(polar_chordal_sr - exact_sr) / exact_sr

    return {
        "nside": n,
        "npix": npix,
        "ordering": ord_norm,
        "cell_area_km2": area_km2,
        "nominal_spacing_km": spacing_km,
        "polar_chordal_defect_frac": polar_chordal_defect_frac,
    }
