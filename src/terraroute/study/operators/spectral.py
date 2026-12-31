"""Real spherical harmonic spectral transform and truncation remapping operators.

Provides pure MIT/BSD NumPy/SciPy spherical harmonic analysis, triangular
truncation at degree :math:`T_{\\max}`, synthesis onto target grids, and Gibbs
ringing diagnostics for global Earth-system fields on regular latitude-longitude
and reduced Gaussian grids:

* :func:`evaluate_real_sph_harm` — evaluate real orthonormal spherical harmonic
  basis functions :math:`R_\\ell^m(\\theta, \\phi)` using
  ``scipy.special.sph_harm_y`` (with version-safe fallback for older SciPy).
* :func:`spherical_harmonic_regrid` — forward spectral analysis, triangular
  truncation at ``t_max``, inverse synthesis onto target coordinates, spectral
  energy retention fraction, and Gibbs overshoot/ringing detection.

Invalid truncation orders ``t_max``, unsupported grid types, non-finite inputs,
or shape mismatches fail closed with :class:`SpectralOperatorError`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import special

LOGGER = logging.getLogger(__name__)

SpectralGridType = Literal["regular", "reduced_gaussian"]
VALID_GRID_TYPES: frozenset[str] = frozenset({"regular", "reduced_gaussian"})

_ENERGY_EPS = 1e-30
_GIBBS_REL_THRESHOLD = 0.02


class SpectralOperatorError(ValueError):
    """Raised when spectral transform inputs or truncation parameters are invalid."""


@dataclass(frozen=True)
class SpectralRemapResult:
    """Output and spectral/Gibbs diagnostics for a spherical harmonic remap call.

    Attributes:
        values: Remapped field array (2-D ``(n_dst_lat, n_dst_lon)`` for
            ``grid_type="regular"``, or 1-D ``(n_dst,)`` for
            ``grid_type="reduced_gaussian"``).
        t_max: Triangular spectral truncation degree :math:`T_{\\max}`.
        spectral_energy_retained_frac: Fraction of area-weighted source field
            energy retained at degree :math:`\\ell \\le T_{\\max}` in ``[0, 1]``.
        gibbs_overshoot_abs: Maximum absolute excursion of remapped values
            outside the source field range ``[min(src), max(src)]``.
        gibbs_ringing_detected: ``True`` when ``gibbs_overshoot_abs`` exceeds
            2% of the source field span (indicating Gibbs phenomenon ringing).
    """

    values: np.ndarray
    t_max: int
    spectral_energy_retained_frac: float
    gibbs_overshoot_abs: float
    gibbs_ringing_detected: bool


def _complex_sph_harm(
    degree: int, order: int, colat_rad: np.ndarray, lon_rad: np.ndarray
) -> np.ndarray:
    """Evaluate complex spherical harmonic :math:`Y_\\ell^m(\\theta, \\phi)` version-safely."""
    if hasattr(special, "sph_harm_y"):
        return np.asarray(
            special.sph_harm_y(degree, order, colat_rad, lon_rad), dtype=np.complex128
        )
    return np.asarray(
        special.sph_harm(order, degree, lon_rad, colat_rad),  # type: ignore[attr-defined]
        dtype=np.complex128,
    )


def evaluate_real_sph_harm(
    degree: int,
    order: int,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
) -> np.ndarray:
    """Evaluate the real orthonormal spherical harmonic :math:`R_\\ell^m(\\text{lat}, \\text{lon})`.

    Args:
        degree: Harmonic degree :math:`\\ell \\ge 0`.
        order: Azimuthal order :math:`m \\in [-\\ell, \\ell]`.
        lat_deg: Geographic latitude(s) in degrees in ``[-90, 90]``.
        lon_deg: Geographic longitude(s) in degrees.

    Returns:
        Real ``float64`` array with the broadcasted shape of ``lat_deg`` and ``lon_deg``.

    Raises:
        SpectralOperatorError: If ``degree < 0`` or ``abs(order) > degree``.
    """
    if degree < 0 or abs(order) > degree:
        raise SpectralOperatorError(
            f"Invalid spherical harmonic indices: degree={degree}, order={order}"
        )
    lat_arr = np.asarray(lat_deg, dtype=np.float64)
    lon_arr = np.asarray(lon_deg, dtype=np.float64)
    colat_rad = 0.5 * np.pi - np.radians(lat_arr)
    lon_rad = np.mod(np.radians(lon_arr), 2.0 * np.pi)

    abs_m = abs(order)
    y_lm = _complex_sph_harm(degree, abs_m, colat_rad, lon_rad)
    if order == 0:
        return np.real(y_lm).astype(np.float64)
    phase = -1.0 if (abs_m % 2 == 1) else 1.0
    scale = np.sqrt(2.0) * phase
    if order > 0:
        return (scale * np.real(y_lm)).astype(np.float64)
    return (scale * np.imag(y_lm)).astype(np.float64)


def _legendre_amplitude(degree: int, abs_m: int, colat_rad: np.ndarray) -> np.ndarray:
    """Return real latitudinal factor :math:`c_{\\ell,m}(\\theta)` at :math:`\\phi = 0`."""
    zeros = np.zeros_like(colat_rad)
    y_zero = np.real(_complex_sph_harm(degree, abs_m, colat_rad, zeros))
    if abs_m == 0:
        return y_zero.astype(np.float64)
    phase = -1.0 if (abs_m % 2 == 1) else 1.0
    return (np.sqrt(2.0) * phase * y_zero).astype(np.float64)


def _validate_lat_lon(lats_deg: np.ndarray, lons_deg: np.ndarray, label: str) -> None:
    """Validate 1-D finite geographic coordinate arrays with latitudes in ``[-90, 90]``."""
    if lats_deg.ndim != 1 or lons_deg.ndim != 1:
        raise SpectralOperatorError(f"{label} latitudes and longitudes must be 1-D arrays")
    if lats_deg.size == 0 or lons_deg.size == 0:
        raise SpectralOperatorError(f"{label} coordinate arrays must be non-empty")
    if not (np.all(np.isfinite(lats_deg)) and np.all(np.isfinite(lons_deg))):
        raise SpectralOperatorError(f"{label} coordinates must be finite")
    if np.any((lats_deg < -90.0) | (lats_deg > 90.0)):
        raise SpectralOperatorError(f"{label} latitudes must lie within [-90, 90] degrees")


def _energy_retention_fraction(total_energy: float, retained_energy: float) -> float:
    """Return clipped spectral energy retention fraction in ``[0.0, 1.0]``."""
    if total_energy <= _ENERGY_EPS:
        return 1.0
    return float(np.clip(retained_energy / total_energy, 0.0, 1.0))


def _analyze_and_synthesize_regular(
    values: np.ndarray,
    src_lats_deg: np.ndarray,
    src_lons_deg: np.ndarray,
    dst_lats_deg: np.ndarray,
    dst_lons_deg: np.ndarray,
    t_max: int,
) -> tuple[np.ndarray, float]:
    """Run separable Fourier-Legendre analysis/synthesis on a regular lat-lon grid."""
    n_lat, n_lon = values.shape
    src_colat = 0.5 * np.pi - np.radians(src_lats_deg)
    src_lon_rad = np.mod(np.radians(src_lons_deg), 2.0 * np.pi)
    dst_colat = 0.5 * np.pi - np.radians(dst_lats_deg)
    dst_lon_rad = np.mod(np.radians(dst_lons_deg), 2.0 * np.pi)

    # Positive quadrature weights proportional to cos(lat) * dlat
    cos_lat = np.maximum(np.cos(np.radians(src_lats_deg)), 1e-6)
    if n_lat > 1:
        dlat = np.abs(np.gradient(np.radians(src_lats_deg)))
    else:
        dlat = np.ones(1, dtype=np.float64)
    lat_weights = cos_lat * dlat
    sqrt_w = np.sqrt(lat_weights)

    # Build real Fourier basis on source longitudes: [1, cos(m*phi), sin(m*phi)]
    trig_cols: list[np.ndarray] = [np.ones(n_lon, dtype=np.float64)]
    for m in range(1, t_max + 1):
        trig_cols.append(np.cos(m * src_lon_rad))
        trig_cols.append(np.sin(m * src_lon_rad))
    trig_src = np.column_stack(trig_cols)
    # Solve trig_src @ fourier_modes.T = values.T  -> fourier_modes has shape (n_lat, 2*t_max + 1)
    fourier_modes_t, _, _, _ = np.linalg.lstsq(trig_src, values.T, rcond=None)
    fourier_modes = fourier_modes_t.T

    # Synthesize on both source (for exact energy retention) and destination grids
    src_recon = np.zeros_like(values, dtype=np.float64)
    dst_recon = np.zeros((dst_lats_deg.size, dst_lons_deg.size), dtype=np.float64)

    for m in range(t_max + 1):
        degrees = range(m, t_max + 1)
        leg_src = np.column_stack([_legendre_amplitude(ell, m, src_colat) for ell in degrees])
        leg_dst = np.column_stack([_legendre_amplitude(ell, m, dst_colat) for ell in degrees])
        leg_w = leg_src * sqrt_w[:, None]

        if m == 0:
            coeffs, _, _, _ = np.linalg.lstsq(leg_w, fourier_modes[:, 0] * sqrt_w, rcond=None)
            src_recon += (leg_src @ coeffs)[:, None]
            dst_recon += (leg_dst @ coeffs)[:, None]
        else:
            col_cos = 2 * m - 1
            col_sin = 2 * m
            coeffs_c, _, _, _ = np.linalg.lstsq(
                leg_w, fourier_modes[:, col_cos] * sqrt_w, rcond=None
            )
            coeffs_s, _, _, _ = np.linalg.lstsq(
                leg_w, fourier_modes[:, col_sin] * sqrt_w, rcond=None
            )
            src_recon += np.outer(leg_src @ coeffs_c, np.cos(m * src_lon_rad)) + np.outer(
                leg_src @ coeffs_s, np.sin(m * src_lon_rad)
            )
            dst_recon += np.outer(leg_dst @ coeffs_c, np.cos(m * dst_lon_rad)) + np.outer(
                leg_dst @ coeffs_s, np.sin(m * dst_lon_rad)
            )

    w2d = lat_weights[:, None]
    total_energy = float(np.sum(w2d * values * values))
    retained_energy = float(np.sum(w2d * src_recon * src_recon))
    return dst_recon, _energy_retention_fraction(total_energy, retained_energy)


def _build_real_sph_design(lats_deg: np.ndarray, lons_deg: np.ndarray, t_max: int) -> np.ndarray:
    """Build real orthonormal spherical harmonic design matrix ``(N, (t_max + 1)^2)``."""
    cols: list[np.ndarray] = []
    for ell in range(t_max + 1):
        for m in range(-ell, ell + 1):
            cols.append(evaluate_real_sph_harm(ell, m, lats_deg, lons_deg))
    return np.column_stack(cols)


def _analyze_and_synthesize_reduced_gaussian(
    values: np.ndarray,
    src_lats_deg: np.ndarray,
    src_lons_deg: np.ndarray,
    dst_lats_deg: np.ndarray,
    dst_lons_deg: np.ndarray,
    t_max: int,
) -> tuple[np.ndarray, float]:
    """Run area-weighted spherical harmonic least-squares on a reduced Gaussian layout."""
    # Group points by rounded latitude ring so dense rings do not bias weighting
    ring_keys = np.round(src_lats_deg, decimals=6)
    _, inverse, counts = np.unique(ring_keys, return_inverse=True, return_counts=True)
    cos_lat = np.maximum(np.cos(np.radians(src_lats_deg)), 1e-6)
    weights = cos_lat / counts[inverse].astype(np.float64)
    sqrt_w = np.sqrt(weights)

    design_src = _build_real_sph_design(src_lats_deg, src_lons_deg, t_max)
    coeffs, _, _, _ = np.linalg.lstsq(design_src * sqrt_w[:, None], values * sqrt_w, rcond=None)
    src_recon = design_src @ coeffs

    design_dst = _build_real_sph_design(dst_lats_deg, dst_lons_deg, t_max)
    dst_recon = design_dst @ coeffs

    total_energy = float(np.sum(weights * values * values))
    retained_energy = float(np.sum(weights * src_recon * src_recon))
    return dst_recon, _energy_retention_fraction(total_energy, retained_energy)


def spherical_harmonic_regrid(
    values: np.ndarray,
    src_lats_deg: np.ndarray,
    src_lons_deg: np.ndarray,
    dst_lats_deg: np.ndarray,
    dst_lons_deg: np.ndarray,
    t_max: int,
    *,
    grid_type: SpectralGridType = "regular",
) -> SpectralRemapResult:
    """Remap a global scalar field via real spherical harmonic truncation at ``t_max``.

    Args:
        values: Source scalar field. Must be 2-D ``(n_src_lat, n_src_lon)`` when
            ``grid_type="regular"`` or 1-D ``(n_src,)`` when
            ``grid_type="reduced_gaussian"``. Must contain only finite values.
        src_lats_deg: 1-D source latitudes in degrees in ``[-90, 90]``.
        src_lons_deg: 1-D source longitudes in degrees.
        dst_lats_deg: 1-D destination latitudes in degrees in ``[-90, 90]``.
        dst_lons_deg: 1-D destination longitudes in degrees.
        t_max: Non-negative integer triangular truncation degree :math:`T_{\\max}`.
        grid_type: Source/destination grid layout (``"regular"`` or
            ``"reduced_gaussian"``).

    Returns:
        :class:`SpectralRemapResult` with remapped values, spectral energy
        retention fraction, and Gibbs ringing diagnostics.

    Raises:
        SpectralOperatorError: If ``grid_type`` is unsupported, ``t_max`` is
            negative or exceeds source grid Nyquist resolution, arrays are
            non-finite, latitudes are out of range, or shapes mismatch.
    """
    if grid_type not in VALID_GRID_TYPES:
        raise SpectralOperatorError(
            f"Unsupported grid_type {grid_type!r}; expected one of {sorted(VALID_GRID_TYPES)}"
        )
    if not isinstance(t_max, (int, np.integer)) or isinstance(t_max, bool) or int(t_max) < 0:
        raise SpectralOperatorError(f"t_max must be a non-negative integer, got {t_max!r}")
    t_max_int = int(t_max)

    src_vals = np.asarray(values, dtype=np.float64)
    src_lats = np.asarray(src_lats_deg, dtype=np.float64)
    src_lons = np.asarray(src_lons_deg, dtype=np.float64)
    dst_lats = np.asarray(dst_lats_deg, dtype=np.float64)
    dst_lons = np.asarray(dst_lons_deg, dtype=np.float64)

    _validate_lat_lon(src_lats, src_lons, "source")
    _validate_lat_lon(dst_lats, dst_lons, "destination")
    if not np.all(np.isfinite(src_vals)):
        raise SpectralOperatorError("values must contain only finite entries")

    if grid_type == "regular":
        if src_vals.ndim != 2 or src_vals.shape != (src_lats.size, src_lons.size):
            raise SpectralOperatorError(
                f"For grid_type='regular', values shape {src_vals.shape} must match "
                f"({src_lats.size}, {src_lons.size})"
            )
        if t_max_int >= src_lats.size or (2 * t_max_int + 1) > src_lons.size:
            raise SpectralOperatorError(
                f"t_max={t_max_int} exceeds source regular grid Nyquist capacity "
                f"(n_lat={src_lats.size}, n_lon={src_lons.size})"
            )
        dst_vals, energy_frac = _analyze_and_synthesize_regular(
            src_vals, src_lats, src_lons, dst_lats, dst_lons, t_max_int
        )
    else:
        if src_vals.ndim != 1 or src_vals.size != src_lats.size or src_lats.size != src_lons.size:
            raise SpectralOperatorError(
                "For grid_type='reduced_gaussian', values, src_lats_deg, and src_lons_deg "
                "must be 1-D arrays of equal length"
            )
        if dst_lats.size != dst_lons.size:
            raise SpectralOperatorError(
                "For grid_type='reduced_gaussian', dst_lats_deg and dst_lons_deg "
                "must have equal length"
            )
        n_modes = (t_max_int + 1) ** 2
        if n_modes > src_vals.size:
            raise SpectralOperatorError(
                f"t_max={t_max_int} requires {n_modes} modes, "
                f"exceeding {src_vals.size} source points"
            )
        dst_vals, energy_frac = _analyze_and_synthesize_reduced_gaussian(
            src_vals, src_lats, src_lons, dst_lats, dst_lons, t_max_int
        )

    src_min = float(np.min(src_vals))
    src_max = float(np.max(src_vals))
    src_span = src_max - src_min
    overshoot_high = float(np.max(dst_vals)) - src_max
    overshoot_low = src_min - float(np.min(dst_vals))
    gibbs_overshoot_abs = max(0.0, overshoot_high, overshoot_low)
    gibbs_ringing_detected = bool(
        src_span > 0.0 and gibbs_overshoot_abs > (_GIBBS_REL_THRESHOLD * src_span)
    )

    LOGGER.info(
        "Spherical harmonic spectral remap completed",
        extra={
            "event": "spectral_remap_complete",
            "grid_type": grid_type,
            "t_max": t_max_int,
            "spectral_energy_retained_frac": energy_frac,
            "gibbs_overshoot_abs": gibbs_overshoot_abs,
            "gibbs_ringing_detected": gibbs_ringing_detected,
        },
    )
    return SpectralRemapResult(
        values=dst_vals,
        t_max=t_max_int,
        spectral_energy_retained_frac=energy_frac,
        gibbs_overshoot_abs=gibbs_overshoot_abs,
        gibbs_ringing_detected=gibbs_ringing_detected,
    )
