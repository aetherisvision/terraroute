"""4-D vertical column remapping operators and fail-closed physics guards.

Implements vertical coordinate transformations and column remapping operators
aligned with ``omni-gridder`` (#979 / #1801) physics and fail-closed contracts:

* **Coordinate models** — ``VerticalCoordinateKind`` (pressure in Pa, hybrid
  sigma-pressure, geometric/geopotential height in metres, ICAO flight levels,
  and isentropic potential temperature ``theta`` in Kelvin),
  ``compute_hybrid_pressure_pa`` (``p_k = a_k + b_k * p_s`` or
  ``p_k = a_k * p_0 + b_k * p_s``), ``icao_flight_level_to_pressure_pa``
  (exact 1975 ISA standard atmosphere through 32 km), and strict monotonic
  coordinate validation (``validate_monotonic_coordinate``).
* **Fail-closed closed-hull guard** — ``validate_closed_hull`` refuses any
  target level or target interface outside ``[min(src), max(src)]`` for every
  column by raising ``ClosedHullExtrapolationError``. Zero silent clamping,
  zero surface extrapolation, and zero top-of-atmosphere extrapolation.
* **Five remapping methods** along any specified ``axis`` for 1-D columns or
  N-D grids (e.g. ``(nz, ny, nx)``):
  1. ``linear_log_pressure`` — linear in ``ln(p)`` (standard for atmospheric
     temperature and geopotential height).
  2. ``linear_pressure`` — linear in pressure ``p`` (Pa).
  3. ``linear_height`` — linear in height ``z`` (m) or monotonic coordinate
     such as isentropic ``theta`` (K).
  4. ``nearest_vertical`` — nearest-neighbor lookup within the closed hull.
  5. ``vertical_conservative_fv`` — 1-D finite-volume piecewise-constant
     layer-integral overlap preserving exact column mass integral
     ``int(q dz)`` to ``<= 1e-12`` relative error across non-nested interfaces.
* **Observability** — returns a frozen ``VerticalRemapResult`` dataclass and
  emits structured JSON-compatible log events without raw array payloads or
  secrets.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Physical constants (ICAO Doc 7488 / ISO 2533:1975 Standard Atmosphere)
# ---------------------------------------------------------------------------

ISA_P0_PA: float = 101325.0
"""Sea-level standard atmospheric pressure (Pa)."""

ISA_T0_K: float = 288.15
"""Sea-level standard atmospheric temperature (K)."""

ISA_G0_M_S2: float = 9.80665
"""Standard gravitational acceleration (m s^-2)."""

ISA_R_AIR_J_KG_K: float = 287.05287
"""Specific gas constant for dry air per ICAO Doc 7488 (J kg^-1 K^-1)."""

ISA_TROPOSPHERE_LAPSE_K_PER_M: float = 0.0065
"""ISA troposphere temperature lapse rate from 0 to 11,000 m (K m^-1)."""

ISA_TROPOPAUSE_HEIGHT_M: float = 11000.0
"""ISA tropopause base geopotential height (m)."""

ISA_TROPOPAUSE_TEMP_K: float = ISA_T0_K - ISA_TROPOSPHERE_LAPSE_K_PER_M * ISA_TROPOPAUSE_HEIGHT_M
"""ISA lower-stratosphere isothermal temperature (216.65 K)."""

ISA_STRATOSPHERE_LOWER_TOP_M: float = 20000.0
"""Top of ISA isothermal lower stratosphere (m)."""

ISA_STRATOSPHERE_UPPER_TOP_M: float = 32000.0
"""Top of ISA upper stratosphere validity range for ICAO flight levels (m)."""

ISA_STRATOSPHERE_LAPSE_K_PER_M: float = -0.001
"""ISA stratosphere temperature lapse rate from 20,000 to 32,000 m (K m^-1)."""

FEET_TO_METRES: float = 0.3048
"""Exact international foot-to-metre conversion factor (m ft^-1)."""

_ISA_P_TROPOPAUSE_PA: float = ISA_P0_PA * (
    1.0 - (ISA_TROPOSPHERE_LAPSE_K_PER_M * ISA_TROPOPAUSE_HEIGHT_M) / ISA_T0_K
) ** (ISA_G0_M_S2 / (ISA_R_AIR_J_KG_K * ISA_TROPOSPHERE_LAPSE_K_PER_M))

_ISA_P_20KM_PA: float = _ISA_P_TROPOPAUSE_PA * float(
    np.exp(
        -ISA_G0_M_S2
        * (ISA_STRATOSPHERE_LOWER_TOP_M - ISA_TROPOPAUSE_HEIGHT_M)
        / (ISA_R_AIR_J_KG_K * ISA_TROPOPAUSE_TEMP_K)
    )
)


# ---------------------------------------------------------------------------
# Enums, Exceptions, and Result Dataclass
# ---------------------------------------------------------------------------


class VerticalCoordinateKind(StrEnum):
    """Supported physical vertical coordinate systems."""

    PRESSURE_PA = "pressure_pa"
    HYBRID_SIGMA_PRESSURE = "hybrid_sigma_pressure"
    HEIGHT_M = "height_m"
    ICAO_FLIGHT_LEVEL = "icao_flight_level"
    ISENTROPIC_THETA_K = "isentropic_theta_k"


_PRESSURE_COORDINATE_KINDS: frozenset[VerticalCoordinateKind] = frozenset(
    {
        VerticalCoordinateKind.PRESSURE_PA,
        VerticalCoordinateKind.HYBRID_SIGMA_PRESSURE,
        VerticalCoordinateKind.ICAO_FLIGHT_LEVEL,
    }
)


class VerticalRemapMethod(StrEnum):
    """Supported 4-D vertical column remapping operators."""

    LINEAR_LOG_PRESSURE = "linear_log_pressure"
    LINEAR_PRESSURE = "linear_pressure"
    LINEAR_HEIGHT = "linear_height"
    NEAREST_VERTICAL = "nearest_vertical"
    VERTICAL_CONSERVATIVE_FV = "vertical_conservative_fv"


class VerticalCoordinateError(ValueError):
    """Raised when vertical coordinates violate monotonicity, positivity, or shape invariants."""


class ClosedHullExtrapolationError(VerticalCoordinateError):
    """Raised (fail-closed) when any target level lies outside the source column hull.

    Attributes:
        target_value: Offending target coordinate value.
        src_min: Minimum coordinate of the offending source column.
        src_max: Maximum coordinate of the offending source column.
        direction: Either ``"below_hull"`` (``target < src_min``) or
            ``"above_hull"`` (``target > src_max``).
        column_index: Optional flat column index where the violation occurred.
    """

    def __init__(
        self,
        message: str,
        *,
        target_value: float,
        src_min: float,
        src_max: float,
        direction: str,
        column_index: int | None = None,
    ) -> None:
        super().__init__(message)
        self.target_value = target_value
        self.src_min = src_min
        self.src_max = src_max
        self.direction = direction
        self.column_index = column_index


@dataclass(frozen=True)
class VerticalRemapResult:
    """Output container and physical conservation diagnostics for vertical remapping.

    Attributes:
        values: Remapped array with the same shape as input except along the
            remapped vertical ``axis``.
        method: Vertical remapping operator used.
        coord_kind: Physical vertical coordinate kind recorded for provenance.
        column_mass_defect_rel: Maximum relative column integral defect across
            finite columns for ``VERTICAL_CONSERVATIVE_FV`` (``None`` for
            pointwise operators or when no finite column exists).
        nan_count: Total number of ``NaN`` entries in ``values``.
    """

    values: np.ndarray
    method: VerticalRemapMethod
    coord_kind: VerticalCoordinateKind
    column_mass_defect_rel: float | None
    nan_count: int


# ---------------------------------------------------------------------------
# Coordinate Models and Validation
# ---------------------------------------------------------------------------


def icao_flight_level_to_pressure_pa(fl: float | ArrayLike) -> float | np.ndarray:
    """Convert ICAO flight level(s) to ISA standard-atmosphere pressure in Pascals.

    An ICAO flight level ``FL`` denotes pressure altitude in hundreds of feet
    (e.g. ``FL340`` = 34,000 ft = 10,363.2 m). Supports the 1975 ISA troposphere
    (0–11 km), isothermal lower stratosphere (11–20 km), and positive-lapse
    upper stratosphere (20–32 km).

    Args:
        fl: Scalar flight level or array of flight levels (dimensionless,
            hundreds of feet). Valid range is ``0 <= h <= 32,000 m``
            (approximately ``0 <= fl <= 1049.868``).

    Returns:
        Pressure in Pascals (``float`` for scalar input, ``float64``
        ``np.ndarray`` for array input).

    Raises:
        VerticalCoordinateError: If any flight level is non-finite, negative,
            or exceeds the 32,000 m ISA stratosphere validity ceiling.
    """
    is_scalar = np.ndim(fl) == 0
    fl_arr = np.asarray(fl, dtype=np.float64)
    if fl_arr.size == 0:
        raise VerticalCoordinateError("Flight level input must not be empty.")
    if not np.all(np.isfinite(fl_arr)):
        raise VerticalCoordinateError("Flight level input contains non-finite values.")

    height_m = fl_arr * 100.0 * FEET_TO_METRES
    if np.any(height_m < 0.0) or np.any(height_m > ISA_STRATOSPHERE_UPPER_TOP_M):
        raise VerticalCoordinateError(
            "ICAO flight level height must lie within [0, 32000] m "
            f"(got min={float(np.min(height_m)):.2f} m, max={float(np.max(height_m)):.2f} m)."
        )

    pressure_pa = np.empty_like(height_m, dtype=np.float64)

    # Layer 0: Troposphere [0, 11 km]
    mask_trop = height_m <= ISA_TROPOPAUSE_HEIGHT_M
    if np.any(mask_trop):
        h = height_m[mask_trop]
        exp_trop = ISA_G0_M_S2 / (ISA_R_AIR_J_KG_K * ISA_TROPOSPHERE_LAPSE_K_PER_M)
        pressure_pa[mask_trop] = (
            ISA_P0_PA * (1.0 - (ISA_TROPOSPHERE_LAPSE_K_PER_M * h) / ISA_T0_K) ** exp_trop
        )

    # Layer 1: Isothermal lower stratosphere (11 km, 20 km]
    mask_low_strat = (height_m > ISA_TROPOPAUSE_HEIGHT_M) & (
        height_m <= ISA_STRATOSPHERE_LOWER_TOP_M
    )
    if np.any(mask_low_strat):
        h = height_m[mask_low_strat]
        pressure_pa[mask_low_strat] = _ISA_P_TROPOPAUSE_PA * np.exp(
            -ISA_G0_M_S2
            * (h - ISA_TROPOPAUSE_HEIGHT_M)
            / (ISA_R_AIR_J_KG_K * ISA_TROPOPAUSE_TEMP_K)
        )

    # Layer 2: Upper stratosphere (20 km, 32 km]
    mask_up_strat = height_m > ISA_STRATOSPHERE_LOWER_TOP_M
    if np.any(mask_up_strat):
        h = height_m[mask_up_strat]
        exp_up = ISA_G0_M_S2 / (ISA_R_AIR_J_KG_K * ISA_STRATOSPHERE_LAPSE_K_PER_M)
        pressure_pa[mask_up_strat] = _ISA_P_20KM_PA * (
            1.0
            - (ISA_STRATOSPHERE_LAPSE_K_PER_M * (h - ISA_STRATOSPHERE_LOWER_TOP_M))
            / ISA_TROPOPAUSE_TEMP_K
        ) ** exp_up

    if is_scalar:
        return float(pressure_pa.item())
    return pressure_pa


def compute_hybrid_pressure_pa(
    a_pa: ArrayLike,
    b: ArrayLike,
    surface_pressure_pa: float | ArrayLike,
    *,
    p0_pa: float | None = None,
    axis: int = 0,
) -> np.ndarray:
    """Compute 3-D/N-D pressure levels from hybrid sigma-pressure coefficients.

    Supports both standard NWP hybrid conventions:
    * When ``p0_pa is None`` (ECMWF/IFS/ERA5): ``p_k = a_k + b_k * p_s``, where
      ``a_pa`` is in Pascals and ``b`` is dimensionless.
    * When ``p0_pa is not None`` (CESM/CAM/NCAR): ``p_k = a_k * p_0 + b_k * p_s``,
      where ``a_pa`` is dimensionless and ``p0_pa`` is reference pressure in Pa.

    Args:
        a_pa: 1-D hybrid ``a`` coefficients (Pa if ``p0_pa is None``, else
            dimensionless).
        b: 1-D hybrid ``b`` coefficients (dimensionless), same length as ``a_pa``.
        surface_pressure_pa: Surface pressure ``p_s`` in Pa (scalar or N-D array,
            e.g. ``(ny, nx)``).
        p0_pa: Optional reference pressure ``p_0`` in Pa (> 0).
        axis: Axis index in the returned array where the vertical level dimension
            ``nz = len(a_pa)`` is inserted (default ``0``, yielding ``(nz, ny, nx)``
            for 2-D ``surface_pressure_pa``).

    Returns:
        ``float64`` pressure array in Pa with strictly positive, strictly
        monotonic columns along ``axis``.

    Raises:
        VerticalCoordinateError: If inputs are non-finite, shape-mismatched,
            non-positive, or yield non-monotonic/crossing pressure levels.
    """
    a_arr = np.asarray(a_pa, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    ps_arr = np.asarray(surface_pressure_pa, dtype=np.float64)

    if a_arr.ndim != 1 or b_arr.ndim != 1 or a_arr.size != b_arr.size or a_arr.size < 2:
        raise VerticalCoordinateError(
            "Hybrid coefficients a_pa and b must be 1-D arrays of equal length >= 2."
        )
    if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(b_arr))):
        raise VerticalCoordinateError("Hybrid coefficients a_pa and b must be finite.")
    if ps_arr.size == 0 or not np.all(np.isfinite(ps_arr)) or np.any(ps_arr <= 0.0):
        raise VerticalCoordinateError("surface_pressure_pa must be finite and strictly positive.")

    if p0_pa is not None:
        if not np.isfinite(p0_pa) or p0_pa <= 0.0:
            raise VerticalCoordinateError("p0_pa must be finite and strictly positive.")
        a_term = a_arr * float(p0_pa)
    else:
        a_term = a_arr

    # Broadcast as (nz, *ps_shape) then move vertical axis to requested position.
    expand_shape = (a_term.size,) + (1,) * ps_arr.ndim
    pressures = a_term.reshape(expand_shape) + b_arr.reshape(expand_shape) * ps_arr[np.newaxis, ...]

    out_ndim = pressures.ndim
    norm_axis = axis if axis >= 0 else out_ndim + axis
    if norm_axis < 0 or norm_axis >= out_ndim:
        raise VerticalCoordinateError(
            f"axis {axis} is out of bounds for output with {out_ndim} dimensions."
        )
    if norm_axis != 0:
        pressures = np.moveaxis(pressures, 0, norm_axis)

    validate_monotonic_coordinate(
        pressures,
        axis=norm_axis,
        require_positive=True,
        label="hybrid_pressure_pa",
    )
    return pressures


def _normalize_axis(axis: int, ndim: int) -> int:
    """Normalize a possibly negative axis index and validate bounds."""
    if ndim < 1:
        raise VerticalCoordinateError("Array must have at least 1 dimension.")
    norm = axis if axis >= 0 else ndim + axis
    if norm < 0 or norm >= ndim:
        raise VerticalCoordinateError(f"axis {axis} is out of bounds for {ndim}-D array.")
    return norm


def validate_monotonic_coordinate(
    coords: ArrayLike,
    *,
    axis: int = 0,
    require_positive: bool = False,
    label: str = "source",
) -> int:
    """Validate that a vertical coordinate array is finite and strictly monotonic.

    Args:
        coords: 1-D or N-D vertical coordinate array.
        axis: Vertical axis along which monotonicity is checked.
        require_positive: When ``True``, all coordinate values must be strictly ``> 0``.
        label: Human-readable coordinate label for error messages.

    Returns:
        ``+1`` if strictly increasing along ``axis`` in every column, or ``-1``
        if strictly decreasing along ``axis`` in every column.

    Raises:
        VerticalCoordinateError: If the array has fewer than 2 levels along
            ``axis``, contains non-finite values, violates ``require_positive``,
            or is non-monotonic / has duplicate levels / mixed column directions.
    """
    arr = np.asarray(coords, dtype=np.float64)
    norm_axis = _normalize_axis(axis, arr.ndim)
    if arr.shape[norm_axis] < 2:
        raise VerticalCoordinateError(
            f"{label} coordinate must have at least 2 levels along axis {axis}."
        )
    if not np.all(np.isfinite(arr)):
        raise VerticalCoordinateError(f"{label} coordinate contains non-finite values.")
    if require_positive and np.any(arr <= 0.0):
        raise VerticalCoordinateError(
            f"{label} coordinate must be strictly positive (got min={float(np.min(arr)):.6g})."
        )

    diffs = np.diff(arr, axis=norm_axis)
    if np.all(diffs > 0.0):
        return 1
    if np.all(diffs < 0.0):
        return -1

    raise VerticalCoordinateError(
        f"{label} coordinate must be strictly monotonic along axis {axis} "
        "without duplicates, inversions, or mixed column orientations."
    )


def _to_column_matrix(
    arr: np.ndarray,
    *,
    axis: int,
    n_cols: int,
    label: str,
) -> np.ndarray:
    """Reshape a 1-D or N-D vertical coordinate array into ``(nz, n_cols)``."""
    if arr.ndim == 1:
        return np.broadcast_to(arr[:, np.newaxis], (arr.size, n_cols))
    moved = np.moveaxis(arr, axis, 0)
    nz = moved.shape[0]
    cols = moved.reshape(nz, -1)
    if cols.shape[1] != n_cols:
        raise VerticalCoordinateError(
            f"{label} horizontal column count ({cols.shape[1]}) does not match "
            f"data column count ({n_cols})."
        )
    return cols


def validate_closed_hull(
    src_coords: ArrayLike,
    dst_coords: ArrayLike,
    *,
    axis: int = 0,
    atol: float = 0.0,
) -> None:
    """Enforce the strict closed-hull physics guard (zero silent extrapolation).

    Every target coordinate in every column must satisfy
    ``min(src_col) - atol <= dst <= max(src_col) + atol``. Violations emit a
    structured warning log and raise ``ClosedHullExtrapolationError``.

    Args:
        src_coords: Source vertical coordinates (1-D or N-D).
        dst_coords: Target vertical coordinates (1-D or N-D matching source
            horizontal shape).
        axis: Vertical axis index for N-D arrays.
        atol: Non-negative tolerance (default ``0.0`` for strict closed hull).

    Raises:
        VerticalCoordinateError: If shapes are incompatible or ``dst_coords``
            is empty or non-finite.
        ClosedHullExtrapolationError: If any target coordinate falls strictly
            outside its source column's closed hull ``[min(src), max(src)]``.
    """
    src = np.asarray(src_coords, dtype=np.float64)
    dst = np.asarray(dst_coords, dtype=np.float64)

    if dst.size == 0:
        raise VerticalCoordinateError("Target vertical coordinates must not be empty.")
    if not np.all(np.isfinite(dst)):
        raise VerticalCoordinateError("Target vertical coordinates contain non-finite values.")
    if atol < 0.0 or not np.isfinite(atol):
        raise VerticalCoordinateError("atol must be finite and non-negative.")

    src_axis = 0 if src.ndim == 1 else _normalize_axis(axis, src.ndim)
    dst_axis = 0 if dst.ndim == 1 else _normalize_axis(axis, dst.ndim)

    src_moved = np.moveaxis(src, src_axis, 0)
    dst_moved = np.moveaxis(dst, dst_axis, 0)

    n_src_cols = 1 if src.ndim == 1 else int(np.prod(src_moved.shape[1:]))
    n_dst_cols = 1 if dst.ndim == 1 else int(np.prod(dst_moved.shape[1:]))
    if n_src_cols != 1 and n_dst_cols != 1 and n_src_cols != n_dst_cols:
        raise VerticalCoordinateError(
            f"Incompatible horizontal shapes between source ({src.shape}) and target ({dst.shape})."
        )
    n_cols = max(n_src_cols, n_dst_cols)

    src_cols = _to_column_matrix(src, axis=src_axis, n_cols=n_cols, label="source")
    dst_cols = _to_column_matrix(dst, axis=dst_axis, n_cols=n_cols, label="target")

    src_min = np.min(src_cols, axis=0)
    src_max = np.max(src_cols, axis=0)
    dst_min = np.min(dst_cols, axis=0)
    dst_max = np.max(dst_cols, axis=0)

    below_mask = dst_min < (src_min - atol)
    if np.any(below_mask):
        col_idx = int(np.flatnonzero(below_mask)[0])
        target_val = float(dst_min[col_idx])
        c_min = float(src_min[col_idx])
        c_max = float(src_max[col_idx])
        logger.warning(
            "Closed-hull physics guard refused vertical extrapolation below source minimum.",
            extra={
                "event": "vertical_closed_hull_refused",
                "direction": "below_hull",
                "column_index": col_idx,
                "target_value": target_val,
                "src_min": c_min,
                "src_max": c_max,
            },
        )
        raise ClosedHullExtrapolationError(
            f"Target level {target_val:.6g} lies below source column {col_idx} "
            f"closed hull [{c_min:.6g}, {c_max:.6g}]. Extrapolation is refused.",
            target_value=target_val,
            src_min=c_min,
            src_max=c_max,
            direction="below_hull",
            column_index=col_idx,
        )

    above_mask = dst_max > (src_max + atol)
    if np.any(above_mask):
        col_idx = int(np.flatnonzero(above_mask)[0])
        target_val = float(dst_max[col_idx])
        c_min = float(src_min[col_idx])
        c_max = float(src_max[col_idx])
        logger.warning(
            "Closed-hull physics guard refused vertical extrapolation above source maximum.",
            extra={
                "event": "vertical_closed_hull_refused",
                "direction": "above_hull",
                "column_index": col_idx,
                "target_value": target_val,
                "src_min": c_min,
                "src_max": c_max,
            },
        )
        raise ClosedHullExtrapolationError(
            f"Target level {target_val:.6g} lies above source column {col_idx} "
            f"closed hull [{c_min:.6g}, {c_max:.6g}]. Extrapolation is refused.",
            target_value=target_val,
            src_min=c_min,
            src_max=c_max,
            direction="above_hull",
            column_index=col_idx,
        )


# ---------------------------------------------------------------------------
# Internal Column Preparation & Core Kernels (DRY / SRP)
# ---------------------------------------------------------------------------


def _prepare_pointwise_columns(
    values: ArrayLike,
    src_coords: ArrayLike,
    dst_coords: ArrayLike,
    *,
    axis: int,
    require_positive: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, tuple[int, ...], int]:
    """Validate and reshape pointwise vertical inputs into ``(nz, n_cols)`` matrices."""
    val_arr = np.asarray(values, dtype=np.float64)
    src_arr = np.asarray(src_coords, dtype=np.float64)
    dst_arr = np.asarray(dst_coords, dtype=np.float64)

    norm_axis = _normalize_axis(axis, val_arr.ndim)
    val_moved = np.moveaxis(val_arr, norm_axis, 0)
    n_src = val_moved.shape[0]
    horiz_shape = val_moved.shape[1:]
    n_cols = int(np.prod(horiz_shape)) if horiz_shape else 1

    src_axis = 0 if src_arr.ndim == 1 else _normalize_axis(axis, src_arr.ndim)
    src_sign = validate_monotonic_coordinate(
        src_arr,
        axis=src_axis,
        require_positive=require_positive,
        label="source",
    )

    if src_arr.ndim == 1:
        if src_arr.size != n_src:
            raise VerticalCoordinateError(
                f"1-D source coordinate length ({src_arr.size}) does not match "
                f"values length along axis {axis} ({n_src})."
            )
    elif src_arr.shape != val_arr.shape:
        raise VerticalCoordinateError(
            f"N-D source coordinate shape {src_arr.shape} must match values shape {val_arr.shape}."
        )

    if dst_arr.ndim > 1:
        dst_axis = _normalize_axis(axis, dst_arr.ndim)
        dst_moved = np.moveaxis(dst_arr, dst_axis, 0)
        if dst_moved.shape[1:] != horiz_shape:
            raise VerticalCoordinateError(
                f"N-D target coordinate horizontal shape {dst_moved.shape[1:]} "
                f"must match values horizontal shape {horiz_shape}."
            )
    elif dst_arr.ndim != 1:
        raise VerticalCoordinateError("Target coordinates must be at least 1-D.")

    if require_positive and np.any(dst_arr <= 0.0):
        raise VerticalCoordinateError("Target pressure coordinates must be strictly positive.")

    validate_closed_hull(src_arr, dst_arr, axis=norm_axis)

    val_cols = val_moved.reshape(n_src, n_cols)
    src_cols = _to_column_matrix(src_arr, axis=src_axis, n_cols=n_cols, label="source")
    dst_axis_eff = 0 if dst_arr.ndim == 1 else _normalize_axis(axis, dst_arr.ndim)
    dst_cols = _to_column_matrix(dst_arr, axis=dst_axis_eff, n_cols=n_cols, label="target")

    return val_cols, src_cols, dst_cols, src_sign, horiz_shape, norm_axis


def _finalize_result(
    out_cols: np.ndarray,
    *,
    horiz_shape: tuple[int, ...],
    norm_axis: int,
    method: VerticalRemapMethod,
    coord_kind: VerticalCoordinateKind,
    n_src: int,
    column_mass_defect_rel: float | None = None,
) -> VerticalRemapResult:
    """Restore N-D output shape, count NaNs, emit structured log, and package result."""
    n_dst = out_cols.shape[0]
    n_cols = out_cols.shape[1]
    reshaped = out_cols.reshape((n_dst,) + horiz_shape)
    values_out = np.moveaxis(reshaped, 0, norm_axis)
    nan_count = int(np.count_nonzero(np.isnan(values_out)))

    logger.info(
        "Completed vertical column remapping.",
        extra={
            "event": "vertical_remap_completed",
            "method": method.value,
            "coord_kind": coord_kind.value,
            "axis": norm_axis,
            "src_levels": n_src,
            "dst_levels": n_dst,
            "n_columns": n_cols,
            "nan_count": nan_count,
            "column_mass_defect_rel": column_mass_defect_rel,
        },
    )
    return VerticalRemapResult(
        values=values_out,
        method=method,
        coord_kind=coord_kind,
        column_mass_defect_rel=column_mass_defect_rel,
        nan_count=nan_count,
    )


def _interpolate_linear_columns(
    val_cols: np.ndarray,
    src_cols: np.ndarray,
    dst_cols: np.ndarray,
    *,
    src_sign: int,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Perform exact 1-D linear interpolation per column with strict NaN propagation."""
    n_src, n_cols = val_cols.shape
    n_dst = dst_cols.shape[0]
    out_cols = np.empty((n_dst, n_cols), dtype=np.float64)

    for col in range(n_cols):
        sx = src_cols[:, col]
        sv = val_cols[:, col]
        dx_t = dst_cols[:, col]

        if src_sign < 0:
            sx = sx[::-1]
            sv = sv[::-1]

        if transform is not None:
            sx_t = transform(sx)
            dx_eval = transform(dx_t)
        else:
            sx_t = sx
            dx_eval = dx_t

        hi = np.searchsorted(sx_t, dx_eval, side="right")
        hi = np.clip(hi, 1, n_src - 1)
        lo = hi - 1

        span = sx_t[hi] - sx_t[lo]
        w1 = (dx_eval - sx_t[lo]) / span
        w0 = 1.0 - w1

        v_lo = sv[lo]
        v_hi = sv[hi]

        # Exact node hits preserve finite values even when the adjacent node is NaN.
        interp = w0 * v_lo + w1 * v_hi
        exact_lo = w1 == 0.0
        exact_hi = w0 == 0.0
        if np.any(exact_lo):
            interp = np.where(exact_lo, v_lo, interp)
        if np.any(exact_hi):
            interp = np.where(exact_hi, v_hi, interp)

        out_cols[:, col] = interp

    return out_cols


# ---------------------------------------------------------------------------
# Public Vertical Remapping Operators
# ---------------------------------------------------------------------------


def linear_log_pressure(
    values: ArrayLike,
    src_pressure_pa: ArrayLike,
    dst_pressure_pa: ArrayLike,
    *,
    axis: int = 0,
    coord_kind: VerticalCoordinateKind = VerticalCoordinateKind.PRESSURE_PA,
) -> VerticalRemapResult:
    """Remap atmospheric columns linearly in natural log-pressure ``ln(p)``.

    Standard vertical interpolation for temperature and geopotential height
    (exact for an isothermal hydrostatic atmosphere). Enforces strict
    monotonicity and closed-hull containment without extrapolation.

    Args:
        values: 1-D or N-D field array along ``axis``.
        src_pressure_pa: Strictly positive monotonic source pressure levels (Pa),
            either 1-D or matching ``values.shape``.
        dst_pressure_pa: Strictly positive target pressure levels (Pa), either 1-D
            or matching ``values`` horizontal shape.
        axis: Vertical axis index (default ``0``).
        coord_kind: Physical coordinate metadata (default ``PRESSURE_PA``).

    Returns:
        ``VerticalRemapResult`` with interpolated values and NaN count.

    Raises:
        VerticalCoordinateError: If pressure coordinates are non-positive,
            non-monotonic, or shape-mismatched.
        ClosedHullExtrapolationError: If any target pressure lies outside
            ``[min(src_pressure_pa), max(src_pressure_pa)]`` in any column.
    """
    val_cols, src_cols, dst_cols, src_sign, horiz_shape, norm_axis = _prepare_pointwise_columns(
        values,
        src_pressure_pa,
        dst_pressure_pa,
        axis=axis,
        require_positive=True,
    )
    out_cols = _interpolate_linear_columns(
        val_cols,
        src_cols,
        dst_cols,
        src_sign=src_sign,
        transform=np.log,
    )
    return _finalize_result(
        out_cols,
        horiz_shape=horiz_shape,
        norm_axis=norm_axis,
        method=VerticalRemapMethod.LINEAR_LOG_PRESSURE,
        coord_kind=coord_kind,
        n_src=val_cols.shape[0],
    )


def linear_pressure(
    values: ArrayLike,
    src_pressure_pa: ArrayLike,
    dst_pressure_pa: ArrayLike,
    *,
    axis: int = 0,
    coord_kind: VerticalCoordinateKind = VerticalCoordinateKind.PRESSURE_PA,
) -> VerticalRemapResult:
    """Remap atmospheric columns linearly in pressure ``p`` (Pa).

    Args:
        values: 1-D or N-D field array along ``axis``.
        src_pressure_pa: Strictly positive monotonic source pressure levels (Pa).
        dst_pressure_pa: Strictly positive target pressure levels (Pa).
        axis: Vertical axis index (default ``0``).
        coord_kind: Physical coordinate metadata (default ``PRESSURE_PA``).

    Returns:
        ``VerticalRemapResult`` with interpolated values and NaN count.

    Raises:
        VerticalCoordinateError: If pressure coordinates are invalid.
        ClosedHullExtrapolationError: If any target lies outside the source hull.
    """
    val_cols, src_cols, dst_cols, src_sign, horiz_shape, norm_axis = _prepare_pointwise_columns(
        values,
        src_pressure_pa,
        dst_pressure_pa,
        axis=axis,
        require_positive=True,
    )
    out_cols = _interpolate_linear_columns(
        val_cols,
        src_cols,
        dst_cols,
        src_sign=src_sign,
        transform=None,
    )
    return _finalize_result(
        out_cols,
        horiz_shape=horiz_shape,
        norm_axis=norm_axis,
        method=VerticalRemapMethod.LINEAR_PRESSURE,
        coord_kind=coord_kind,
        n_src=val_cols.shape[0],
    )


def linear_height(
    values: ArrayLike,
    src_height_m: ArrayLike,
    dst_height_m: ArrayLike,
    *,
    axis: int = 0,
    coord_kind: VerticalCoordinateKind = VerticalCoordinateKind.HEIGHT_M,
) -> VerticalRemapResult:
    """Remap columns linearly in height ``z`` (m) or other monotonic coordinate.

    Exact for constant-lapse-rate profiles ``T(z) = T_0 - L z`` and also
    supports monotonic isentropic potential temperature ``theta`` (K) when
    ``coord_kind=VerticalCoordinateKind.ISENTROPIC_THETA_K``.

    Args:
        values: 1-D or N-D field array along ``axis``.
        src_height_m: Monotonic source vertical levels (m, or K for isentropic).
        dst_height_m: Target vertical levels in the same units as source.
        axis: Vertical axis index (default ``0``).
        coord_kind: Physical coordinate metadata (default ``HEIGHT_M``).

    Returns:
        ``VerticalRemapResult`` with interpolated values and NaN count.

    Raises:
        VerticalCoordinateError: If coordinates are non-monotonic or invalid.
        ClosedHullExtrapolationError: If any target lies outside the source hull.
    """
    require_pos = coord_kind in _PRESSURE_COORDINATE_KINDS
    val_cols, src_cols, dst_cols, src_sign, horiz_shape, norm_axis = _prepare_pointwise_columns(
        values,
        src_height_m,
        dst_height_m,
        axis=axis,
        require_positive=require_pos,
    )
    out_cols = _interpolate_linear_columns(
        val_cols,
        src_cols,
        dst_cols,
        src_sign=src_sign,
        transform=None,
    )
    return _finalize_result(
        out_cols,
        horiz_shape=horiz_shape,
        norm_axis=norm_axis,
        method=VerticalRemapMethod.LINEAR_HEIGHT,
        coord_kind=coord_kind,
        n_src=val_cols.shape[0],
    )


def nearest_vertical(
    values: ArrayLike,
    src_coords: ArrayLike,
    dst_coords: ArrayLike,
    *,
    axis: int = 0,
    coord_kind: VerticalCoordinateKind = VerticalCoordinateKind.PRESSURE_PA,
) -> VerticalRemapResult:
    """Remap columns by nearest vertical coordinate within the closed hull.

    Args:
        values: 1-D or N-D field array along ``axis``.
        src_coords: Monotonic source vertical coordinates.
        dst_coords: Target vertical coordinates inside ``[min(src), max(src)]``.
        axis: Vertical axis index (default ``0``).
        coord_kind: Physical coordinate metadata (default ``PRESSURE_PA``).

    Returns:
        ``VerticalRemapResult`` with nearest-level values and NaN count.

    Raises:
        VerticalCoordinateError: If coordinates are invalid or non-monotonic.
        ClosedHullExtrapolationError: If any target lies outside the source hull.
    """
    require_pos = coord_kind in _PRESSURE_COORDINATE_KINDS
    val_cols, src_cols, dst_cols, src_sign, horiz_shape, norm_axis = _prepare_pointwise_columns(
        values,
        src_coords,
        dst_coords,
        axis=axis,
        require_positive=require_pos,
    )
    n_src, n_cols = val_cols.shape
    n_dst = dst_cols.shape[0]
    out_cols = np.empty((n_dst, n_cols), dtype=np.float64)

    for col in range(n_cols):
        sx = src_cols[:, col]
        sv = val_cols[:, col]
        dx_eval = dst_cols[:, col]

        if src_sign < 0:
            sx = sx[::-1]
            sv = sv[::-1]

        hi = np.searchsorted(sx, dx_eval, side="right")
        hi = np.clip(hi, 1, n_src - 1)
        lo = hi - 1

        dist_lo = np.abs(dx_eval - sx[lo])
        dist_hi = np.abs(sx[hi] - dx_eval)
        choose_hi = dist_hi < dist_lo
        nearest_idx = np.where(choose_hi, hi, lo)
        out_cols[:, col] = sv[nearest_idx]

    return _finalize_result(
        out_cols,
        horiz_shape=horiz_shape,
        norm_axis=norm_axis,
        method=VerticalRemapMethod.NEAREST_VERTICAL,
        coord_kind=coord_kind,
        n_src=n_src,
    )


def vertical_conservative_fv(
    values: ArrayLike,
    src_interfaces: ArrayLike,
    dst_interfaces: ArrayLike,
    *,
    axis: int = 0,
    coord_kind: VerticalCoordinateKind = VerticalCoordinateKind.PRESSURE_PA,
) -> VerticalRemapResult:
    """Remap layer-mean column quantities conservatively via 1-D finite-volume overlap.

    Computes the exact piecewise-constant layer-integral overlap across
    arbitrary (including non-nested) pressure or height interfaces:

    .. math::

        q^{\\text{dst}}_j = \\frac{1}{\\Delta \\zeta^{\\text{dst}}_j}
        \\sum_i q^{\\text{src}}_i \\max\\!\\left(0,\\;
        \\min(\\zeta^{\\text{src,hi}}_i, \\zeta^{\\text{dst,hi}}_j) -
        \\max(\\zeta^{\\text{src,lo}}_i, \\zeta^{\\text{dst,lo}}_j)\\right)

    Preserves the exact column mass integral ``int(q d_zeta)`` over the target
    domain to ``<= 1e-12`` relative error. Fails closed whenever any target
    interface falls outside ``[min(src_interfaces), max(src_interfaces)]``.

    Args:
        values: 1-D or N-D array of source layer-mean values with length
            ``n_src`` along ``axis``.
        src_interfaces: Strictly monotonic source layer interface coordinates
            with length ``n_src + 1`` along ``axis`` (1-D or matching
            horizontal shape of ``values``).
        dst_interfaces: Strictly monotonic target layer interface coordinates
            with length ``n_dst + 1`` along ``axis`` (1-D or matching
            horizontal shape of ``values``).
        axis: Vertical axis index (default ``0``).
        coord_kind: Physical coordinate metadata (default ``PRESSURE_PA``).

    Returns:
        ``VerticalRemapResult`` with layer-mean values of length ``n_dst`` along
        ``axis``, ``column_mass_defect_rel``, and ``nan_count``.

    Raises:
        VerticalCoordinateError: If interface counts, shapes, positivity, or
            monotonicity invariants are violated.
        ClosedHullExtrapolationError: If any target interface lies outside the
            source interface hull in any column.
    """
    val_arr = np.asarray(values, dtype=np.float64)
    src_if = np.asarray(src_interfaces, dtype=np.float64)
    dst_if = np.asarray(dst_interfaces, dtype=np.float64)

    norm_axis = _normalize_axis(axis, val_arr.ndim)
    val_moved = np.moveaxis(val_arr, norm_axis, 0)
    n_src = val_moved.shape[0]
    horiz_shape = val_moved.shape[1:]
    n_cols = int(np.prod(horiz_shape)) if horiz_shape else 1

    require_pos = coord_kind in _PRESSURE_COORDINATE_KINDS
    src_axis = 0 if src_if.ndim == 1 else _normalize_axis(axis, src_if.ndim)
    dst_axis = 0 if dst_if.ndim == 1 else _normalize_axis(axis, dst_if.ndim)

    src_sign = validate_monotonic_coordinate(
        src_if,
        axis=src_axis,
        require_positive=require_pos,
        label="src_interfaces",
    )
    dst_sign = validate_monotonic_coordinate(
        dst_if,
        axis=dst_axis,
        require_positive=require_pos,
        label="dst_interfaces",
    )

    src_if_cols = _to_column_matrix(src_if, axis=src_axis, n_cols=n_cols, label="src_interfaces")
    dst_if_cols = _to_column_matrix(dst_if, axis=dst_axis, n_cols=n_cols, label="dst_interfaces")

    if src_if_cols.shape[0] != n_src + 1:
        raise VerticalCoordinateError(
            f"src_interfaces length ({src_if_cols.shape[0]}) must equal "
            f"values layer count + 1 ({n_src + 1})."
        )
    if dst_if_cols.shape[0] < 2:
        raise VerticalCoordinateError("dst_interfaces must define at least 1 target layer.")

    validate_closed_hull(src_if, dst_if, axis=norm_axis)

    val_cols = val_moved.reshape(n_src, n_cols)
    n_dst = dst_if_cols.shape[0] - 1
    out_cols = np.empty((n_dst, n_cols), dtype=np.float64)
    max_rel_defect: float | None = None

    for col in range(n_cols):
        s_if = src_if_cols[:, col]
        s_val = val_cols[:, col]
        d_if = dst_if_cols[:, col]

        if src_sign < 0:
            s_if = s_if[::-1]
            s_val = s_val[::-1]
        if dst_sign < 0:
            d_if = d_if[::-1]

        s_lo = s_if[:-1]
        s_hi = s_if[1:]
        d_lo = d_if[:-1]
        d_hi = d_if[1:]
        d_dz = d_hi - d_lo

        # Overlap matrix (n_dst, n_src): exact intersection width of each layer pair.
        ov = np.maximum(
            0.0,
            np.minimum(s_hi[np.newaxis, :], d_hi[:, np.newaxis])
            - np.maximum(s_lo[np.newaxis, :], d_lo[:, np.newaxis]),
        )

        col_out = np.empty(n_dst, dtype=np.float64)
        nan_src = np.isnan(s_val)
        for j in range(n_dst):
            active = ov[j] > 0.0
            if np.any(nan_src & active):
                col_out[j] = np.nan
            else:
                col_out[j] = float(np.dot(ov[j, active], s_val[active])) / float(d_dz[j])

        # Exact column mass defect over the target span [d_if[0], d_if[-1]].
        if not np.any(np.isnan(col_out)):
            dst_integral = float(np.dot(col_out, d_dz))
            span_ov = np.maximum(
                0.0,
                np.minimum(s_hi, d_if[-1]) - np.maximum(s_lo, d_if[0]),
            )
            span_active = span_ov > 0.0
            src_span_integral = float(np.dot(span_ov[span_active], s_val[span_active]))
            denom = max(abs(src_span_integral), 1e-30)
            rel_defect = abs(dst_integral - src_span_integral) / denom
            if max_rel_defect is None or rel_defect > max_rel_defect:
                max_rel_defect = rel_defect

        out_cols[:, col] = col_out[::-1] if dst_sign < 0 else col_out

    return _finalize_result(
        out_cols,
        horiz_shape=horiz_shape,
        norm_axis=norm_axis,
        method=VerticalRemapMethod.VERTICAL_CONSERVATIVE_FV,
        coord_kind=coord_kind,
        n_src=n_src,
        column_mass_defect_rel=max_rel_defect,
    )


def remap_vertical(
    values: ArrayLike,
    src_coords: ArrayLike,
    dst_coords: ArrayLike,
    *,
    method: VerticalRemapMethod | str,
    coord_kind: VerticalCoordinateKind = VerticalCoordinateKind.PRESSURE_PA,
    axis: int = 0,
) -> VerticalRemapResult:
    """Unified dispatcher for all five 4-D vertical column remapping operators.

    Args:
        values: 1-D or N-D field array along ``axis``.
        src_coords: Source vertical levels (or interfaces for
            ``VERTICAL_CONSERVATIVE_FV``).
        dst_coords: Target vertical levels (or interfaces for
            ``VERTICAL_CONSERVATIVE_FV``).
        method: One of ``VerticalRemapMethod`` or its string value.
        coord_kind: Physical vertical coordinate kind for provenance and
            positivity validation.
        axis: Vertical axis index (default ``0``).

    Returns:
        ``VerticalRemapResult`` produced by the dispatched operator.

    Raises:
        VerticalCoordinateError: If ``method`` is unknown or coordinates fail
            validation.
        ClosedHullExtrapolationError: If any target coordinate falls outside
            the source column hull.
    """
    try:
        resolved = (
            method if isinstance(method, VerticalRemapMethod) else VerticalRemapMethod(method)
        )
    except ValueError as exc:
        raise VerticalCoordinateError(f"Unsupported vertical remap method: {method!r}") from exc

    if resolved is VerticalRemapMethod.LINEAR_LOG_PRESSURE:
        return linear_log_pressure(
            values, src_coords, dst_coords, axis=axis, coord_kind=coord_kind
        )
    if resolved is VerticalRemapMethod.LINEAR_PRESSURE:
        return linear_pressure(values, src_coords, dst_coords, axis=axis, coord_kind=coord_kind)
    if resolved is VerticalRemapMethod.LINEAR_HEIGHT:
        return linear_height(values, src_coords, dst_coords, axis=axis, coord_kind=coord_kind)
    if resolved is VerticalRemapMethod.NEAREST_VERTICAL:
        return nearest_vertical(values, src_coords, dst_coords, axis=axis, coord_kind=coord_kind)
    return vertical_conservative_fv(
        values, src_coords, dst_coords, axis=axis, coord_kind=coord_kind
    )
