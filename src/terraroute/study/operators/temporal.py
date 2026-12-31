"""4D temporal axis resampling operators with fail-closed gap and hull guards.

Implements temporal axis resampling matching ``omni-gridder`` #980 contracts over
both 1-D shared timestamps (float seconds / epoch) and per-pixel satellite
scan-time arrays (e.g., GOES ABI staggered scanlines or LEO swath pixel clocks):

* ``nearest_time`` — nearest source timestamp selection.
* ``linear_time`` — piecewise-linear temporal interpolation.
* ``cubic_hermite`` — monotone piecewise cubic Hermite (PCHIP) interpolation
  preventing Gibbs/Runge overshoot across sharp fronts or cloud edges.
* ``akima`` — local Akima cubic interpolation robust to isolated outliers.
* ``window_mean`` — intensive temporal window averaging.
* ``window_sum`` — extensive temporal window summation with exact discrete
  partition conservation across contiguous windows.

Fail-closed invariants:
* Source timestamps must be finite and strictly increasing along axis 0.
* Target timestamps outside the source time hull ``[t_min, t_max]`` raise
  :class:`TemporalGapExceededError` (no silent extrapolation).
* Any bracketing source interval exceeding ``max_gap_secs`` raises
  :class:`TemporalGapExceededError`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator

logger = logging.getLogger(__name__)

TemporalMethod = Literal[
    "nearest_time",
    "linear_time",
    "cubic_hermite",
    "akima",
    "window_mean",
    "window_sum",
]

TEMPORAL_METHODS: tuple[TemporalMethod, ...] = (
    "nearest_time",
    "linear_time",
    "cubic_hermite",
    "akima",
    "window_mean",
    "window_sum",
)

_INTERP_METHODS = frozenset({"nearest_time", "linear_time", "cubic_hermite", "akima"})
_WINDOW_METHODS = frozenset({"window_mean", "window_sum"})


class TemporalGapExceededError(ValueError):
    """Raised when a temporal target violates the source time hull or ``max_gap_secs``."""


@dataclass(frozen=True)
class TemporalRemapResult:
    """Result of a 4D temporal resampling operation.

    Attributes:
        values: Resampled array of shape ``(T_out, *spatial_shape)`` (float64).
        method: Temporal resampling method applied.
        max_bracket_gap_secs: Maximum bracketing source interval (seconds) across
            all evaluated target times and spatial pixels.
        nan_count: Total number of ``NaN`` entries in ``values``.
    """

    values: np.ndarray
    method: TemporalMethod
    max_bracket_gap_secs: float
    nan_count: int


def _validate_time_axis(times: np.ndarray, *, label: str) -> None:
    """Validate that ``times`` contains finite, strictly increasing values along axis 0."""
    if times.shape[0] < 1:
        raise ValueError(f"{label} must have at least 1 timestamp along axis 0")
    if not np.all(np.isfinite(times)):
        raise ValueError(f"{label} must contain only finite timestamps (seconds)")
    if times.shape[0] >= 2:
        diffs = np.diff(times, axis=0)
        if not np.all(diffs > 0.0):
            raise ValueError(f"{label} must be strictly increasing along axis 0")


def _validate_max_gap(max_gap_secs: float | None) -> float | None:
    """Validate optional ``max_gap_secs`` threshold."""
    if max_gap_secs is None:
        return None
    gap = float(max_gap_secs)
    if not np.isfinite(gap) or gap <= 0.0:
        raise ValueError(f"max_gap_secs must be a positive finite float, got {max_gap_secs!r}")
    return gap


def _resolve_window_bounds(
    target_times: np.ndarray,
    *,
    window_secs: float | None,
    window_bounds_secs: np.ndarray | None,
) -> np.ndarray:
    """Resolve ``(T_out, 2)`` window bounds from ``window_secs`` or ``window_bounds_secs``."""
    if window_bounds_secs is not None:
        bounds = np.asarray(window_bounds_secs, dtype=np.float64)
        if bounds.ndim != 2 or bounds.shape != (target_times.shape[0], 2):
            raise ValueError(
                "window_bounds_secs must have shape (len(target_times_secs), 2), "
                f"got {bounds.shape}"
            )
        if not np.all(np.isfinite(bounds)):
            raise ValueError("window_bounds_secs must contain only finite timestamps")
        if not np.all(bounds[:, 1] > bounds[:, 0]):
            raise ValueError("Each window bound must satisfy end_secs > start_secs")
        return bounds

    if window_secs is None:
        raise ValueError(
            "window_mean and window_sum require either window_secs or window_bounds_secs"
        )
    width = float(window_secs)
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError(f"window_secs must be a positive finite float, got {window_secs!r}")
    half = 0.5 * width
    return np.column_stack([target_times - half, target_times + half])


def _compute_1d_brackets(
    src_t: np.ndarray,
    tgt_t: np.ndarray,
    *,
    max_gap_secs: float | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute left/right bracket indices and enforce hull and ``max_gap_secs`` for 1-D times."""
    t_min = float(src_t[0])
    t_max = float(src_t[-1])
    if np.any(tgt_t < t_min) or np.any(tgt_t > t_max):
        bad_min = float(np.min(tgt_t))
        bad_max = float(np.max(tgt_t))
        raise TemporalGapExceededError(
            f"Target time range [{bad_min:.3f}, {bad_max:.3f}] lies outside "
            f"source time hull [{t_min:.3f}, {t_max:.3f}]; silent extrapolation is refused"
        )

    if src_t.shape[0] == 1:
        zeros = np.zeros(tgt_t.shape[0], dtype=np.intp)
        return zeros, zeros, 0.0

    idx_right = np.searchsorted(src_t, tgt_t, side="right")
    idx_right = np.clip(idx_right, 1, src_t.shape[0] - 1)
    idx_left = idx_right - 1

    is_exact = (tgt_t == src_t[idx_left]) | (tgt_t == src_t[idx_right])
    gaps = np.where(is_exact, 0.0, src_t[idx_right] - src_t[idx_left])
    max_gap = float(np.max(gaps)) if gaps.size > 0 else 0.0

    if max_gap_secs is not None and max_gap > max_gap_secs:
        raise TemporalGapExceededError(
            f"Bracketing source interval {max_gap:.3f} s exceeds max_gap_secs={max_gap_secs:.3f} s"
        )
    return idx_left, idx_right, max_gap


def _interp_1d_columns(
    src_t: np.ndarray,
    vals_2d: np.ndarray,
    tgt_t: np.ndarray,
    *,
    method: TemporalMethod,
    idx_left: np.ndarray,
    idx_right: np.ndarray,
) -> np.ndarray:
    """Interpolate ``vals_2d`` of shape ``(T_in, N_pix)`` on shared 1-D ``src_t``."""
    t_out = tgt_t.shape[0]
    n_pix = vals_2d.shape[1]

    if method == "nearest_time":
        dist_left = np.abs(tgt_t - src_t[idx_left])
        dist_right = np.abs(src_t[idx_right] - tgt_t)
        chosen = np.where(dist_left <= dist_right, idx_left, idx_right)
        return vals_2d[chosen, :].astype(np.float64, copy=True)

    if method == "linear_time":
        if src_t.shape[0] < 2:
            raise ValueError("linear_time requires at least 2 source timestamps")
        dt = src_t[idx_right] - src_t[idx_left]
        weights = np.where(dt > 0.0, (tgt_t - src_t[idx_left]) / dt, 0.0)[:, None]
        left_vals = vals_2d[idx_left, :]
        right_vals = vals_2d[idx_right, :]
        return ((1.0 - weights) * left_vals + weights * right_vals).astype(np.float64, copy=False)

    if method in ("cubic_hermite", "akima"):
        if src_t.shape[0] < 2:
            raise ValueError(f"{method} requires at least 2 source timestamps")
        out = np.full((t_out, n_pix), np.nan, dtype=np.float64)
        finite_cols = np.all(np.isfinite(vals_2d), axis=0)
        interp_cls = PchipInterpolator if method == "cubic_hermite" else Akima1DInterpolator
        if np.any(finite_cols):
            interpolator = interp_cls(src_t, vals_2d[:, finite_cols], axis=0)
            out[:, finite_cols] = interpolator(tgt_t)
        # Handle columns with partial NaNs independently without failing all-NaN pixels
        partial_indices = np.flatnonzero(~finite_cols)
        for col in partial_indices:
            col_vals = vals_2d[:, col]
            valid = np.isfinite(col_vals)
            if np.count_nonzero(valid) < 2:
                continue
            valid_t = src_t[valid]
            in_hull = (tgt_t >= valid_t[0]) & (tgt_t <= valid_t[-1])
            if np.any(in_hull):
                col_interp = interp_cls(valid_t, col_vals[valid])
                out[in_hull, col] = col_interp(tgt_t[in_hull])
        return out

    raise ValueError(f"Unsupported interpolation method: {method!r}")


def _aggregate_1d_window(
    src_t: np.ndarray,
    vals_2d: np.ndarray,
    tgt_t: np.ndarray,
    bounds: np.ndarray,
    *,
    method: TemporalMethod,
    max_gap_secs: float | None,
) -> tuple[np.ndarray, float]:
    """Aggregate ``vals_2d`` of shape ``(T_in, N_pix)`` over target windows on shared ``src_t``."""
    t_min = float(src_t[0])
    t_max = float(src_t[-1])
    if np.any(tgt_t < t_min) or np.any(tgt_t > t_max):
        raise TemporalGapExceededError(
            f"Target window center lies outside source time hull [{t_min:.3f}, {t_max:.3f}]"
        )

    t_out = bounds.shape[0]
    n_pix = vals_2d.shape[1]
    out = np.full((t_out, n_pix), np.nan, dtype=np.float64)
    max_gap = 0.0

    for k in range(t_out):
        start_s = float(bounds[k, 0])
        end_s = float(bounds[k, 1])
        is_contiguous_next = k < (t_out - 1) and np.isclose(
            end_s, float(bounds[k + 1, 0]), rtol=0.0, atol=1e-12
        )
        if is_contiguous_next:
            mask = (src_t >= start_s) & (src_t < end_s)
        else:
            mask = (src_t >= start_s) & (src_t <= end_s)

        if not np.any(mask):
            raise TemporalGapExceededError(
                f"Window {k} [{start_s:.3f}, {end_s:.3f}] contains zero source timestamps"
            )

        win_t = src_t[mask]
        if win_t.shape[0] >= 2:
            win_gap = float(np.max(np.diff(win_t)))
            max_gap = max(max_gap, win_gap)
            if max_gap_secs is not None and win_gap > max_gap_secs:
                raise TemporalGapExceededError(
                    f"Window {k} internal gap {win_gap:.3f} s exceeds "
                    f"max_gap_secs={max_gap_secs:.3f} s"
                )

        win_vals = vals_2d[mask, :]
        has_valid = np.any(np.isfinite(win_vals), axis=0)
        if np.any(has_valid):
            valid_slice = win_vals[:, has_valid]
            if method == "window_sum":
                out[k, has_valid] = np.nansum(valid_slice, axis=0)
            else:
                out[k, has_valid] = np.nanmean(valid_slice, axis=0)

    return out, max_gap


def resample_temporal(
    values: np.ndarray,
    source_times_secs: np.ndarray,
    target_times_secs: np.ndarray,
    *,
    method: TemporalMethod = "linear_time",
    max_gap_secs: float | None = None,
    window_secs: float | None = None,
    window_bounds_secs: np.ndarray | None = None,
) -> TemporalRemapResult:
    """Resample a 1-D through 4-D array along its leading temporal axis (axis 0).

    Supports both 1-D shared timestamps of shape ``(T_in,)`` and per-pixel
    satellite scan-time arrays of shape ``(T_in, *spatial_shape)`` matching
    ``values.shape``.

    Args:
        values: Input array of shape ``(T_in, *spatial_shape)`` (float-convertible).
        source_times_secs: Source timestamps in float seconds / epoch, either
            1-D ``(T_in,)`` or per-pixel ``(T_in, *spatial_shape)``. Must be
            finite and strictly increasing along axis 0.
        target_times_secs: 1-D target timestamps in float seconds / epoch of
            shape ``(T_out,)``.
        method: Temporal resampling operator (``nearest_time``, ``linear_time``,
            ``cubic_hermite``, ``akima``, ``window_mean``, or ``window_sum``).
        max_gap_secs: Optional maximum allowed bracketing source interval in
            seconds. If exceeded, raises :class:`TemporalGapExceededError`.
        window_secs: Window width in seconds for ``window_mean`` / ``window_sum``
            centered on each target timestamp.
        window_bounds_secs: Explicit ``(T_out, 2)`` array of ``[start, end]``
            bounds in seconds for ``window_mean`` / ``window_sum``. Contiguous
            bounds use half-open ``[start, end)`` intervals (closed on the final
            window) to guarantee exact extensive sum conservation.

    Returns:
        :class:`TemporalRemapResult` with resampled ``values``, ``method``,
        ``max_bracket_gap_secs``, and ``nan_count``.

    Raises:
        ValueError: On unsupported method, shape mismatch, non-finite or
            non-monotonic timestamps, or invalid window/gap parameters.
        TemporalGapExceededError: If any target lies outside the source time
            hull, a window has no source support, or a bracketing interval
            exceeds ``max_gap_secs``.
    """
    if method not in TEMPORAL_METHODS:
        raise ValueError(
            f"Unsupported temporal method {method!r}; expected one of {TEMPORAL_METHODS}"
        )

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError(f"values must have at least 1 dimension (time axis 0), got {arr.ndim}")

    src_t = np.asarray(source_times_secs, dtype=np.float64)
    tgt_t = np.asarray(target_times_secs, dtype=np.float64)
    if tgt_t.ndim != 1 or tgt_t.shape[0] < 1:
        raise ValueError(
            f"target_times_secs must be a non-empty 1-D array, got shape {tgt_t.shape}"
        )
    if not np.all(np.isfinite(tgt_t)):
        raise ValueError("target_times_secs must contain only finite timestamps")

    validated_gap = _validate_max_gap(max_gap_secs)
    spatial_shape = arr.shape[1:]
    t_in = arr.shape[0]
    t_out = tgt_t.shape[0]
    n_pix = int(np.prod(spatial_shape)) if spatial_shape else 1
    vals_2d = arr.reshape(t_in, n_pix)

    is_shared_time = src_t.ndim == 1
    if is_shared_time:
        if src_t.shape != (t_in,):
            raise ValueError(
                f"1-D source_times_secs length {src_t.shape[0]} != values.shape[0] ({t_in})"
            )
    elif src_t.shape != arr.shape:
        raise ValueError(
            f"Per-pixel source_times_secs shape {src_t.shape} must match values shape {arr.shape}"
        )

    _validate_time_axis(src_t, label="source_times_secs")

    bounds: np.ndarray | None = None
    if method in _WINDOW_METHODS:
        bounds = _resolve_window_bounds(
            tgt_t,
            window_secs=window_secs,
            window_bounds_secs=window_bounds_secs,
        )

    if is_shared_time:
        if method in _INTERP_METHODS:
            idx_l, idx_r, max_gap = _compute_1d_brackets(src_t, tgt_t, max_gap_secs=validated_gap)
            out_2d = _interp_1d_columns(
                src_t, vals_2d, tgt_t, method=method, idx_left=idx_l, idx_right=idx_r
            )
        else:
            assert bounds is not None
            out_2d, max_gap = _aggregate_1d_window(
                src_t, vals_2d, tgt_t, bounds, method=method, max_gap_secs=validated_gap
            )
    else:
        times_2d = src_t.reshape(t_in, n_pix)
        out_2d = np.full((t_out, n_pix), np.nan, dtype=np.float64)
        max_gap = 0.0
        for pix in range(n_pix):
            pix_t = times_2d[:, pix]
            pix_v = vals_2d[:, pix : pix + 1]
            if method in _INTERP_METHODS:
                idx_l, idx_r, pix_gap = _compute_1d_brackets(
                    pix_t, tgt_t, max_gap_secs=validated_gap
                )
                out_2d[:, pix : pix + 1] = _interp_1d_columns(
                    pix_t, pix_v, tgt_t, method=method, idx_left=idx_l, idx_right=idx_r
                )
            else:
                assert bounds is not None
                pix_out, pix_gap = _aggregate_1d_window(
                    pix_t, pix_v, tgt_t, bounds, method=method, max_gap_secs=validated_gap
                )
                out_2d[:, pix : pix + 1] = pix_out
            max_gap = max(max_gap, pix_gap)

    out_arr = out_2d.reshape((t_out, *spatial_shape))
    nan_count = int(np.count_nonzero(np.isnan(out_arr)))

    logger.debug(
        "Completed temporal resampling",
        extra={
            "event": "temporal_resample_complete",
            "method": method,
            "shared_clock": is_shared_time,
            "t_in": t_in,
            "t_out": t_out,
            "max_bracket_gap_secs": max_gap,
            "nan_count": nan_count,
        },
    )
    return TemporalRemapResult(
        values=out_arr,
        method=method,
        max_bracket_gap_secs=max_gap,
        nan_count=nan_count,
    )
