"""Multi-sensor GEO+LEO compositing operators with coupled CTH parallax uncertainty.

Provides per-pixel multi-sensor compositing across heterogeneous geostationary
(GEO, e.g., GOES-East/West, Himawari, MTG) and low-Earth-orbit (LEO, e.g.,
VIIRS, MODIS) observations:

* ``min_zenith`` — selects the valid member with the lowest viewing zenith
  angle (VZA) at each pixel to minimize limb foreshortening and cloud-top
  parallax error.
* ``latest`` — selects the most recent valid observation timestamp at each
  pixel (breaking exact timestamp ties by lowest VZA).
* ``windowed_min_zenith`` — restricts candidates to valid observations within
  ``window_secs`` of ``target_time_secs`` (``|t - t_target| <= window_secs``)
  and selects the lowest VZA among those fresh observations.

Coupled CTH parallax uncertainty budget:
* ``compute_parallax_uncertainty_km(cth_km, cth_uncertainty_km, viewing_zenith_deg)``
  propagates cloud-top height (CTH) retrieval uncertainty ``Delta_h`` (km) into
  horizontal geolocation uncertainty ``Delta_s = Delta_h * tan(theta_v)`` (km),
  masking oblique limb angles exceeding ``max_zenith_deg`` (default 75.0 deg)
  as ``NaN``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

CompositeMethod = Literal["min_zenith", "latest", "windowed_min_zenith"]

COMPOSITE_METHODS: tuple[CompositeMethod, ...] = (
    "min_zenith",
    "latest",
    "windowed_min_zenith",
)

DEFAULT_MAX_ZENITH_DEG: float = 75.0


@dataclass(frozen=True)
class CompositeResult:
    """Result of a multi-sensor GEO+LEO compositing operation.

    Attributes:
        values: Composited field of shape ``(*spatial_shape,)`` (float64);
            ``NaN`` where no valid member exists.
        selected_member_index: Zero-based index of the chosen sensor member per
            pixel (int64), or ``-1`` where no valid member exists.
        selected_zenith_deg: Viewing zenith angle (degrees) of the chosen
            member per pixel (float64), or ``NaN`` where no valid member exists.
        parallax_uncertainty_km: Horizontal parallax geolocation uncertainty
            ``Delta_s = Delta_h * tan(theta_v)`` (km, float64) for the chosen
            member, or ``NaN`` where invalid or masked by the limb-angle cap.
        valid_fraction: Fraction of spatial pixels with a valid composited
            observation, in ``[0.0, 1.0]``.
    """

    values: np.ndarray
    selected_member_index: np.ndarray
    selected_zenith_deg: np.ndarray
    parallax_uncertainty_km: np.ndarray
    valid_fraction: float


def _validate_max_zenith_deg(max_zenith_deg: float) -> float:
    """Validate limb-angle cap ``max_zenith_deg`` in ``(0.0, 90.0)`` degrees."""
    cap = float(max_zenith_deg)
    if not np.isfinite(cap) or cap <= 0.0 or cap >= 90.0:
        raise ValueError(
            f"max_zenith_deg must be finite and strictly within (0, 90), got {max_zenith_deg!r}"
        )
    return cap


def compute_parallax_uncertainty_km(
    cth_km: np.ndarray | float,
    cth_uncertainty_km: np.ndarray | float,
    viewing_zenith_deg: np.ndarray | float,
    *,
    max_zenith_deg: float = DEFAULT_MAX_ZENITH_DEG,
) -> np.ndarray:
    """Compute horizontal cloud-top parallax geolocation uncertainty (km).

    Propagates cloud-top height retrieval uncertainty ``Delta_h`` into
    horizontal displacement uncertainty along an oblique line of sight:

        Delta_s = Delta_h * tan(theta_v)

    Pixels with ``viewing_zenith_deg > max_zenith_deg`` (or ``>= 90 deg``) or
    any non-finite input are masked to ``NaN`` so limb-angle singularities
    never pollute downstream risk budgets.

    Args:
        cth_km: Cloud-top height above reference ellipsoid in kilometres
            (scalar or array, must be non-negative where finite).
        cth_uncertainty_km: 1-sigma cloud-top height uncertainty ``Delta_h``
            in kilometres (scalar or array, must be non-negative where finite).
        viewing_zenith_deg: Satellite viewing zenith angle ``theta_v`` in
            degrees (scalar or array, must be non-negative where finite).
        max_zenith_deg: Limb-angle cap in degrees (default ``75.0``); angles
            strictly above this cap are masked as ``NaN``.

    Returns:
        Broadcast float64 array of horizontal parallax uncertainty in kilometres.

    Raises:
        ValueError: If ``max_zenith_deg`` is outside ``(0, 90)`` or any finite
            entry of ``cth_km``, ``cth_uncertainty_km``, or
            ``viewing_zenith_deg`` is negative.
    """
    cap_deg = _validate_max_zenith_deg(max_zenith_deg)

    cth_arr, unc_arr, vza_arr = np.broadcast_arrays(
        np.asarray(cth_km, dtype=np.float64),
        np.asarray(cth_uncertainty_km, dtype=np.float64),
        np.asarray(viewing_zenith_deg, dtype=np.float64),
    )

    finite_cth = np.isfinite(cth_arr)
    if np.any(cth_arr[finite_cth] < 0.0):
        raise ValueError("cth_km must be non-negative where finite")

    finite_unc = np.isfinite(unc_arr)
    if np.any(unc_arr[finite_unc] < 0.0):
        raise ValueError("cth_uncertainty_km must be non-negative where finite")

    finite_vza = np.isfinite(vza_arr)
    if np.any(vza_arr[finite_vza] < 0.0):
        raise ValueError("viewing_zenith_deg must be non-negative where finite")

    valid = finite_cth & finite_unc & finite_vza & (vza_arr <= cap_deg)
    out = np.full(cth_arr.shape, np.nan, dtype=np.float64)
    if np.any(valid):
        out[valid] = unc_arr[valid] * np.tan(np.deg2rad(vza_arr[valid]))
    return out


def _broadcast_obs_times(
    obs_times_secs: np.ndarray,
    *,
    n_members: int,
    spatial_shape: tuple[int, ...],
) -> np.ndarray:
    """Broadcast observation timestamps of shape ``(M,)`` or ``(M, *spatial_shape)``."""
    raw = np.asarray(obs_times_secs, dtype=np.float64)
    full_shape = (n_members, *spatial_shape)
    if raw.shape == full_shape:
        return raw
    if raw.shape == (n_members,):
        expand_shape = (n_members, *([1] * len(spatial_shape)))
        return np.broadcast_to(raw.reshape(expand_shape), full_shape)
    raise ValueError(
        f"obs_times_secs shape {raw.shape} must be ({n_members},) or {full_shape}"
    )


def _broadcast_cth_array(
    arr: np.ndarray | float,
    *,
    n_members: int,
    spatial_shape: tuple[int, ...],
    label: str,
) -> np.ndarray:
    """Broadcast a scalar, ``(*spatial_shape,)``, or ``(M, *spatial_shape)`` CTH input."""
    raw = np.asarray(arr, dtype=np.float64)
    full_shape = (n_members, *spatial_shape)
    if raw.ndim == 0:
        return np.broadcast_to(raw, full_shape)
    if raw.shape == full_shape:
        return raw
    if raw.shape == spatial_shape:
        return np.broadcast_to(raw[None, ...], full_shape)
    raise ValueError(
        f"{label} shape {raw.shape} is incompatible with member shape {full_shape}"
    )


def composite_multi_sensor(
    values: np.ndarray,
    viewing_zenith_deg: np.ndarray,
    obs_times_secs: np.ndarray,
    *,
    method: CompositeMethod = "min_zenith",
    target_time_secs: float | None = None,
    window_secs: float | None = None,
    cth_km: np.ndarray | float = 0.0,
    cth_uncertainty_km: np.ndarray | float = 0.0,
    max_zenith_deg: float = DEFAULT_MAX_ZENITH_DEG,
) -> CompositeResult:
    """Composite multi-sensor GEO+LEO fields with coupled CTH parallax uncertainty.

    Args:
        values: Multi-sensor observations of shape ``(M, *spatial_shape)``
            where ``M >= 1`` is the number of sensor members.
        viewing_zenith_deg: Viewing zenith angles in degrees of shape
            ``(M, *spatial_shape)``. Pixels with ``viewing_zenith_deg > max_zenith_deg``
            are treated as invalid limb observations.
        obs_times_secs: Observation timestamps in float seconds / epoch, either
            1-D ``(M,)`` (one timestamp per member) or ``(M, *spatial_shape)``
            (per-pixel satellite scan times).
        method: Compositing strategy: ``min_zenith``, ``latest``, or
            ``windowed_min_zenith``.
        target_time_secs: Target analysis timestamp in seconds (required for
            ``windowed_min_zenith``).
        window_secs: Half-width tolerance in seconds around ``target_time_secs``
            (required for ``windowed_min_zenith``; members must satisfy
            ``|obs_time - target_time_secs| <= window_secs``).
        cth_km: Cloud-top height in km (scalar, ``(*spatial_shape,)``, or
            ``(M, *spatial_shape)``).
        cth_uncertainty_km: 1-sigma CTH uncertainty in km (scalar,
            ``(*spatial_shape,)``, or ``(M, *spatial_shape)``).
        max_zenith_deg: Limb-angle cap in degrees (default ``75.0``).

    Returns:
        :class:`CompositeResult` with composited values, selected member indices
        (``-1`` on fallback), selected viewing zenith angles, coupled parallax
        uncertainty (km), and ``valid_fraction``.

    Raises:
        ValueError: On unsupported method, shape mismatch, invalid limb cap,
            negative zenith/CTH inputs, or missing ``target_time_secs`` /
            ``window_secs`` for ``windowed_min_zenith``.
    """
    if method not in COMPOSITE_METHODS:
        raise ValueError(
            f"Unsupported compositing method {method!r}; expected one of {COMPOSITE_METHODS}"
        )
    cap_deg = _validate_max_zenith_deg(max_zenith_deg)

    vals = np.asarray(values, dtype=np.float64)
    if vals.ndim < 2 or vals.shape[0] < 1:
        raise ValueError(
            f"values must have shape (M, *spatial_shape) with M >= 1, got {vals.shape}"
        )
    n_members = vals.shape[0]
    spatial_shape = vals.shape[1:]

    vza = np.asarray(viewing_zenith_deg, dtype=np.float64)
    if vza.shape != vals.shape:
        raise ValueError(
            f"viewing_zenith_deg shape {vza.shape} must match values shape {vals.shape}"
        )
    finite_vza = np.isfinite(vza)
    if np.any(vza[finite_vza] < 0.0):
        raise ValueError("viewing_zenith_deg must be non-negative where finite")

    times = _broadcast_obs_times(
        obs_times_secs,
        n_members=n_members,
        spatial_shape=spatial_shape,
    )
    cth_full = _broadcast_cth_array(
        cth_km,
        n_members=n_members,
        spatial_shape=spatial_shape,
        label="cth_km",
    )
    cth_unc_full = _broadcast_cth_array(
        cth_uncertainty_km,
        n_members=n_members,
        spatial_shape=spatial_shape,
        label="cth_uncertainty_km",
    )

    eligible = np.isfinite(vals) & finite_vza & (vza <= cap_deg) & np.isfinite(times)

    if method == "windowed_min_zenith":
        if target_time_secs is None or not np.isfinite(float(target_time_secs)):
            raise ValueError("windowed_min_zenith requires a finite target_time_secs")
        if window_secs is None or not np.isfinite(float(window_secs)) or float(window_secs) < 0.0:
            raise ValueError("windowed_min_zenith requires a non-negative finite window_secs")
        eligible = eligible & (np.abs(times - float(target_time_secs)) <= float(window_secs))

    any_valid = np.any(eligible, axis=0)
    n_pix = int(np.prod(spatial_shape)) if spatial_shape else 1

    if method in ("min_zenith", "windowed_min_zenith"):
        score = np.where(eligible, vza, np.inf)
        best_idx = np.argmin(score, axis=0).astype(np.int64)
    else:
        # latest: maximize obs_times_secs; break exact timestamp ties by lowest VZA
        neg_t = np.where(eligible, -times, np.inf)
        tie_vza = np.where(eligible, vza, np.inf)
        # Lexicographic min over (-times, vza) along member axis
        flat_neg_t = neg_t.reshape(n_members, n_pix)
        flat_vza = tie_vza.reshape(n_members, n_pix)
        best_flat = np.zeros(n_pix, dtype=np.int64)
        for pix in range(n_pix):
            order = np.lexsort((flat_vza[:, pix], flat_neg_t[:, pix]))
            best_flat[pix] = int(order[0])
        best_idx = best_flat.reshape(spatial_shape)

    selected_idx = np.where(any_valid, best_idx, -1).astype(np.int64)
    gather_idx = np.where(any_valid, best_idx, 0)[None, ...]

    out_vals = np.where(
        any_valid,
        np.take_along_axis(vals, gather_idx, axis=0)[0],
        np.nan,
    )
    out_vza = np.where(
        any_valid,
        np.take_along_axis(vza, gather_idx, axis=0)[0],
        np.nan,
    )
    sel_cth = np.where(
        any_valid,
        np.take_along_axis(cth_full, gather_idx, axis=0)[0],
        np.nan,
    )
    sel_cth_unc = np.where(
        any_valid,
        np.take_along_axis(cth_unc_full, gather_idx, axis=0)[0],
        np.nan,
    )

    parallax_unc = compute_parallax_uncertainty_km(
        sel_cth,
        sel_cth_unc,
        out_vza,
        max_zenith_deg=cap_deg,
    )
    valid_fraction = float(np.mean(any_valid)) if any_valid.size > 0 else 0.0

    logger.debug(
        "Completed multi-sensor compositing",
        extra={
            "event": "multi_sensor_composite_complete",
            "method": method,
            "n_members": n_members,
            "valid_fraction": valid_fraction,
            "max_zenith_deg": cap_deg,
        },
    )
    return CompositeResult(
        values=out_vals,
        selected_member_index=selected_idx,
        selected_zenith_deg=out_vza,
        parallax_uncertainty_km=parallax_unc,
        valid_fraction=valid_fraction,
    )
