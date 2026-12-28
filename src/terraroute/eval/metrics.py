"""Evaluation metrics for regridded scalar and vector fields.

All metrics accept an optional validity mask and optional area weights
(e.g. cos-latitude or spherical-box areas); masked cells are excluded
everywhere. Pre-execution source scaling (:func:`source_scale`,
:func:`vector_source_scale`) computes ``scale_src`` strictly from the
source field and never touches the reference, enabling dimensionless
:func:`nrmse` and :func:`vector_nrmse` comparisons across estates and
units (Schema 0.8).

Rubric element: Infrastructure.
"""

from __future__ import annotations

import numpy as np

_TINY = np.finfo(np.float64).tiny
_SCALE_FLOOR = 1e-12


def block_aggregate(
    fine: np.ndarray,
    factor: int,
    weights: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean of each (factor x factor) footprint over valid cells.

    Returns ``(aggregate, weight_sum)``; blocks with zero valid weight get
    aggregate 0.0 and weight_sum 0.0.
    """
    f = np.asarray(fine, dtype=np.float64)
    ny, nx = f.shape
    if factor < 1 or ny % factor or nx % factor:
        raise ValueError(f"fine shape {f.shape} not divisible by factor {factor}")
    ncy, ncx = ny // factor, nx // factor

    w = np.ones_like(f) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != f.shape:
        raise ValueError(f"weights shape {w.shape} != fine shape {f.shape}")
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != f.shape:
            raise ValueError(f"mask shape {m.shape} != fine shape {f.shape}")
        w = w * m

    fb = f.reshape(ncy, factor, ncx, factor)
    wb = w.reshape(ncy, factor, ncx, factor)
    wsum = wb.sum(axis=(1, 3))
    agg = np.zeros((ncy, ncx), dtype=np.float64)
    np.divide((fb * wb).sum(axis=(1, 3)), wsum, out=agg, where=wsum > 0)
    return agg, wsum


def _flat_valid(
    a: np.ndarray, mask: np.ndarray | None, weights: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float64)
    w = np.ones_like(a) if weights is None else np.asarray(weights, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        return a[m], w[m]
    return a.ravel(), w.ravel()


def rmse(
    pred: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    d, w = _flat_valid(np.asarray(pred, np.float64) - np.asarray(truth, np.float64), mask, weights)
    return float(np.sqrt((w * d**2).sum() / max(w.sum(), _TINY)))


def mae(
    pred: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    d, w = _flat_valid(np.asarray(pred, np.float64) - np.asarray(truth, np.float64), mask, weights)
    return float((w * np.abs(d)).sum() / max(w.sum(), _TINY))


def bias(
    pred: np.ndarray,
    truth: np.ndarray,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    d, w = _flat_valid(np.asarray(pred, np.float64) - np.asarray(truth, np.float64), mask, weights)
    return float((w * d).sum() / max(w.sum(), _TINY))


def source_scale(
    source: np.ndarray,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    *,
    floor: float = _SCALE_FLOOR,
) -> float:
    """Pre-execution characteristic scale of ``source`` (never reads reference).

    Computes the area-weighted standard deviation over finite valid source
    cells so additive offsets (such as Kelvin temperatures) do not shrink
    dimensionless error. For spatially uniform fields (``std <= floor``),
    falls back to weighted RMS so nonzero constants retain their physical
    scale; for all-zero or empty source fields, returns ``1.0`` so downstream
    normalization stays finite and strictly positive.
    """
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"floor must be finite and positive, got {floor!r}")
    s = np.asarray(source, dtype=np.float64)
    valid = np.isfinite(s)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != s.shape:
            raise ValueError(f"mask shape {m.shape} != source shape {s.shape}")
        valid = valid & m
    if weights is not None:
        w_full = np.asarray(weights, dtype=np.float64)
        if w_full.shape != s.shape:
            raise ValueError(f"weights shape {w_full.shape} != source shape {s.shape}")
        valid = valid & np.isfinite(w_full) & (w_full > 0.0)
        w = w_full[valid]
    else:
        w = np.ones(int(valid.sum()), dtype=np.float64)
    vals = s[valid]
    wsum = float(w.sum())
    if vals.size == 0 or wsum <= 0.0:
        return 1.0
    mean = float((w * vals).sum() / wsum)
    var = float((w * (vals - mean) ** 2).sum() / wsum)
    std = float(np.sqrt(max(var, 0.0)))
    if std > floor:
        return std
    rms = float(np.sqrt(max((w * vals**2).sum() / wsum, 0.0)))
    if rms > floor:
        return rms
    return 1.0


scale_src = source_scale


def nrmse(
    pred: np.ndarray,
    truth: np.ndarray,
    scale_src: float,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """Dimensionless RMSE normalized by pre-execution ``scale_src``."""
    scale = float(scale_src)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale_src must be finite and strictly positive, got {scale_src!r}")
    return float(rmse(pred, truth, mask=mask, weights=weights) / scale)


def vector_source_scale(
    u_src: np.ndarray,
    v_src: np.ndarray,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    *,
    floor: float = _SCALE_FLOOR,
) -> float:
    """Pre-execution characteristic scale of a 2-component vector source field.

    Computes weighted vector dispersion ``sqrt(E[(u - u_bar)^2 + (v - v_bar)^2])``
    over jointly finite valid source cells, falling back to weighted speed RMS
    ``sqrt(E[u^2 + v^2])`` for uniform flow and ``1.0`` for calm/empty fields.
    """
    if not np.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"floor must be finite and positive, got {floor!r}")
    u = np.asarray(u_src, dtype=np.float64)
    v = np.asarray(v_src, dtype=np.float64)
    if u.shape != v.shape:
        raise ValueError(f"u_src shape {u.shape} != v_src shape {v.shape}")
    valid = np.isfinite(u) & np.isfinite(v)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != u.shape:
            raise ValueError(f"mask shape {m.shape} != vector shape {u.shape}")
        valid = valid & m
    if weights is not None:
        w_full = np.asarray(weights, dtype=np.float64)
        if w_full.shape != u.shape:
            raise ValueError(f"weights shape {w_full.shape} != vector shape {u.shape}")
        valid = valid & np.isfinite(w_full) & (w_full > 0.0)
        w = w_full[valid]
    else:
        w = np.ones(int(valid.sum()), dtype=np.float64)
    uv_u = u[valid]
    uv_v = v[valid]
    wsum = float(w.sum())
    if uv_u.size == 0 or wsum <= 0.0:
        return 1.0
    u_mean = float((w * uv_u).sum() / wsum)
    v_mean = float((w * uv_v).sum() / wsum)
    sq_dev = (uv_u - u_mean) ** 2 + (uv_v - v_mean) ** 2
    disp = float(np.sqrt(max((w * sq_dev).sum() / wsum, 0.0)))
    if disp > floor:
        return disp
    rms = float(np.sqrt(max((w * (uv_u**2 + uv_v**2)).sum() / wsum, 0.0)))
    if rms > floor:
        return rms
    return 1.0


def vector_rmse(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_truth: np.ndarray,
    v_truth: np.ndarray,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """Weighted root-mean-square vector error ``sqrt(E[(du)^2 + (dv)^2])``."""
    du = np.asarray(u_pred, dtype=np.float64) - np.asarray(u_truth, dtype=np.float64)
    dv = np.asarray(v_pred, dtype=np.float64) - np.asarray(v_truth, dtype=np.float64)
    if du.shape != dv.shape:
        raise ValueError(f"u shape {du.shape} != v shape {dv.shape}")
    sq_err = du**2 + dv**2
    vals, w = _flat_valid(sq_err, mask, weights)
    return float(np.sqrt((w * vals).sum() / max(w.sum(), _TINY)))


def vector_nrmse(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_truth: np.ndarray,
    v_truth: np.ndarray,
    scale_src: float,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """Dimensionless vector RMSE normalized by pre-execution ``scale_src``."""
    scale = float(scale_src)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"scale_src must be finite and strictly positive, got {scale_src!r}")
    return float(
        vector_rmse(u_pred, v_pred, u_truth, v_truth, mask=mask, weights=weights) / scale
    )


def _validate_vector_grid(
    u: np.ndarray,
    v: np.ndarray,
    dx: float | np.ndarray,
    dy: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if u_arr.ndim != 2 or v_arr.ndim != 2 or u_arr.shape != v_arr.shape:
        raise ValueError(
            f"u and v must be matching 2-D arrays, got {u_arr.shape} and {v_arr.shape}"
        )
    if u_arr.shape[0] < 2 or u_arr.shape[1] < 2:
        raise ValueError(f"vector grid needs at least 2 cells per axis, got {u_arr.shape}")
    dx_arr = np.broadcast_to(np.asarray(dx, dtype=np.float64), u_arr.shape)
    dy_arr = np.broadcast_to(np.asarray(dy, dtype=np.float64), u_arr.shape)
    if not (np.all(np.isfinite(dx_arr)) and np.all(dx_arr > 0.0)):
        raise ValueError("dx must be finite and strictly positive")
    if not (np.all(np.isfinite(dy_arr)) and np.all(dy_arr > 0.0)):
        raise ValueError("dy must be finite and strictly positive")
    return u_arr, v_arr, dx_arr, dy_arr


def vector_divergence(
    u: np.ndarray,
    v: np.ndarray,
    dx: float | np.ndarray,
    dy: float | np.ndarray,
) -> np.ndarray:
    """Horizontal divergence ``du/dx + dv/dy`` via centered finite differences."""
    u_arr, v_arr, dx_arr, dy_arr = _validate_vector_grid(u, v, dx, dy)
    du_dx = np.gradient(u_arr, axis=1) / dx_arr
    dv_dy = np.gradient(v_arr, axis=0) / dy_arr
    return du_dx + dv_dy


def vector_curl(
    u: np.ndarray,
    v: np.ndarray,
    dx: float | np.ndarray,
    dy: float | np.ndarray,
) -> np.ndarray:
    """Vertical curl (relative vorticity) ``dv/dx - du/dy`` via centered differences."""
    u_arr, v_arr, dx_arr, dy_arr = _validate_vector_grid(u, v, dx, dy)
    dv_dx = np.gradient(v_arr, axis=1) / dx_arr
    du_dy = np.gradient(u_arr, axis=0) / dy_arr
    return dv_dx - du_dy


def vector_divergence_rmse(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_truth: np.ndarray,
    v_truth: np.ndarray,
    dx: float | np.ndarray,
    dy: float | np.ndarray,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """Weighted RMSE between predicted and reference horizontal divergence."""
    div_pred = vector_divergence(u_pred, v_pred, dx, dy)
    div_truth = vector_divergence(u_truth, v_truth, dx, dy)
    valid = np.isfinite(div_pred) & np.isfinite(div_truth)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    if not valid.any():
        return float("nan")
    return rmse(div_pred, div_truth, mask=valid, weights=weights)


def vector_curl_rmse(
    u_pred: np.ndarray,
    v_pred: np.ndarray,
    u_truth: np.ndarray,
    v_truth: np.ndarray,
    dx: float | np.ndarray,
    dy: float | np.ndarray,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """Weighted RMSE between predicted and reference vertical curl (vorticity)."""
    curl_pred = vector_curl(u_pred, v_pred, dx, dy)
    curl_truth = vector_curl(u_truth, v_truth, dx, dy)
    valid = np.isfinite(curl_pred) & np.isfinite(curl_truth)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    if not valid.any():
        return float("nan")
    return rmse(curl_pred, curl_truth, mask=valid, weights=weights)


def conservation_defect_rel(
    fine: np.ndarray,
    coarse: np.ndarray,
    factor: int,
    mask: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> float:
    """Area-weighted relative conservation defect.

    Aggregates ``fine`` onto the coarse grid (weighted mean over valid cells
    per footprint) and compares against ``coarse``:

        sum_b w_b * |agg_b - coarse_b|  /  max(sum_b w_b * |coarse_b|, tiny)

    where ``w_b`` is each footprint's total valid weight. Footprints with no
    valid cells, or with a non-finite coarse value, are excluded.
    """
    c = np.asarray(coarse, dtype=np.float64)
    agg, wsum = block_aggregate(fine, factor, weights=weights, mask=mask)
    valid = (wsum > 0) & np.isfinite(c)
    if not valid.any():
        return float("nan")
    num = (wsum[valid] * np.abs(agg[valid] - c[valid])).sum()
    den = (wsum[valid] * np.abs(c[valid])).sum()
    return float(num / max(den, _TINY))
