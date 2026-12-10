"""Evaluation metrics for downscaled fields.

All metrics accept an optional validity mask and optional area weights
(e.g. cos-latitude); masked cells are excluded everywhere.

Rubric element: Infrastructure.
"""

from __future__ import annotations

import numpy as np

_TINY = np.finfo(np.float64).tiny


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
