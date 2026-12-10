"""Estimation variance of a linear plan under a separable covariance model (Phase 3).

A linear plan predicts each target cell mean from the source cell means,
``t_j = sum_i W_ji s_i``. When the field is second-order stationary with
covariance C and the weights of a row sum to one, the unknown mean cancels and
the expected squared error of target cell j is Matheron's (1963) estimation
variance

    MSE_j = C(T_j, T_j) - 2 sum_i W_ji C(S_i, T_j) + sum_i sum_k W_ji W_jk C(S_i, S_k),
    C(A, B) = (1 / (|A||B|)) int_A int_B C(x - y) dx dy.

The covariance is separable, C(h) = sigma^2 g(|hx| / a) g(|hy| / a), so the
covariance of two rectangles is the product of two interval terms, each in
closed form through the second antiderivative of g (``block_correlation``).

Distances are on the ground. Cells are rectangles on the plane tangent at the
centre latitude of the source grid, ``y = R lat`` and ``x = R cos(lat0) lon``
in km, with the same ``lat0`` for both grids.

The weights are the full matrix ESMF built for the operator, in coordinate
form (``operator_weights``). ESMF places cell edges on great circles, so its
weights are not a product of one matrix per axis. A test holds the matrix to
the operator's response to every source-cell basis field. A target cell the
operator leaves unmapped is NaN in every map.

White noise of variance tau^2 at the support of a native grid is one more
covariance of the same form. Source and target cells average the noise by
their overlap shares A with the native cells, so its block covariances are the
Gram matrices A A^T per axis (``nugget_variance``).

Limits. The maps describe an ensemble of stationary fields, and one case is
one draw. One range serves both axes. The tangent plane suits regional
windows, and periodic grids are refused. The fit of the model to the coarse
source field is in ``covariance_fit``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import erf

from terraroute.study.estates.cases import axis_overlap_weights
from terraroute.study.operators import geographic
from terraroute.study.operators.geographic import EARTH_RADIUS_KM, GeoGrid


@dataclass(frozen=True)
class CovarianceFamily:
    """A one-axis correlation family. Both functions take ``u = |h| / range``.

    ``g(u)`` is the correlation. ``f(u)`` gives ``Phi(h) = range^2 f(|h| / range)``,
    the even second antiderivative of g with ``Phi(0) = Phi'(0) = 0``, which is
    all the closed-form block correlations need.
    """

    g: Callable[[np.ndarray], np.ndarray]
    f: Callable[[np.ndarray], np.ndarray]


def _f_exponential(u: np.ndarray) -> np.ndarray:
    # u - 1 + exp(-u) cancels to u^2 / 2 for small u, so its Taylor series takes
    # over below 1e-3, where the truncation error is under 3e-15 relative.
    series = u * u * (0.5 - u * (1.0 / 6.0 - u * (1.0 / 24.0 - u / 120.0)))
    return np.where(u < 1e-3, series, u + np.expm1(-u))


def _f_gaussian(u: np.ndarray) -> np.ndarray:
    return 0.5 * math.sqrt(math.pi) * u * erf(u) + 0.5 * np.expm1(-u * u)


COVARIANCES: dict[str, CovarianceFamily] = {
    "exponential": CovarianceFamily(g=lambda u: np.exp(-u), f=_f_exponential),
    "gaussian": CovarianceFamily(g=lambda u: np.exp(-u * u), f=_f_gaussian),
}


@dataclass(frozen=True)
class CovarianceModel:
    """``sigma2 g(|hx| / range_km) g(|hy| / range_km)`` with lags in km on the ground."""

    family: CovarianceFamily
    sigma2: float
    range_km: float

    def __post_init__(self) -> None:
        if self.sigma2 < 0.0 or not self.range_km > 0.0:
            raise ValueError("a covariance model needs sigma2 >= 0 and range_km > 0")


def block_correlation(
    edges_i: np.ndarray, edges_j: np.ndarray, range_: float, family: CovarianceFamily
) -> np.ndarray:
    """Mean of ``g(|x - y| / range_)`` over each interval pair, rows from ``edges_i``.

    ``c(I, J) = D(I, J) / (|I||J|)`` with, for ``I = [a1, b1]`` and ``J = [a2, b2]``,
    ``D = Phi(b1 - a2) + Phi(a1 - b2) - Phi(a1 - a2) - Phi(b1 - b2)``. Edges and
    range share one unit, whichever it is.
    """
    ei, ej = np.asarray(edges_i, dtype=float), np.asarray(edges_j, dtype=float)
    a1, b1 = ei[:-1, None], ei[1:, None]
    a2, b2 = ej[None, :-1], ej[None, 1:]

    def phi(h: np.ndarray) -> np.ndarray:
        return range_ * range_ * family.f(np.abs(h) / range_)

    return (phi(b1 - a2) + phi(a1 - b2) - phi(a1 - a2) - phi(b1 - b2)) / ((b1 - a1) * (b2 - a2))


@dataclass(frozen=True)
class PlanWeights:
    """The nonzero weights of one operator on one grid pair, in coordinate form.

    ``rows`` and ``cols`` are flat cell indices of the target and the source in
    row-major ``[lat, lon]`` order. ``mapped`` has the target's shape and is
    False where the operator returns NaN.
    """

    method: str
    source: GeoGrid
    target: GeoGrid
    rows: np.ndarray
    cols: np.ndarray
    values: np.ndarray
    mapped: np.ndarray


def operator_weights(method: str, source: GeoGrid, target: GeoGrid) -> PlanWeights:
    """The weights of ``geographic.OPERATORS[method]``, checked for unit row sums.

    Raises ValueError for a periodic grid and for grids with no longitude in
    common, since the planar lags ignore the wrap, and for a mapped row whose
    weights do not sum to one, since the unknown mean cancels only then.
    """
    if source.periodic or target.periodic:
        raise ValueError("the estimation variance is planar; periodic grids are not supported")
    if target.lon_edges[0] >= source.lon_edges[-1] or target.lon_edges[-1] <= source.lon_edges[0]:
        raise ValueError("the grids share no longitude interval; write both in one convention")
    weights = PlanWeights(
        method, source, target, *geographic.regrid_weights(method, source, target)
    )
    sums = np.bincount(weights.rows, weights=weights.values, minlength=weights.mapped.size)
    if not np.allclose(sums[weights.mapped.ravel()], 1.0, atol=1e-9, rtol=0.0):
        raise ValueError(f"{method!r} has mapped rows whose weights do not sum to one")
    return weights


Axes = tuple[np.ndarray, np.ndarray]


def _quadratic_form(weights: PlanWeights, ss: Axes, st: Axes, tt: Axes) -> np.ndarray:
    """``v - 2 b + q`` per target cell for cell covariances that factor per axis.

    Each argument holds a latitude term and a longitude term whose product is
    the covariance of two cells. ``ss`` is source by source, ``st`` source by
    target and ``tt`` each target cell with itself. Only the nonzero weights enter
    ``b``, and only the pairs of nonzero weights within one row enter ``q``, so
    no matrix of all source cell pairs is formed.
    """
    order = np.argsort(weights.rows, kind="stable")
    rows, w = weights.rows[order], weights.values[order]
    ty, tx = np.divmod(rows, weights.target.shape[1])
    sy, sx = np.divmod(weights.cols[order], weights.source.shape[1])
    size = weights.mapped.size
    b = np.bincount(rows, weights=w * st[0][sy, ty] * st[1][sx, tx], minlength=size)
    # Every nonzero is paired with each nonzero of its own row, which sorting made contiguous.
    count = np.bincount(rows, minlength=size)[rows]
    left = np.repeat(np.arange(rows.size), count)
    within = np.arange(left.size) - np.repeat(np.cumsum(count) - count, count)
    right = np.searchsorted(rows, rows)[left] + within
    pair = w[left] * w[right] * ss[0][sy[left], sy[right]] * ss[1][sx[left], sx[right]]
    q = np.bincount(rows[left], weights=pair, minlength=size)
    value = np.outer(tt[0], tt[1]) + (q - 2.0 * b).reshape(weights.mapped.shape)
    return np.where(weights.mapped, value, np.nan)


def _ground_axes(grid: GeoGrid, lat0: float) -> Axes:
    """Latitude and longitude edges in km on the plane tangent at latitude ``lat0``."""
    y = EARTH_RADIUS_KM * np.deg2rad(grid.lat_edges)
    x = EARTH_RADIUS_KM * math.cos(math.radians(lat0)) * np.deg2rad(grid.lon_edges)
    return y, x


def estimation_variance(weights: PlanWeights, model: CovarianceModel) -> np.ndarray:
    """Expected squared error of every target cell under ``model``, NaN where unmapped."""
    lat0 = 0.5 * (weights.source.lat_edges[0] + weights.source.lat_edges[-1])
    source = _ground_axes(weights.source, lat0)
    target = _ground_axes(weights.target, lat0)

    def corr(edges_i: np.ndarray, edges_j: np.ndarray) -> np.ndarray:
        return block_correlation(edges_i, edges_j, model.range_km, model.family)

    ss = tuple(corr(s, s) for s in source)
    st = tuple(corr(s, t) for s, t in zip(source, target, strict=True))
    tt = tuple(np.diag(corr(t, t)) for t in target)
    return model.sigma2 * _quadratic_form(weights, ss, st, tt)


def nugget_variance(weights: PlanWeights, native: GeoGrid, tau2: float) -> np.ndarray:
    """Share of the expected squared error from white noise at ``native`` support.

    The noise has variance ``tau2`` per native cell and is independent of the
    smooth field, so this map adds to ``estimation_variance``. Raises ValueError
    when the native grid does not cover the source and the target.
    """

    def shares(grid: GeoGrid) -> Axes:
        return (
            axis_overlap_weights(native.lat_edges, grid.lat_edges, sine=True),
            axis_overlap_weights(native.lon_edges, grid.lon_edges, sine=False),
        )

    source, target = shares(weights.source), shares(weights.target)
    ss = tuple(s @ s.T for s in source)
    st = tuple(s @ t.T for s, t in zip(source, target, strict=True))
    tt = tuple((t * t).sum(axis=1) for t in target)
    return tau2 * _quadratic_form(weights, ss, st, tt)
