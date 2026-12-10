"""Fit of the baseline's covariance model to the coarse source field (Phase 3).

The model of ``estimation_variance`` is fitted to the source field alone, the
only field a user holds before the transformation. The reference is never read.

The estimate and the fit are GSTools'. ``gstools.vario_estimate_axis`` gives the
semivariogram of the field at whole-cell lags along each axis, and the lags are
put in km on the ground, as the model's range is. ``fit_variogram`` then fits
every registered family to the two axes together, and the family with the
higher coefficient of determination is kept. The semivariogram is divided by
its mean before the fit, so the fit does not depend on the field's units.

A family is refused when the optimizer fails, when its fit explains the lags no
better than their mean (``r2`` at or below zero, as for white noise), or when
its range is beyond ``MAX_RANGE_WINDOWS`` times the longer side of the source
(as for a trend). A field with no family left is returned as a failure with
the reasons, and so is a field with fewer lags than parameters.

With a native grid the fit has a nugget. GSTools reports it as the variance of
the noise in one source cell. ``tau2`` is the variance per native cell, the
nugget divided by the mean over source cells of the summed squared overlap
shares native to source, which is ``1 / f**2`` on factor ``f`` nesting.

Limits. The fit treats source cells as points, so it reads the variance of cell
means as the variance of the field, which is lower. Lags reach half an axis and
``MAX_LAG`` cells at most, and one field is one draw of the ensemble. The nugget
and the smooth variance are poorly separated by a coarse field.
``predicted_rmse`` weights the maps by target cell area, as the estate writer
weights its ``rmse`` label.
"""

from __future__ import annotations

from dataclasses import dataclass

import gstools as gs
import numpy as np

from terraroute.study.baselines.estimation_variance import (
    COVARIANCES,
    CovarianceModel,
    PlanWeights,
    _ground_axes,
    estimation_variance,
    nugget_variance,
)
from terraroute.study.estates.cases import axis_overlap_weights
from terraroute.study.operators.geographic import GeoGrid

MAX_LAG = 10
MAX_RANGE_WINDOWS = 2.0
_MODELS = {"exponential": gs.Exponential, "gaussian": gs.Gaussian}
"""GSTools' model of each family; with ``rescale=1`` its range is the family's own."""


@dataclass(frozen=True)
class CovarianceFit:
    """The kept family's model and nugget, or the reason there is none.

    ``r2`` is the coefficient of determination of the kept fit and ``scores``
    holds it for every family that was not refused. ``native`` is the grid
    ``tau2`` is a variance per cell of, or None for a fit without a nugget.
    """

    family: str | None
    model: CovarianceModel | None
    tau2: float
    r2: float
    scores: dict[str, float]
    failure: str | None
    native: GeoGrid | None = None


def _failed(reason: str) -> CovarianceFit:
    return CovarianceFit(None, None, float("nan"), float("nan"), {}, reason)


def fit_covariance(
    field: np.ndarray, source: GeoGrid, native: GeoGrid | None = None
) -> CovarianceFit:
    """Fit ``sigma2`` and ``range_km``, and ``tau2`` when ``native`` is given.

    ``field`` holds cell means on ``source``; NaN and masked cells are left out
    of the pairs. Raises ValueError when the shapes differ or ``native`` does
    not cover the source. A constant field, a field with fewer lags than
    parameters and a field every family is refused for are returned as failures.
    """
    values = np.ma.filled(np.ma.asarray(field, dtype=float), np.nan)
    if values.shape != source.shape:
        raise ValueError(f"the field has shape {values.shape}; the source grid is {source.shape}")
    finite = values[np.isfinite(values)]
    if not finite.size or not np.ptp(finite) > 1e-7 * max(1.0, float(np.abs(finite).max())):
        return _failed("constant source field")
    lat0 = 0.5 * (source.lat_edges[0] + source.lat_edges[-1])
    lags, gamma = [], []
    # GSTools names the first array axis "x"; here it is latitude.
    for name, edges in zip("xy", _ground_axes(source, lat0), strict=True):
        cells = len(edges) - 1
        reach = np.arange(1, min(cells // 2, MAX_LAG) + 1)
        lags.append(float(np.diff(edges).mean()) * reach)
        gamma.append(gs.vario_estimate_axis(values, name)[reach])
    lags, gamma = np.concatenate(lags), np.concatenate(gamma)
    known = np.isfinite(gamma)
    lags, gamma = lags[known], gamma[known]
    if len(lags) <= 2 + (native is not None):
        return _failed(f"{len(lags)} lags are too few to fit")
    scale = float(gamma.mean())
    longest = MAX_RANGE_WINDOWS * max(float(e[-1] - e[0]) for e in _ground_axes(source, lat0))

    fitted: dict[str, gs.CovModel] = {}
    scores: dict[str, float] = {}
    errors: list[str] = []
    for name, cls in _MODELS.items():
        model = cls(dim=2, rescale=1.0)
        try:
            *_, r2 = model.fit_variogram(
                lags, gamma / scale, nugget=native is not None, return_r2=True
            )
        # A field the optimizer cannot fit counts as failed, so one case never stops a sweep.
        except Exception as exc:
            errors.append(f"{name} {type(exc).__name__} {exc}")
            continue
        if not r2 > 0.0:
            errors.append(f"{name} explains no lag (r2 {r2:.2g})")
        elif not 0.0 < model.len_scale <= longest:
            errors.append(f"{name} has a range of {model.len_scale:.3g} km")
        else:
            fitted[name], scores[name] = model, float(r2)
    if not scores:
        return _failed(f"no covariance family converged ({'; '.join(errors)})")
    kept = max(scores, key=scores.get)
    tau2 = 0.0
    if native is not None:
        by_lat = axis_overlap_weights(native.lat_edges, source.lat_edges, sine=True)
        by_lon = axis_overlap_weights(native.lon_edges, source.lon_edges, sine=False)
        share = (by_lat**2).sum(axis=1).mean() * (by_lon**2).sum(axis=1).mean()
        tau2 = scale * float(fitted[kept].nugget) / float(share)
    return CovarianceFit(
        family=kept,
        model=CovarianceModel(
            COVARIANCES[kept], scale * float(fitted[kept].var), float(fitted[kept].len_scale)
        ),
        tau2=tau2,
        r2=scores[kept],
        scores=scores,
        failure=None,
        native=native,
    )


def predicted_rmse(weights: PlanWeights, fit: CovarianceFit) -> float:
    """Root of the area-weighted mean of the plan's expected squared error over mapped cells.

    The nugget's map is added for a fit with a native grid. Raises ValueError
    for a fit that failed.
    """
    if fit.model is None:
        raise ValueError(f"the covariance fit failed ({fit.failure}), so it predicts nothing")
    mse = estimation_variance(weights, fit.model)
    if fit.native is not None:
        mse = mse + nugget_variance(weights, fit.native, fit.tau2)
    area = weights.target.cell_areas_km2[weights.mapped]
    return float(np.sqrt(max((area * mse[weights.mapped]).sum() / area.sum(), 0.0)))
