"""Split-conformal calibration, shared by every rung's outcome model.

Extracted from ``model.py`` (Tier A's gradient-boosting model) when
``tierb_gam.py`` (Tier B rung 2) needed the identical finite-sample quantile
correction -- duplicating this formula between the two model families would
risk silent numerical drift between Tier A and Tier B coverage guarantees.

Rubric element: Model Training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def finite_sample_quantile(scores: np.ndarray, coverage: float) -> float:
    """The finite-sample-corrected quantile split-conformal calibration needs.

    Returns the ``k``-th order statistic of ``scores`` with
    ``k = ceil((n + 1) * coverage)`` (Vovk et al.): at least nominal coverage
    on new exchangeable data. When ``k`` exceeds ``n`` the answer is ``inf``,
    an unbounded interval: validate first. Raises ``ValueError`` for a
    coverage outside ``(0, 1)``, an empty score array, or NaN scores.
    """

    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be strictly between zero and one")
    if len(scores) == 0:
        raise ValueError("conformal calibration requires at least one score")
    if np.isnan(scores).any():
        raise ValueError("conformal scores must not contain NaN")
    rank = int(np.ceil((len(scores) + 1) * coverage))
    if rank > len(scores):
        return float("inf")
    return float(np.sort(scores)[rank - 1])


def grouped_max_radius(
    residuals: np.ndarray, group_ids: np.ndarray | pd.Series, coverage: float
) -> float:
    """The conformal radius every rung computes the same way: max-pool
    residuals within each held-out group, then :func:`finite_sample_quantile`
    over those group-level scores.

    Every rung (``model.py``'s Tier A predictor, ``tierb_gam.py``,
    ``tierb_gb.py``, ``tierb_cnn.py``) calibrates its interval on exactly
    one score per held-out unit of exchangeability (``event_id`` for Tier A,
    ``config_id`` for Tier B): the max absolute residual over that unit's
    own candidate rows, not one score per row. The Tier B config unit is
    nested inside the held-out product-region-season family; this grouping
    does not establish exchangeability across unseen families or provide a
    family-level coverage guarantee. Before this helper existed
    that reduction was hand-copied at each fit site as
    ``pd.DataFrame({...}).groupby(...)["score"].max().to_numpy()`` followed
    by :func:`finite_sample_quantile` -- four independent copies that could
    silently drift apart. This factors both steps into one call.

    ``residuals`` and ``group_ids`` must be the same length, one entry per
    calibration row.
    """

    residuals = np.asarray(residuals, dtype=float)
    group_ids = np.asarray(group_ids)
    if len(residuals) != len(group_ids):
        raise ValueError("residuals and group_ids must be the same length")
    if len(residuals) == 0:
        raise ValueError("grouped_max_radius requires at least one row")

    grouped_scores = (
        pd.DataFrame({"group": group_ids, "score": residuals})
        .groupby("group")["score"]
        .max()
        .to_numpy()
    )
    return finite_sample_quantile(grouped_scores, coverage)


__all__ = ["finite_sample_quantile", "grouped_max_radius"]
