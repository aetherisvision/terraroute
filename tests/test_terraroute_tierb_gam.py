"""Tests for M3 rung 2: the Tier B additive (GAM) outcome predictor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from terraroute.tierb_data import TIERB_NUMERIC_FEATURES
from terraroute.tierb_gam import TierBGAModel
from terraroute.tierb_policy import evaluate_tierb_routing


def _synthetic_estate(n_configs: int, *, seed: int = 0) -> pd.DataFrame:
    """Two methods whose true-best crosses over as gradient_p50 increases.

    "lo_best" has lower rmse below the midpoint gradient_p50, "hi_best" has
    lower rmse above it -- a deliberately learnable, low-noise crossover so
    a correctly-specified per-method model can recover real per-config
    routing. All other numeric features get small deterministic jitter
    (never exactly constant) so SplineTransformer's (uniformly spaced,
    the sklearn default) knot placement has real min/max spread to work
    with, instead of collapsing every knot onto a single point for a
    column with zero variance.
    """

    rng = np.random.default_rng(seed)
    gradient_p50 = np.linspace(0.0, 10.0, n_configs)
    rows = []
    for i, g in enumerate(gradient_p50):
        config_id = f"cfg-{i}"
        base_numeric = {feature: float(rng.uniform(0.1, 1.0)) for feature in TIERB_NUMERIC_FEATURES}
        base_numeric["gradient_p50"] = float(g)
        base_numeric["resolution_ratio"] = 2.0
        categorical = {
            "variable": "test_var",
            "semantics": "extensive",
            "src_grid_kind": "rectilinear-block-average",
            "dst_grid_kind": "rectilinear-product-native",
        }
        lo_rmse = abs(g - 2.0)
        hi_rmse = abs(g - 8.0)
        for method, rmse in [("lo_best", lo_rmse), ("hi_best", hi_rmse)]:
            rows.append(
                {
                    "config_id": config_id,
                    "method": method,
                    "rmse": rmse,
                    **base_numeric,
                    **categorical,
                }
            )
    return pd.DataFrame(rows)


def _split(estate: pd.DataFrame, *, train_frac: float = 0.7):
    config_ids = sorted(estate["config_id"].unique())
    cut = int(len(config_ids) * train_frac)
    train_ids, cal_ids = set(config_ids[:cut]), set(config_ids[cut:])
    return (
        estate.loc[estate["config_id"].isin(train_ids)].copy(),
        estate.loc[estate["config_id"].isin(cal_ids)].copy(),
    )


def test_fit_rejects_overlapping_configs():
    estate = _synthetic_estate(10)
    with pytest.raises(ValueError, match="overlap"):
        TierBGAModel.fit(estate, estate)


def test_fit_rejects_empty_training_or_calibration():
    estate = _synthetic_estate(10)
    train, cal = _split(estate)
    with pytest.raises(ValueError, match="non-empty"):
        TierBGAModel.fit(train.iloc[0:0], cal)
    with pytest.raises(ValueError, match="non-empty"):
        TierBGAModel.fit(train, cal.iloc[0:0])


def test_predict_requires_every_model_feature():
    estate = _synthetic_estate(10)
    train, cal = _split(estate)
    model = TierBGAModel.fit(train, cal)
    with pytest.raises(ValueError, match="missing model features"):
        model.predict(cal.drop(columns=["gradient_p50"]))


def test_predict_rejects_a_method_with_no_fitted_curve():
    estate = _synthetic_estate(10)
    train, cal = _split(estate)
    model = TierBGAModel.fit(train, cal)
    unseen = cal.copy()
    unseen["method"] = "never_trained_on"
    with pytest.raises(ValueError, match="no fitted curve"):
        model.predict(unseen)


def test_route_recovers_the_real_per_config_crossover():
    # Real, honest scientific claim being pinned here: a per-method model
    # can express routing that genuinely varies by config, unlike a single
    # pooled model with "method" as an input feature (see the module
    # docstring's account of that first, rejected design -- it routed every
    # config to the same method, unconditionally, because within a config
    # every feature except "method" is identical across candidate rows, so
    # an additive model's method effect is one global offset).
    estate = _synthetic_estate(40, seed=1)
    train, cal = _split(estate)
    model = TierBGAModel.fit(train, cal)

    chosen = model.route(cal)
    assert set(chosen.index) == set(cal["config_id"].unique())
    assert set(chosen.unique()) == {"lo_best", "hi_best"}, (
        "routing degenerated back to a single constant method across all "
        f"held-out configs: {chosen.value_counts().to_dict()}"
    )

    # Low-gradient calibration configs should mostly route to lo_best, and
    # high-gradient ones mostly to hi_best -- not exact (splines + Ridge on
    # noisy jitter won't recover a perfect step), but directionally real.
    cal_gradient = cal.drop_duplicates("config_id").set_index("config_id")["gradient_p50"]
    low_side = chosen.index[cal_gradient.loc[chosen.index] < 3.0]
    high_side = chosen.index[cal_gradient.loc[chosen.index] > 7.0]
    assert (chosen.loc[low_side] == "lo_best").mean() >= 0.6
    assert (chosen.loc[high_side] == "hi_best").mean() >= 0.6


def test_route_output_feeds_evaluate_tierb_routing_directly():
    estate = _synthetic_estate(40, seed=2)
    train, cal = _split(estate)
    model = TierBGAModel.fit(train, cal)
    chosen = model.route(cal)

    result = evaluate_tierb_routing(cal, chosen, reconstruction_only=False)
    assert result["n_configs"] == cal["config_id"].nunique()
    assert result["mean_regret"] >= 0.0
    assert 0.0 <= result["zero_regret_rate"] <= 1.0


def test_predict_intervals_are_centered_on_the_point_prediction():
    estate = _synthetic_estate(20, seed=3)
    train, cal = _split(estate)
    model = TierBGAModel.fit(train, cal)
    predicted = model.predict(cal)

    assert model.conformal_radius >= 0.0
    center = predicted[f"predicted_{model.outcome}"]
    np.testing.assert_allclose(
        predicted["interval_upper"] - predicted["interval_lower"], 2 * model.conformal_radius
    )
    np.testing.assert_allclose(predicted["interval_lower"], center - model.conformal_radius)


def test_route_does_not_duplicate_configs_when_candidates_have_a_duplicated_index():
    # A candidates frame with a duplicated pandas index (e.g. from an
    # un-reset concat upstream) must not leak into route()'s output via
    # groupby(...).idxmin() + .loc[idx] silently expanding a winning label
    # that happens to repeat -- pins the fix Fable found in review.
    estate = _synthetic_estate(20, seed=5)
    train, cal = _split(estate)
    model = TierBGAModel.fit(train, cal)

    candidates = pd.concat([cal, cal.iloc[:3]])
    assert candidates.index.duplicated().any()

    chosen = model.route(candidates)

    assert len(chosen) == candidates["config_id"].nunique()
    assert not chosen.index.duplicated().any()


def test_outcome_models_cover_exactly_the_methods_seen_in_training():
    estate = _synthetic_estate(15, seed=4)
    train, cal = _split(estate)
    model = TierBGAModel.fit(train, cal)
    assert set(model.outcome_models) == set(train["method"].unique()) == {"lo_best", "hi_best"}
