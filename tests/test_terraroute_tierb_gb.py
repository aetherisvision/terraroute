"""Tests for M3 rung 3: the Tier B gradient-boosted outcome predictor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from terraroute.tierb_data import TIERB_NUMERIC_FEATURES
from terraroute.tierb_gb import TierBGBModel
from terraroute.tierb_policy import evaluate_tierb_routing


def _synthetic_estate(n_configs: int, *, seed: int = 0) -> pd.DataFrame:
    """Two methods whose true-best crosses over as gradient_p50 increases.

    Same crossover construction as tierb_gam.py's fixture, reused here to
    pin the opposite claim: a *pooled* model (method as an input feature,
    not a per-method curve) can recover this crossover when the model
    class has interaction capacity -- gradient boosting, unlike the GAM's
    additive model, can split on method AND gradient_p50 jointly.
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
        TierBGBModel.fit(estate, estate)


def test_fit_rejects_empty_training_or_calibration():
    estate = _synthetic_estate(10)
    train, cal = _split(estate)
    with pytest.raises(ValueError, match="non-empty"):
        TierBGBModel.fit(train.iloc[0:0], cal)
    with pytest.raises(ValueError, match="non-empty"):
        TierBGBModel.fit(train, cal.iloc[0:0])


def test_predict_requires_every_model_feature():
    estate = _synthetic_estate(20)
    train, cal = _split(estate)
    model = TierBGBModel.fit(train, cal)
    with pytest.raises(ValueError, match="missing model features"):
        model.predict(cal.drop(columns=["gradient_p50"]))


def test_route_recovers_the_real_per_config_crossover_via_a_pooled_model():
    # Unlike tierb_gam.py's per-method-curve workaround, this model pools
    # every method into one regressor with "method" as an input feature --
    # the exact design that provably CANNOT route for an additive model
    # (see tierb_gam.py's module docstring). Gradient boosting's trees can
    # split on method and gradient_p50 jointly, so this must still recover
    # real per-config routing despite the pooled design.
    estate = _synthetic_estate(60, seed=1)
    train, cal = _split(estate)
    model = TierBGBModel.fit(train, cal, max_iter=80, learning_rate=0.1, min_samples_leaf=4)

    chosen = model.route(cal)
    assert set(chosen.index) == set(cal["config_id"].unique())
    assert set(chosen.unique()) == {"lo_best", "hi_best"}, (
        "pooled routing degenerated to a single constant method across all "
        f"held-out configs: {chosen.value_counts().to_dict()}"
    )

    cal_gradient = cal.drop_duplicates("config_id").set_index("config_id")["gradient_p50"]
    low_side = chosen.index[cal_gradient.loc[chosen.index] < 3.0]
    high_side = chosen.index[cal_gradient.loc[chosen.index] > 7.0]
    assert (chosen.loc[low_side] == "lo_best").mean() >= 0.6
    assert (chosen.loc[high_side] == "hi_best").mean() >= 0.6


def test_route_output_feeds_evaluate_tierb_routing_directly():
    estate = _synthetic_estate(30, seed=2)
    train, cal = _split(estate)
    model = TierBGBModel.fit(train, cal)
    chosen = model.route(cal)

    result = evaluate_tierb_routing(cal, chosen, reconstruction_only=False)
    assert result["n_configs"] == cal["config_id"].nunique()
    assert result["mean_regret"] >= 0.0
    assert 0.0 <= result["zero_regret_rate"] <= 1.0


def test_predict_intervals_are_centered_on_the_point_prediction():
    estate = _synthetic_estate(20, seed=3)
    train, cal = _split(estate)
    model = TierBGBModel.fit(train, cal)
    predicted = model.predict(cal)

    assert model.conformal_radius >= 0.0
    center = predicted[f"predicted_{model.outcome}"]
    np.testing.assert_allclose(
        predicted["interval_upper"] - predicted["interval_lower"], 2 * model.conformal_radius
    )
    np.testing.assert_allclose(predicted["interval_lower"], center - model.conformal_radius)


def test_unseen_category_at_predict_time_produces_a_real_nan_not_a_silent_miscode():
    estate = _synthetic_estate(15, seed=4)
    train, cal = _split(estate)
    model = TierBGBModel.fit(train, cal)

    unseen = cal.copy()
    unseen["src_grid_kind"] = "a-grid-kind-never-seen-in-training"
    predicted = model.predict(unseen)

    # The fixed-vocabulary cast (pd.Categorical(..., categories=trained))
    # must turn an unseen level into NaN, not silently reuse another
    # category's integer code -- verified by confirming the underlying
    # categorical column actually contains a null after the cast, not just
    # that predict() ran without raising.
    from terraroute.tierb_gb import _features

    cast = _features(unseen, model.categories)
    assert cast["src_grid_kind"].isna().all()
    assert predicted[f"predicted_{model.outcome}"].notna().all(), (
        "HistGradientBoostingRegressor should route an unknown category "
        "through its native missing-value handling, not fail predict()"
    )


def test_predict_rejects_an_untrained_method_instead_of_silently_routing_to_it():
    # Fable found this: method is the decision variable route() ranks, not
    # a generic context feature -- an untrained method name would
    # otherwise pass through the same NaN-for-unseen-category path as
    # src_grid_kind etc. and could still win an argmin, silently routing
    # to a method the model never learned anything about.
    estate = _synthetic_estate(15, seed=6)
    train, cal = _split(estate)
    model = TierBGBModel.fit(train, cal)

    unseen = cal.copy()
    unseen["method"] = "a-method-never-trained"
    with pytest.raises(ValueError, match="no fitted curve"):
        model.predict(unseen)
    with pytest.raises(ValueError, match="no fitted curve"):
        model.route(unseen)


def test_route_does_not_duplicate_configs_when_candidates_have_a_duplicated_index():
    estate = _synthetic_estate(20, seed=5)
    train, cal = _split(estate)
    model = TierBGBModel.fit(train, cal)

    candidates = pd.concat([cal, cal.iloc[:3]])
    assert candidates.index.duplicated().any()

    chosen = model.route(candidates)

    assert len(chosen) == candidates["config_id"].nunique()
    assert not chosen.index.duplicated().any()
