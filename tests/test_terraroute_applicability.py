"""Tests for the k-NN applicability (in-envelope) estimator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import NearestNeighbors

from terraroute import applicability
from terraroute.applicability import ApplicabilityModel

NUMERIC_FEATURES = ["a", "b", "c"]
CATEGORICAL_FEATURES = ["cat1", "cat2"]


def _make_frame(rng: np.random.Generator, n: int, prefix: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": [f"{prefix}_event_{i}" for i in range(n)],
            "config_id": [f"{prefix}_config_{i}" for i in range(n)],
            "plan_id": [f"{prefix}_plan_{i}" for i in range(n)],
            "a": rng.normal(0.0, 1.0, n),
            "b": rng.normal(5.0, 2.0, n),
            "c": rng.normal(-3.0, 0.5, n),
            "cat1": rng.choice(["x", "y", "z"], n),
            "cat2": rng.choice(["p", "q"], n),
        }
    )


def _fit_model(rng: np.random.Generator, n: int = 200) -> tuple[ApplicabilityModel, pd.DataFrame]:
    calibration = _make_frame(rng, n, "cal")
    model = ApplicabilityModel.fit(
        calibration,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        coverage=0.95,
        k=5,
    )
    return model, calibration


def test_in_distribution_candidates_are_mostly_high():
    rng = np.random.default_rng(0)
    model, _ = _fit_model(rng)
    fresh = _make_frame(rng, 200, "fresh")
    scored = model.score(fresh)
    high_rate = (scored["applicability"] == "high").mean()
    assert high_rate >= 0.85


def test_far_shifted_candidates_are_mostly_low():
    rng = np.random.default_rng(0)
    model, calibration = _fit_model(rng)
    fresh = _make_frame(rng, 200, "fresh")

    shifted = fresh.copy()
    for feature in ("a", "b"):
        iqr = float(
            np.percentile(calibration[feature], 75) - np.percentile(calibration[feature], 25)
        )
        shifted[feature] = shifted[feature] + 6.0 * iqr

    scored = model.score(shifted)
    low_rate = (scored["applicability"] == "low").mean()
    assert low_rate >= 0.90


def test_unseen_category_forces_low_regardless_of_distance():
    rng = np.random.default_rng(0)
    model, calibration = _fit_model(rng)

    # A near-copy of an in-envelope calibration row, but with a categorical
    # level the model never saw during fit.
    candidate = calibration.iloc[[0]].copy()
    candidate["event_id"] = "novel_category_event"
    candidate["cat1"] = "never_seen_level"

    scored = model.score(candidate)
    row = scored.iloc[0]
    assert row["unseen_categories"] >= 1
    assert row["applicability"] == "low"
    assert row["recommended_action"] == "validate_first"


def test_nan_candidates_are_imputed_not_raised():
    rng = np.random.default_rng(0)
    model, _ = _fit_model(rng)
    fresh = _make_frame(rng, 10, "nan_case")
    fresh.loc[0, "a"] = np.nan
    fresh.loc[1, "b"] = np.nan
    fresh.loc[2, "cat1"] = np.nan

    scored = model.score(fresh)  # must not raise
    assert not scored["knn_distance"].isna().any()
    assert len(scored) == len(fresh)


def test_leave_one_out_distances_are_not_degenerate():
    # White-box check on the private helper: querying k+1 and dropping the
    # self-match must leave real, nonzero distances to *other* points, not
    # an all-zero self-distance artifact.
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 2))
    neighbors = NearestNeighbors().fit(x)
    loo = applicability._leave_one_out_distances(neighbors, x, k=5)
    assert len(loo) == 30
    assert np.median(loo) > 0


def test_fitted_threshold_reflects_nonzero_loo_distances():
    rng = np.random.default_rng(0)
    model, _ = _fit_model(rng)
    assert model.threshold > 0


def test_fit_rejects_too_few_calibration_rows():
    rng = np.random.default_rng(0)
    small = _make_frame(rng, 6, "small")  # k=5 needs at least k + 2 = 7 rows
    with pytest.raises(ValueError, match="at least 7 calibration rows"):
        ApplicabilityModel.fit(
            small,
            numeric_features=NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
            k=5,
        )


def test_id_columns_pass_through():
    rng = np.random.default_rng(0)
    model, _ = _fit_model(rng)
    fresh = _make_frame(rng, 10, "ids")

    scored = model.score(fresh)
    assert scored["event_id"].tolist() == fresh["event_id"].tolist()
    assert scored["config_id"].tolist() == fresh["config_id"].tolist()
    assert scored["plan_id"].tolist() == fresh["plan_id"].tolist()

    partial = fresh.drop(columns=["config_id"])
    scored_partial = model.score(partial)
    assert "config_id" not in scored_partial.columns
    assert "event_id" in scored_partial.columns
    assert "plan_id" in scored_partial.columns


def test_to_dict_summary():
    rng = np.random.default_rng(0)
    model, _ = _fit_model(rng)
    summary = model.to_dict()
    assert summary["k"] == 5
    assert summary["coverage"] == 0.95
    assert summary["threshold"] == model.threshold
    assert summary["numeric_features"] == NUMERIC_FEATURES
    assert summary["categorical_features"] == CATEGORICAL_FEATURES


def test_constant_and_degenerate_iqr_features_do_not_explode_the_threshold():
    rng = np.random.default_rng(7)
    n = 120
    calibration = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            # constant up to float jitter (the real dst_res_deg case)
            "res": 0.1 + rng.normal(scale=1e-15, size=n),
            # zero IQR but non-constant (the real zero_fraction case)
            "zf": np.where(rng.uniform(size=n) < 0.8, 0.0, rng.uniform(size=n)),
            "cat": "a",
        }
    )
    model = ApplicabilityModel.fit(
        calibration, numeric_features=["x", "res", "zf"], categorical_features=["cat"]
    )
    assert model.constant_features == ["res"]
    assert model.distance_features == ["x", "zf"]
    assert model.threshold < 10.0
    fresh = calibration.copy()
    fresh["x"] = rng.normal(size=n)
    scored = model.score(fresh)
    assert (scored["applicability"] == "high").mean() >= 0.85
    off = fresh.copy()
    off["res"] = 0.25
    scored_off = model.score(off)
    assert (scored_off["off_constant_features"] == 1).all()
    assert (scored_off["applicability"] == "low").all()


def _fit_at_coverage_095(n: int) -> tuple[ApplicabilityModel, pd.DataFrame]:
    calibration = _make_frame(np.random.default_rng(11), n, "cal")
    model = ApplicabilityModel.fit(
        calibration,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        coverage=0.95,
        k=5,
    )
    return model, calibration


def test_too_few_calibration_rows_for_the_coverage_certify_nothing():
    model, calibration = _fit_at_coverage_095(12)
    scored = model.score(calibration)
    assert model.to_dict()["threshold"] == np.inf
    assert (scored["applicability"] == "low").all()
    assert (scored["recommended_action"] == "validate_first").all()


def test_the_smallest_sufficient_calibration_set_can_still_certify():
    model, _ = _fit_at_coverage_095(19)
    fresh = _make_frame(np.random.default_rng(12), 50, "fresh")
    scored = model.score(fresh)
    assert np.isfinite(model.to_dict()["threshold"])
    assert (scored["applicability"] == "high").any()
