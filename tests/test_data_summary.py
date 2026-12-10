"""Focused tests for terraroute.data_summary (small hand-built frames).

AI-tool use (course disclosure): written with help from Claude (Anthropic) through
Claude Code from Marston Ward's idea, and reviewed by Marston Ward.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from terraroute import data_summary as ds


def test_missing_summary_counts_nan_inf_and_zero() -> None:
    frame = pd.DataFrame(
        {
            "a": [1.0, np.nan, np.inf, 0.0],
            "b": ["x", None, "y", "z"],
            "c": [True, False, True, True],
        }
    )
    result = ds.missing_summary(frame).set_index("column")
    assert result.loc["a", "n_missing"] == 1
    assert result.loc["a", "n_nonfinite"] == 1
    assert result.loc["a", "n_zero"] == 1
    assert result.loc["b", "n_missing"] == 1
    assert result.loc["b", "n_nonfinite"] == 0
    assert result.loc["c", "n_zero"] == 0  # booleans are not counted as zeros


def test_duplicate_key_report() -> None:
    frame = pd.DataFrame({"e": [1, 1, 2, 2, 2], "m": ["a", "a", "a", "b", "b"]})
    report = ds.duplicate_key_report(frame, ["e", "m"])
    assert report == {"n_rows": 5, "n_unique_keys": 3, "n_duplicate_rows": 2}
    assert ds.duplicate_key_report(frame.drop_duplicates(), ["e", "m"])["n_duplicate_rows"] == 0


def test_constant_columns_ignores_missing() -> None:
    frame = pd.DataFrame({"k": [3.0, 3.0, np.nan], "v": [1.0, 2.0, 3.0], "b": [True, True, True]})
    assert ds.constant_columns(frame, ["k", "v", "b"]) == ["k", "b"]


def test_constant_columns_tolerates_float_noise_but_not_real_variation() -> None:
    noisy = 0.1 + np.array([0.0, 1.4e-15, -7e-15, 3e-15])
    frame = pd.DataFrame(
        {
            "noisy": noisy,  # 0.1 up to rounding noise: constant
            "small_real": [1e-6, 2e-6, 3e-6, 4e-6],  # tiny but genuinely varying
            "large": 1e6 + np.array([0.0, 1e-4, 0.0, 1e-4]),  # relative spread 1e-10
            "varying": [0.1, 0.2, 0.3, 0.4],
        }
    )
    assert ds.constant_columns(frame, list(frame.columns)) == ["noisy", "large"]
    corr = ds.spearman_matrix(frame, ["noisy", "varying"])
    assert list(corr.columns) == ["varying"]  # noise column is not ranked


def test_range_check_counts_only_violations_not_missing() -> None:
    frame = pd.DataFrame(
        {"frac": [0.0, 0.5, 1.0, 1.2, -0.1, np.nan], "res": [1.0, 0.0, -1.0, 2.0, 3.0, 4.0]}
    )
    rules = [
        ds.RangeRule("frac", 0.0, 1.0),
        ds.RangeRule("res", low=0.0, strict_low=True),
    ]
    result = ds.range_check(frame, rules).set_index("rule")
    assert result.loc["frac in [0, 1]", "n_checked"] == 5
    assert result.loc["frac in [0, 1]", "n_violations"] == 2
    assert result.loc["res in (0, inf]", "n_violations"] == 2  # 0.0 and -1.0


def test_range_check_flags_infinity() -> None:
    frame = pd.DataFrame({"x": [0.5, np.inf]})
    assert ds.range_check(frame, [ds.RangeRule("x", 0.0, 1.0)])["n_violations"].iloc[0] == 1


def test_iqr_outlier_summary_counts_per_group_without_dropping() -> None:
    frame = pd.DataFrame(
        {
            "method": ["a"] * 9 + ["b"] * 4,
            "v": [1, 1, 1, 1, 1, 1, 1, 1, 100, 1.0, 2.0, 3.0, 4.0],
        }
    )
    result = ds.iqr_outlier_summary(frame, "v").set_index("method")
    assert result.loc["a", "n_high_outliers"] == 1
    assert result.loc["a", "n_low_outliers"] == 0
    assert result.loc["b", "n_high_outliers"] == 0
    assert result.loc["a", "n"] == 9
    assert len(frame) == 13  # input untouched


def test_spearman_matrix_drops_constant_and_pairs_threshold() -> None:
    x = np.arange(20.0)
    frame = pd.DataFrame(
        {"x": x, "y": x**3, "z": -x, "w": np.tile([0.0, 1.0], 10), "const": np.ones(20)}
    )
    corr = ds.spearman_matrix(frame, ["x", "y", "z", "w", "const"])
    assert "const" not in corr.columns
    assert corr.loc["x", "y"] == 1.0  # monotone, not linear: rank correlation is exactly 1
    pairs = ds.strong_pairs(corr)
    found = {(r.feature_a, r.feature_b): r.rho for r in pairs.itertuples()}
    assert found[("x", "y")] == 1.0
    assert found[("x", "z")] == -1.0
    assert not any("w" in key for key in found)
    assert (pairs["rho"].abs().diff().dropna() <= 0).all()  # strongest first


def test_strong_pairs_empty_frame_has_columns() -> None:
    corr = pd.DataFrame([[1.0, 0.1], [0.1, 1.0]], columns=["a", "b"], index=["a", "b"])
    pairs = ds.strong_pairs(corr)
    assert pairs.empty
    assert list(pairs.columns) == ["feature_a", "feature_b", "rho"]


def test_feature_outcome_spearman_by_group_skips_constant() -> None:
    x = np.arange(10.0)
    frame = pd.DataFrame(
        {
            "method": ["a"] * 5 + ["b"] * 5,
            "f": x,
            "g": np.r_[np.ones(5), np.arange(5.0)],  # constant within group a
            "y": np.r_[x[:5], -x[5:]],
        }
    )
    result = ds.feature_outcome_spearman(frame, ["f", "g"], "y", by="method")
    keyed = {(r.group, r.feature): r.rho for r in result.itertuples()}
    assert keyed[("a", "f")] == pytest.approx(1.0)
    assert keyed[("b", "f")] == pytest.approx(-1.0)
    assert ("a", "g") not in keyed
    assert keyed[("b", "g")] == pytest.approx(-1.0)


def test_pass_balance_overall_and_by_group() -> None:
    frame = pd.DataFrame(
        {"method": ["a", "a", "a", "b"], "joint_pass": [True, False, True, False]}
    )
    result = ds.pass_balance(frame, by=["method"])
    keyed = {(r.grouping, r.group): (r.n, r.n_pass, r.pass_rate) for r in result.itertuples()}
    assert keyed[("all", "all")] == (4, 2, 0.5)
    assert keyed[("method", "a")] == (3, 2, pytest.approx(2 / 3))
    assert keyed[("method", "b")] == (1, 0, 0.0)
    assert len(frame) == 4  # input untouched


def test_add_cells_per_feature_and_reconstruction_rows() -> None:
    frame = pd.DataFrame({"feature_scale_km": [100.0, 50.0], "src_resolution_km": [50.0, 100.0]})
    assert ds.add_cells_per_feature(frame)["cells_per_feature"].tolist() == [2.0, 0.5]
    estate = pd.DataFrame({"resolution_ratio": [1.0, 2.0, 2.0]})
    assert len(ds.reconstruction_rows(estate)) == 2


def test_idealized_examples_are_exact_where_theory_says() -> None:
    cases = ds.idealized_examples()
    assert set(cases) == {"affine", "front", "pulse", "wave"}
    for case in cases.values():
        assert case["source"].shape == (ds.IDEALIZED_N_SOURCE,) * 2
        assert case["exact"].shape == (ds.IDEALIZED_N_TARGET,) * 2
        # Conservative remapping keeps the domain mean (both grids cover the unit square).
        assert case["results"]["conservative"].mean() == pytest.approx(case["source"].mean())
    # Bilinear reproduces a tilted plane away from the edge cells it cannot bracket.
    affine = cases["affine"]
    inner = slice(2, -2)
    assert np.allclose(
        affine["results"]["bilinear"][inner, inner], affine["exact"][inner, inner]
    )
    # A sharp front costs every method something.
    assert min(cases["front"]["error"].values()) > 0
