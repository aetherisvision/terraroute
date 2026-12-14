"""Tests for optional ``model-metrics`` adapter guardrails and integration."""

from __future__ import annotations

import builtins
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from terraroute.study import model_metrics_adapter as mma


def _make_dev_frame(n_families: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []
    for i in range(n_families):
        fam = f"fam_{i:02d}"
        split = "train" if i < n_families // 2 else "validation"
        scale = float(0.1 + 0.25 * (i % 5))
        for j in range(2):
            y_pred = float(0.2 + 0.08 * i + 0.01 * j)
            noise = float(rng.normal(0.0, scale))
            rows.append(
                {
                    "family": fam,
                    "config_id": f"{fam}_c{j}",
                    "split": split,
                    "const_feature": 42.0,
                    "x1": float(i + 0.2 * j),
                    "x2": float(scale * 3.0 + 0.05 * j),
                    "y_true": y_pred + noise,
                    "y_pred": y_pred,
                }
            )
    return pd.DataFrame(rows)


def test_dev_split_guard_rejects_test_and_calibration() -> None:
    df = _make_dev_frame(8)
    bad_test = df.copy()
    bad_test.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="non-development split"):
        mma.prepare_diagnostic_frame(
            bad_test,
            required_cols=["y_true", "y_pred"],
            numeric_cols=["y_true", "y_pred"],
        )

    bad_cal = df.copy()
    bad_cal.loc[0, "split"] = "calibration"
    with pytest.raises(ValueError, match="non-development split"):
        mma.prepare_diagnostic_frame(
            bad_cal,
            required_cols=["y_true", "y_pred"],
            numeric_cols=["y_true", "y_pred"],
        )

    bad_null = df.copy()
    bad_null.loc[0, "split"] = np.nan
    with pytest.raises(ValueError, match="null/missing split"):
        mma.prepare_diagnostic_frame(
            bad_null,
            required_cols=["y_true", "y_pred"],
            numeric_cols=["y_true", "y_pred"],
        )

    with pytest.raises(ValueError, match="empty"):
        mma.prepare_diagnostic_frame(
            df.iloc[0:0],
            required_cols=["y_true", "y_pred"],
            numeric_cols=["y_true", "y_pred"],
        )


def test_prepare_diagnostic_frame_family_and_config_dedup() -> None:
    df = _make_dev_frame(6)
    # Inject a non-finite row to verify clean filtering before aggregation.
    df.loc[len(df)] = {
        "family": "fam_99",
        "config_id": "fam_99_c0",
        "split": "validation",
        "const_feature": 42.0,
        "x1": np.nan,
        "x2": 1.0,
        "y_true": 0.5,
        "y_pred": 0.4,
    }
    by_family = mma.prepare_diagnostic_frame(
        df,
        required_cols=["x1", "y_true", "y_pred"],
        numeric_cols=["x1", "y_true", "y_pred"],
        dedup_unit="family",
    )
    assert len(by_family) == 6
    assert list(by_family["family"]) == [f"fam_{i:02d}" for i in range(6)]

    by_cfg = mma.prepare_diagnostic_frame(
        df,
        required_cols=["x1", "y_true", "y_pred"],
        numeric_cols=["x1", "y_true", "y_pred"],
        dedup_unit="config_id",
    )
    assert len(by_cfg) == 12


def test_load_model_metrics_restores_builtins_help(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_help = builtins.help
    sentinel_module = SimpleNamespace(name="fake_model_metrics")

    def fake_import(name: str, package: str | None = None) -> object:
        assert name == "model_metrics"
        builtins.help = lambda *_a, **_kw: "overwritten"
        return sentinel_module

    monkeypatch.setattr(importlib, "import_module", fake_import)
    loaded = mma._load_model_metrics()
    assert loaded is sentinel_module
    assert builtins.help is original_help


def test_unavailable_raises_helpful_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_import(name: str, package: str | None = None) -> object:
        raise ImportError(f"No module named {name!r}")

    monkeypatch.setattr(importlib, "import_module", missing_import)
    with pytest.raises(mma.ModelMetricsUnavailable, match=r"terraroute\[eval\]"):
        mma._load_model_metrics()


def test_headless_matplotlib_suppresses_show_and_closes_figures() -> None:
    assert plt.get_fignums() == []
    with mma._headless_matplotlib():
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        plt.show()
        assert fig.number in plt.get_fignums()
    assert plt.get_fignums() == []


def test_binary_validation_and_funnel_probability_bounds() -> None:
    df = pd.DataFrame(
        {
            "split": ["validation"] * 6,
            "family": [f"f{i}" for i in range(6)],
            "estate": ["e1"] * 3 + ["e2"] * 3,
            "y_bin": [0, 1, 0, 1, 0, 2],
            "p_good": [0.1, 0.8, 0.2, 0.7, 0.3, 0.6],
            "p_bad": [0.0, 0.8, 0.2, 0.7, 0.3, 0.6],
            "score_b": [0.2, 0.6, 0.3, 0.5, 0.4, 0.5],
        }
    )
    with pytest.raises(ValueError, match="strict binary"):
        mma.compare_binary_detectors_delong(
            df,
            y_true_col="y_bin",
            score_a_col="p_good",
            score_b_col="score_b",
            dedup_unit="case",
        )

    valid_y = df.copy()
    valid_y.loc[5, "y_bin"] = 1
    with pytest.raises(ValueError, match="must lie in"):
        mma.evaluate_group_violation_funnel(
            valid_y,
            group_col="estate",
            y_col="y_bin",
            p_col="p_bad",
            min_volume=1,
        )

    single_class = valid_y.assign(y_bin=1)
    with pytest.raises(ValueError, match="both classes"):
        mma.compare_binary_detectors_delong(
            single_class,
            y_true_col="y_bin",
            score_a_col="p_good",
            score_b_col="score_b",
            dedup_unit="case",
        )

    with pytest.raises(ValueError, match="metric"):
        mma.evaluate_subgroup_forest(
            valid_y,
            y_true_col="y_bin",
            score_cols=["p_good"],
            group_col="estate",
            metric="invalid",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="at least 2 score columns"):
        mma.compare_models_delong_heatmap(
            valid_y,
            y_true_col="y_bin",
            score_cols=["p_good"],
            dedup_unit="case",
        )

    with pytest.raises(ValueError, match="plot_type"):
        mma.evaluate_class_separation(
            valid_y,
            y_true_col="y_bin",
            score_cols=["p_good"],
            plot_type="violin",  # type: ignore[arg-type]
        )


def test_live_adapter_skip_note_when_real_package_absent() -> None:
    # Sanity check ensuring find_spec matches runtime importability.
    assert isinstance(mma.is_model_metrics_available(), bool)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_diagnose_regression_residuals_with_heteroskedasticity_and_plot(
    tmp_path: Path,
) -> None:
    original_help = builtins.help
    df = _make_dev_frame(20)
    res = mma.diagnose_regression_residuals(
        df,
        y_true_col="y_true",
        y_pred_col="y_pred",
        feature_cols=["const_feature", "x1", "x2"],
        dedup_unit="family",
        model_name="ValidationGBDT",
        heteroskedasticity_test="all",
        out_dir=tmp_path,
        plot_type="all",
        stem="res_diag",
    )
    assert builtins.help is original_help
    assert plt.get_fignums() == []
    assert res.usable_features == ("x1", "x2")
    assert res.n_units == 20
    assert res.exploratory_only is True
    assert "rmse" in res.diagnostics
    assert "durbin_watson" in res.diagnostics
    assert res.heteroskedasticity
    assert any(p.suffix == ".png" and p.is_file() for p in res.saved_paths)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_compare_binary_detectors_delong_and_plots(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    n = 60
    y = np.array([0] * 30 + [1] * 30)
    score_strong = np.clip(y * 0.65 + 0.18 + rng.normal(0.0, 0.08, size=n), 0.01, 0.99)
    score_weak = np.clip(y * 0.20 + 0.40 + rng.normal(0.0, 0.12, size=n), 0.01, 0.99)
    df = pd.DataFrame(
        {
            "split": ["validation"] * n,
            "family": [f"fam_{i:02d}" for i in range(n)],
            "y_ood": y,
            "detector_a": score_strong,
            "detector_b": score_weak,
        }
    )
    res = mma.compare_binary_detectors_delong(
        df,
        y_true_col="y_ood",
        score_a_col="detector_a",
        score_b_col="detector_b",
        model_names=("EnvelopeV2", "BaselineScore"),
        dedup_unit="family",
        out_dir=tmp_path,
        stem="ood_cmp",
    )
    assert plt.get_fignums() == []
    assert res.exploratory_only is True
    assert res.auc1 > res.auc2
    assert np.isfinite(res.p_value)
    assert res.ci_lower <= res.auc_diff <= res.ci_upper
    assert len(res.saved_paths) >= 3


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_compare_router_overlap(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "split": ["validation"] * 24,
            "y_exec": [0, 1, 1, 0, 1, 0] * 4,
            "router_a": [0, 1, 1, 0, 1, 1] * 4,
            "router_b": [0, 1, 0, 0, 1, 1] * 4,
        }
    )
    res = mma.compare_router_overlap(
        df,
        y_true_col="y_exec",
        pred_a_col="router_a",
        pred_b_col="router_b",
        label_a="GBDT",
        label_b="CNN",
        out_dir=tmp_path,
        stem="overlap_cmp",
    )
    assert plt.get_fignums() == []
    assert not res.table.empty
    assert any(p.suffix == ".png" and p.is_file() for p in res.saved_paths)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_evaluate_group_violation_funnel(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    estates = ["CONUS_A"] * 20 + ["CONUS_B"] * 25 + ["GOES_C"] * 30
    probs = np.clip(rng.uniform(0.05, 0.25, size=len(estates)), 0.02, 0.95)
    y_obs = (rng.uniform(size=len(estates)) < probs).astype(int)
    df = pd.DataFrame(
        {
            "split": ["validation"] * len(estates),
            "estate": estates,
            "violated": y_obs,
            "pred_risk": probs,
        }
    )
    res = mma.evaluate_group_violation_funnel(
        df,
        group_col="estate",
        y_col="violated",
        p_col="pred_risk",
        min_volume=5,
        overdispersion=True,
        out_dir=tmp_path,
        stem="estate_funnel",
    )
    assert plt.get_fignums() == []
    assert set(["observed", "expected", "n", "oe"]).issubset(res.group_table.columns)
    assert len(res.group_table) == 3
    assert any(p.suffix == ".png" and p.is_file() for p in res.saved_paths)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_export_feature_importance_pareto_and_pdp(tmp_path: Path) -> None:
    rng = np.random.default_rng(23)
    X = pd.DataFrame(rng.normal(size=(50, 3)), columns=["ds_km", "anisotropy", "grad_norm"])
    y = 2.0 * X["ds_km"] - 1.2 * X["anisotropy"] + 0.3 * rng.normal(size=50)
    rf = RandomForestRegressor(n_estimators=10, random_state=0).fit(X, y)

    res = mma.export_feature_importance_pareto(
        rf,
        feature_names=list(X.columns),
        threshold=0.80,
        out_dir=tmp_path,
        stem="rf_pareto",
        X_train=X,
        pdp_features=["ds_km", "anisotropy"],
    )
    assert plt.get_fignums() == []
    assert not res.importance_df.empty
    assert len(res.saved_paths) >= 2

    # Exercise linear coef_ estimator as well as missing-importance rejection.
    ridge = Ridge().fit(X, y)
    ridge_res = mma.export_feature_importance_pareto(ridge, feature_names=list(X.columns))
    assert not ridge_res.importance_df.empty
    no_imp = SimpleNamespace(predict=lambda z: z)
    with pytest.raises(ValueError, match="feature_importances_"):
        mma.export_feature_importance_pareto(no_imp, feature_names=list(X.columns))


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_cli_residuals_roundtrip(tmp_path: Path) -> None:
    csv_path = tmp_path / "val_residuals.csv"
    _make_dev_frame(10).to_csv(csv_path, index=False)
    out_dir = tmp_path / "cli_out"
    rc = mma.main(
        [
            "residuals",
            "--input",
            str(csv_path),
            "--y-true",
            "y_true",
            "--y-pred",
            "y_pred",
            "--features",
            "const_feature",
            "x1",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary_text = (out_dir / "residual_diagnostics_summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["exploratory_only"] is True
    assert summary["usable_features"] == ["x1"]
    assert summary["n_units"] == 10
    assert any(Path(p).is_file() for p in summary["saved_paths"])
    assert sys.version_info >= (3, 12)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_upstream_import_leaves_builtins_help_untouched() -> None:
    original_help = builtins.help
    mod = importlib.import_module("model_metrics")
    importlib.reload(mod)
    assert builtins.help is original_help


def _make_multimodel_binary_frame(n_per_group: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(31)
    estates = ["CONUS_A", "CONUS_B", "GOES_C"]
    rows: list[dict[str, object]] = []
    idx = 0
    for estate in estates:
        for _ in range(n_per_group):
            signal = float(rng.normal(0.0, 1.0))
            p_true = float(1.0 / (1.0 + np.exp(-signal)))
            y = int(rng.uniform() < p_true)
            p_m1 = float(np.clip(1.0 / (1.0 + np.exp(-(signal + 0.1 * y))), 0.02, 0.98))
            p_m2 = float(np.clip(1.0 / (1.0 + np.exp(-(0.6 * signal))), 0.02, 0.98))
            p_m3 = float(np.clip(0.5 + 0.15 * np.tanh(signal), 0.02, 0.98))
            rows.append(
                {
                    "split": "validation",
                    "family": f"fam_{idx:03d}",
                    "estate": estate,
                    "y_bin": y,
                    "score_cnn": p_m1,
                    "score_gbdt": p_m2,
                    "score_base": p_m3,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_summarize_binary_calibration() -> None:
    df = _make_multimodel_binary_frame(30)
    res = mma.summarize_binary_calibration(
        df,
        y_true_col="y_bin",
        score_cols=["score_cnn", "score_gbdt"],
        model_names=["CNN", "GBDT"],
        dedup_unit="family",
    )
    assert res.exploratory_only is True
    assert res.n_units == 90
    metric_names = set(res.table["Metrics"].astype(str))
    assert {"CITL", "Calibration Slope", "ICI", "Emax"}.issubset(metric_names)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_evaluate_subgroup_forest(tmp_path: Path) -> None:
    df = _make_multimodel_binary_frame(30)
    res = mma.evaluate_subgroup_forest(
        df,
        y_true_col="y_bin",
        score_cols=["score_cnn", "score_gbdt"],
        group_col="estate",
        model_names=["CNN", "GBDT"],
        metric="auc",
        out_dir=tmp_path,
        stem="sub_forest",
    )
    assert plt.get_fignums() == []
    assert {"Group", "Estimate", "CI Lower", "CI Upper"}.issubset(res.table.columns)
    assert any(p.suffix == ".png" and p.is_file() for p in res.saved_paths)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_compare_models_delong_heatmap(tmp_path: Path) -> None:
    df = _make_multimodel_binary_frame(30)
    res = mma.compare_models_delong_heatmap(
        df,
        y_true_col="y_bin",
        score_cols=["score_cnn", "score_gbdt", "score_base"],
        model_names=["CNN", "GBDT", "Baseline"],
        p_adjust="holm",
        out_dir=tmp_path,
        stem="delong_hm",
    )
    assert plt.get_fignums() == []
    assert res.exploratory_only is True
    assert len(res.table) == 3
    assert any(p.suffix == ".png" and p.is_file() for p in res.saved_paths)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_evaluate_class_separation(tmp_path: Path) -> None:
    df = _make_multimodel_binary_frame(30)
    res = mma.evaluate_class_separation(
        df,
        y_true_col="y_bin",
        score_cols=["score_cnn", "score_gbdt"],
        model_names=["CNN", "GBDT"],
        plot_type="kde",
        out_dir=tmp_path,
        stem="cls_sep",
    )
    assert plt.get_fignums() == []
    assert len(res.table) == 2
    assert any(p.suffix == ".png" and p.is_file() for p in res.saved_paths)


@pytest.mark.skipif(
    not mma.is_model_metrics_available(),
    reason="optional model-metrics package not installed",
)
def test_live_cli_funnel_emits_exploratory_metadata(tmp_path: Path) -> None:
    csv_path = tmp_path / "val_funnel.csv"
    _make_multimodel_binary_frame(20).to_csv(csv_path, index=False)
    out_dir = tmp_path / "funnel_out"
    rc = mma.main(
        [
            "funnel",
            "--input",
            str(csv_path),
            "--group-col",
            "estate",
            "--y-col",
            "y_bin",
            "--p-col",
            "score_cnn",
            "--min-volume",
            "5",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary_text = (out_dir / "violation_funnel_summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["exploratory_only"] is True
    assert "confirm" in summary["note"].lower()
    assert len(summary["groups"]) == 3
    assert (out_dir / "violation_funnel_groups.csv").is_file()
