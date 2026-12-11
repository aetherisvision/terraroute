"""Tests for the optional ``eda-toolkit`` adapter and its scientific guardrails."""

from __future__ import annotations

import importlib
import types
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402

from terraroute import data_summary as ds  # noqa: E402
from terraroute.study import eda  # noqa: E402
from terraroute.study.eda_toolkit_adapter import (  # noqa: E402
    EdaToolkitUnavailable,
    correlation_with_significance,
    is_eda_toolkit_available,
    prepare_correlation_frame,
    routing_crosstab_report,
)

TERRAROUTE = Path(__file__).resolve().parents[1]
MRMS_SAMPLE = TERRAROUTE / "data" / "course_sample" / "tier_b" / "mrms"


def _sample_estate_df() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for fam_i in range(6):
        fam = f"fam-{fam_i}"
        for cfg_j in range(2):
            cid = f"cfg-{fam_i}-{cfg_j}"
            grad = 0.2 * (fam_i + 1) + 0.05 * cfg_j
            ratio = float(1 + (fam_i % 3))
            for method in ("nearest", "bilinear", "conservative"):
                rows.append(
                    {
                        "config_id": cid,
                        "family": fam,
                        "split": "train" if fam_i < 4 else "validation",
                        "method": method,
                        "src_dy_km": 10.0,  # deliberately constant
                        "src_dx_km": 8.0 + 0.1 * fam_i,
                        "dst_dy_km": 5.0,  # deliberately constant
                        "dst_dx_km": (8.0 + 0.1 * fam_i) / ratio,
                        "extent_ns_km": 100.0,  # deliberately constant
                        "extent_ew_km": 90.0 + 1.5 * fam_i,
                        "resolution_ratio": ratio,
                        "mask_fraction": 0.01 * cfg_j,
                        "gradient_p50": grad,
                        "gradient_p95": grad * 2.5,
                        "variogram_range_km": 20.0 + 2.0 * fam_i,
                        "zero_fraction": 0.1 + 0.02 * cfg_j,
                        "value_discreteness": 0.0,  # deliberately constant
                        "rmse": 0.02 + 0.01 * grad,
                    }
                )
    return pd.DataFrame(rows)


def test_prepare_refuses_calibration_and_test_splits() -> None:
    df = _sample_estate_df()
    bad_cal = df.copy()
    bad_cal.loc[bad_cal.index[0], "split"] = "calibration"
    with pytest.raises(ValueError, match="non-development split"):
        prepare_correlation_frame(bad_cal)

    bad_test = df.copy()
    bad_test.loc[bad_test.index[0], "split"] = "test"
    with pytest.raises(ValueError, match="non-development split"):
        prepare_correlation_frame(bad_test)


def test_prepare_deduplicates_config_and_aggregates_family_and_strips_constants() -> None:
    df = _sample_estate_df()
    with pytest.raises(ValueError, match="include_outcomes=True"):
        prepare_correlation_frame(df, cols=["gradient_p50", "rmse"])

    cfg_df, cfg_cols = prepare_correlation_frame(df, dedup_unit="config_id")
    # 12 configs x 3 methods = 36 rows before dedup; must collapse to 12 configs.
    assert len(cfg_df) == 12
    for const_col in ("src_dy_km", "dst_dy_km", "extent_ns_km", "value_discreteness"):
        assert const_col not in cfg_cols
    assert "mask_fraction" in cfg_cols and "zero_fraction" in cfg_cols

    # Averaged to family level, mask_fraction and zero_fraction become constant and are stripped.
    fam_df, fam_cols = prepare_correlation_frame(df, dedup_unit="family")
    assert len(fam_df) == 6
    assert "mask_fraction" not in fam_cols and "zero_fraction" not in fam_cols
    assert set(fam_cols) < set(cfg_cols)


def test_missing_package_raises_clear_unavailable_error(monkeypatch) -> None:
    orig_import = importlib.import_module

    def _raise_missing(name: str, package: str | None = None):
        if name == "eda_toolkit":
            raise ModuleNotFoundError(f"No module named {name!r}")
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _raise_missing)
    with pytest.raises(EdaToolkitUnavailable, match=r"terraroute\[eda\]"):
        correlation_with_significance(_sample_estate_df())


def test_correlation_with_significance_delegates_guardrailed_kwargs(
    monkeypatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    def _fake_flex_corr_matrix(**kwargs):
        captured.update(kwargs)
        cols = kwargs["cols"]
        corr = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
        pval = pd.DataFrame(np.ones((len(cols), len(cols))), index=cols, columns=cols)
        n_mat = pd.DataFrame(
            np.full((len(cols), len(cols)), len(kwargs["df"])), index=cols, columns=cols
        )
        if kwargs["save_plots"] and kwargs["image_path_png"] and kwargs["image_filename"]:
            out_file = Path(kwargs["image_path_png"]) / f"{kwargs['image_filename']}.png"
            out_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        return corr, pval, n_mat

    fake_mod = types.SimpleNamespace(flex_corr_matrix=_fake_flex_corr_matrix)
    orig_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: (
            fake_mod if name == "eda_toolkit" else orig_import(name, package)
        ),
    )

    # Without file paths: show_plot stays False and df is deduplicated to 12 configs.
    res = correlation_with_significance(_sample_estate_df())
    assert res.n_units == 12
    assert res.unit == "config_id"
    assert captured["corr_method"] == "spearman"
    assert captured["p_adjust"] == "fdr_bh"
    assert captured["show_significance"] is True
    assert captured["return_corr"] is True
    assert captured["return_sig"] is True
    assert captured["return_n"] is True
    assert captured["show_plot"] is False
    assert captured["label_names"]["gradient_p50"] == ds.plain("gradient_p50")

    # With save_png: switches to save_plots=True and tracks saved path.
    png_target = tmp_path / "plots" / "sig_matrix.png"
    saved_res = correlation_with_significance(_sample_estate_df(), save_png=png_target)
    assert captured["save_plots"] is True
    assert captured["show_plot"] is True
    assert captured["image_filename"] == "sig_matrix"
    assert saved_res.saved_paths == (png_target,)


@pytest.mark.skipif(not is_eda_toolkit_available(), reason="eda-toolkit extra not installed")
def test_live_eda_toolkit_matches_terraroute_spearman_on_course_sample(tmp_path: Path) -> None:
    estate_df = eda.load_estate([MRMS_SAMPLE])
    expected_corr = ds.spearman_matrix(estate_df.drop_duplicates("config_id"), eda.NUMERIC)
    n_unique_configs = int(estate_df["config_id"].nunique())

    png_out = tmp_path / "mrms_corr_sig.png"
    svg_out = tmp_path / "mrms_corr_sig.svg"
    res = correlation_with_significance(
        estate_df,
        dedup_unit="config_id",
        corr_method="spearman",
        p_adjust="fdr_bh",
        save_png=png_out,
        save_svg=svg_out,
    )

    assert res.n_units == n_unique_configs
    assert not plt.get_fignums()
    assert set(res.saved_paths) == {png_out, svg_out}
    assert png_out.read_bytes().startswith(b"\x89PNG")
    assert "<svg" in svg_out.read_text(encoding="utf-8")

    assert list(res.columns) == list(expected_corr.columns)
    assert np.all(res.sample_sizes.to_numpy() == n_unique_configs)

    # eda-toolkit zeroes |r| < 0.005 for clean heatmap display.
    expected_display = expected_corr.where(expected_corr.abs() >= 0.005, 0.0)
    assert np.allclose(res.corr.to_numpy(), expected_display.to_numpy(), atol=1e-6)

    # Verify FDR-adjusted p-values match or exceed unadjusted scipy Spearman p-values.
    pvals = res.pvalues.to_numpy()
    assert np.all(np.isfinite(pvals))
    assert np.all((pvals >= 0.0) & (pvals <= 1.0))
    assert np.allclose(pvals, pvals.T)

    dedup_vals = estate_df.drop_duplicates("config_id")[list(res.columns)].astype(float)
    _, raw_p = spearmanr(dedup_vals, axis=0)
    off_diag = ~np.eye(len(res.columns), dtype=bool)
    assert np.all(pvals[off_diag] + 1e-12 >= np.asarray(raw_p)[off_diag])

    # Family-level aggregation + crosstab smoke check.
    fam_res = correlation_with_significance(estate_df, dedup_unit="family")
    assert fam_res.n_units == int(estate_df["family"].nunique())

    tabs = routing_crosstab_report(
        estate_df,
        row_col="src_grid_kind",
        col_col="method",
        save_png=tmp_path / "mrms_crosstab.png",
    )
    assert "method" in tabs
    assert (tmp_path / "mrms_crosstab.png").read_bytes().startswith(b"\x89PNG")
    assert not plt.get_fignums()
