"""Fast tests for the capstone report figures/tables builder.

Uses tiny synthetic stand-ins with the same schema as the real
``test_open_report.json`` / ``second_look_report.json`` /
``threshold_sensitivity_validation.json`` files -- never touches ``runs/``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from terraroute.report_figures import FIGURE_ORDER, build_report, main


def _family_h1(model_mae: float, baseline_mae: float, skill: float, n: int) -> dict:
    return {
        "model_mae": model_mae,
        "strongest_baseline_mae": baseline_mae,
        "skill": skill,
        "n_events": n,
    }


def _outcome(model_mae: float, baseline_mae: float, skill: float) -> dict:
    return {
        "model_mae": model_mae,
        "training_mean_baseline_mae": baseline_mae * 1.5,
        "mae_skill_score": 0.5,
        "mean_absolute_error_improvement": baseline_mae - model_mae,
        "improvement_interval": {"lower": 0.001, "upper": 0.002, "confidence_level": 0.95},
        "lookup_baseline_mae": baseline_mae,
        "strongest_baseline": "lookup",
        "strongest_baseline_mae": baseline_mae,
        "mae_skill_vs_strongest": skill,
        "improvement_interval_vs_strongest": {
            "lower": (baseline_mae - model_mae) * 0.8,
            "upper": (baseline_mae - model_mae) * 1.2,
            "confidence_level": 0.95,
        },
        "by_family": {
            "analytic_affine": _family_h1(model_mae * 0.9, baseline_mae * 0.9, -0.05, 30),
            "analytic_front": _family_h1(model_mae * 1.0, baseline_mae * 1.0, 0.03, 31),
            "analytic_pulse": _family_h1(model_mae * 1.1, baseline_mae * 1.3, 0.38, 32),
            "analytic_wave": _family_h1(model_mae * 1.2, baseline_mae * 1.6, 0.51, 33),
        },
    }


def _tierb_policy(
    mean_regret: float, violation: float, accuracy_v: float, conservation_v: float
) -> dict:
    block = {
        "n_configs": 10,
        "n_routed": 10,
        "n_abstained": 0,
        "coverage": 1.0,
        "mean_regret": mean_regret,
        "median_regret": mean_regret,
        "max_regret": mean_regret * 2,
        "zero_regret_rate": 1.0 - violation,
    }
    violations = {
        "n_configs": 10,
        "n_routed": 10,
        "n_abstained": 0,
        "coverage": 1.0,
        "violation_rate": violation,
        "accuracy_violation_rate": accuracy_v,
        "conservation_violation_rate": conservation_v,
        "oracle_pass_rate": 1.0,
        "avoidable_violation_rate": violation,
    }
    return {
        "unwired": {"regret": block, "violations": violations},
        "wired": {"regret": block, "violations": violations},
    }


def _make_test_open() -> dict:
    accuracy = _outcome(0.0053, 0.0084, 0.36)
    other_outcomes = {
        key: _outcome(0.0005, 0.0006, skill)
        for key, skill in (
            ("abs_bias", 0.14),
            ("conservation_defect_rel", -0.05),
            ("spectrum_deviation", 0.32),
        )
    }
    tierb_policies = {
        prod: {
            "always_conservative": _tierb_policy(0.03, 0.0, 0.0, 0.0),
            "always_bilinear": _tierb_policy(0.0, 1.0, 0.0, 1.0),
            "gam": _tierb_policy(0.004, 0.6, 0.0, 0.6),
            "gb": _tierb_policy(0.003, 0.8, 0.0, 0.8),
            "cnn": _tierb_policy(0.0, 1.0, 0.0, 1.0),
        }
        for prod in ("mrms", "imerg")
    }
    return {
        "frozen": {
            "h1_min_relative_mae_improvement": 0.10,
            "h4_min_common_coverage": 0.80,
            "h4_probability_threshold": 0.50,
        },
        "tier_a": {
            "n_test_events": 100,
            "h1_outcome_prediction": {"outcomes": {"accuracy_error": accuracy, **other_outcomes}},
            "h2": {
                "overall_interval_coverage": 0.945,
                "interval_coverage_event": 0.906,
                "by_family_interval_coverage": {
                    "analytic_affine": 1.0,
                    "analytic_front": 0.928,
                    "analytic_pulse": 1.0,
                    "analytic_wave": 0.847,
                },
                "by_family_interval_coverage_detail": {
                    "analytic_affine": {"interval_coverage_event": 1.0},
                    "analytic_front": {"interval_coverage_event": 0.871},
                    "analytic_pulse": {"interval_coverage_event": 1.0},
                    "analytic_wave": {"interval_coverage_event": 0.743},
                },
                "ece_joint_pass_probability": 0.02,
                "target_overall_coverage_band": [0.85, 0.95],
                "target_group_coverage_band": [0.80, 0.975],
                "target_ece_max": 0.05,
            },
            "routing": {
                "coverage": 0.63,
                "automatic_violation_rate": 0.149,
                "applicability_low_events": 37,
                "candidate_brier_raw": 0.083,
                "candidate_brier_calibrated": 0.079,
            },
            "verdicts": {
                "h2": {
                    "pass": False,
                    "ece": 0.02,
                    "brier_raw": 0.083,
                    "brier_calibrated": 0.079,
                    "by_group_coverage_pass": {
                        "analytic_affine": False,
                        "analytic_front": True,
                        "analytic_pulse": False,
                        "analytic_wave": False,
                    },
                }
            },
            "paired_single_best": {
                "baseline_violation_rate": 0.114,
                "mcnemar_exact_two_sided_p": 0.071,
            },
            "paired_deterministic_incumbent": {
                "baseline_violation_rate": 0.083,
                "mcnemar_exact_two_sided_p": 5.7e-6,
            },
        },
        "tier_b": {
            "mrms": {
                "n_test_configs": 28,
                "n_test_families": 7,
                "policies": tierb_policies["mrms"],
                "interval_coverage": {"gam": 1.0, "gb": 1.0, "cnn": 1.0},
                "interval_coverage_event": {"gam": 1.0, "gb": 1.0, "cnn": 1.0},
            },
            "imerg": {
                "n_test_configs": 25,
                "n_test_families": 7,
                "policies": tierb_policies["imerg"],
                "interval_coverage": {"gam": 0.920, "gb": 1.0, "cnn": 0.880},
                "interval_coverage_event": {"gam": 0.920, "gb": 1.0, "cnn": 0.880},
            },
        },
    }


def _make_second_look() -> dict:
    def family(skill: float, coverage: float, ece: float, passed: bool) -> dict:
        return {
            "h1_outcome_prediction": {"outcomes": {}},
            "h2": {"ece_joint_pass_probability": ece},
            "applicability_low_fraction": 1.0,
            "h3_pass": passed,
            "h3_conditions": {
                "skill_vs_strongest": skill,
                "skill_meets_min": skill >= 0.10,
                "interval_excludes_zero": True,
                "improvement_interval_vs_strongest": {
                    "lower": 0.001,
                    "upper": 0.002,
                    "confidence_level": 0.95,
                },
                "coverage": coverage,
                "coverage_within_band": 0.80 <= coverage <= 0.975,
                "coverage_band": [0.80, 0.975],
                "ece": ece,
                "ece_max": 0.05,
                "ece_within_max": ece <= 0.05,
            },
        }

    def rung(model_mae: float, skill: float) -> dict:
        return {
            "model_mae": model_mae,
            "improvement_interval_vs_strongest": {
                "lower": model_mae * 1.5,
                "upper": model_mae * 2.5,
                "confidence_level": 0.95,
            },
            "mae_skill_vs_strongest": skill,
            "h1_pass": True,
        }

    def tierb_h1(baseline_mae: float, n: int) -> dict:
        return {
            "outcome": "rmse",
            "n_test_configs": n,
            "config_block_bootstrap": True,
            "bootstrap_unit": "config_id",
            "family_clustered": False,
            "baseline_selection": (
                "lowest_validation_mae; selection not repeated within bootstrap"
            ),
            "validation_mae": {"training_mean": baseline_mae * 1.1, "lookup": baseline_mae * 1.3},
            "strongest_baseline_mae": baseline_mae,
            "rungs": {
                "gam": rung(baseline_mae * 0.2, 0.8),
                "gb": rung(baseline_mae * 0.18, 0.82),
                "cnn": rung(baseline_mae * 0.14, 0.86),
            },
        }

    return {
        "tier_a_h3_family_holdout": {
            "families": {
                "analytic_affine": family(0.16, 0.42, 0.61, False),
                "analytic_front": family(0.57, 0.94, 0.20, True),
                "analytic_pulse": family(0.63, 0.98, 0.10, False),
                "analytic_wave": family(0.11, 0.09, 0.68, False),
            }
        },
        "tier_b_h1": {
            "mrms": tierb_h1(0.12, 28),
            "imerg": tierb_h1(0.97, 25),
        },
    }


def _make_threshold() -> dict:
    return {
        "min_common_coverage": 0.80,
        "chosen_probability_threshold": 0.50,
        "chosen_coverage": 0.635,
        "chosen_below_min_coverage": True,
        "table": [
            {
                "probability_threshold": t,
                "coverage": max(0.4, 0.7 - t / 5),
                "automatic_violation_rate": max(0.01, 0.2 - t / 5),
                "n_events": 100,
            }
            for t in (0.50, 0.60, 0.70, 0.80, 0.90)
        ],
    }


def test_build_report_writes_seven_figures_and_tables(tmp_path: Path):
    out_dir = tmp_path / "figures"
    tables_path = tmp_path / "tables" / "results.md"

    captions = build_report(
        test_open=_make_test_open(),
        second_look=_make_second_look(),
        threshold=_make_threshold(),
        out_dir=out_dir,
        tables_path=tables_path,
    )

    assert set(captions) == set(FIGURE_ORDER)
    for fig_id in FIGURE_ORDER:
        assert isinstance(captions[fig_id], str) and captions[fig_id].strip()
        for ext in ("png", "pdf"):
            path = out_dir / f"{fig_id}.{ext}"
            assert path.is_file(), path
            assert path.stat().st_size > 0

    assert tables_path.is_file()
    text = tables_path.read_text()
    assert text.strip()
    for i in range(1, 11):
        assert f"Table {i}." in text
    for fig_id in FIGURE_ORDER:
        assert fig_id in text


def test_build_report_is_deterministic_across_two_runs(tmp_path: Path):
    kwargs = dict(
        test_open=_make_test_open(),
        second_look=_make_second_look(),
        threshold=_make_threshold(),
    )
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    build_report(out_dir=out1, tables_path=tmp_path / "t1.md", **kwargs)
    build_report(out_dir=out2, tables_path=tmp_path / "t2.md", **kwargs)

    assert (tmp_path / "t1.md").read_text() == (tmp_path / "t2.md").read_text()
    for fig_id in FIGURE_ORDER:
        # PNG bytes should match exactly for identical input (deterministic Agg rendering).
        assert (out1 / f"{fig_id}.png").read_bytes() == (out2 / f"{fig_id}.png").read_bytes()


def test_cli_script_entry_point_is_registered():
    import tomllib

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text())
    scripts = data["project"]["scripts"]
    assert (
        scripts["terraroute-report-figures"] == "terraroute.cli:terraroute_report_figures_main"
    )


def test_fig01_caption_flips_when_skill_below_bar(tmp_path: Path):
    """Regression test: caption verdict language (clears/does not clear the
    frozen H1 bar) must be derived from the actual pooled skill, not typed
    by hand -- flipping the input skill below the bar must flip the text.
    """
    below_bar = _make_test_open()
    accuracy = below_bar["tier_a"]["h1_outcome_prediction"]["outcomes"]["accuracy_error"]
    accuracy["mae_skill_vs_strongest"] = 0.05  # below the frozen 0.10 H1 bar

    below_captions = build_report(
        test_open=below_bar,
        second_look=_make_second_look(),
        threshold=_make_threshold(),
        out_dir=tmp_path / "below",
        tables_path=tmp_path / "below.md",
    )
    below_caption = below_captions["fig01_h1_skill_by_family"]
    assert "does not clear the frozen 0.10 bar" in below_caption

    above_captions = build_report(
        test_open=_make_test_open(),
        second_look=_make_second_look(),
        threshold=_make_threshold(),
        out_dir=tmp_path / "above",
        tables_path=tmp_path / "above.md",
    )
    above_caption = above_captions["fig01_h1_skill_by_family"]
    assert "clears the frozen 0.10 bar" in above_caption
    assert "does not clear" not in above_caption


def test_no_skill_interval_bound_exceeds_one(tmp_path: Path):
    """Regression test for the review finding: _skill_interval used to
    rescale an absolute-scale bootstrap CI by dividing it by the
    point-estimate baseline MAE, which produced skill-scale upper bounds
    above 1.0 whenever the CI upper bound approached the baseline MAE (this
    happens for real on the 2026-09-03 MRMS CNN rung). That function is
    gone; fig01/fig07 no longer draw or tabulate any interval on the skill
    scale, so the rescaled value can no longer appear anywhere in the
    output.
    """
    import terraroute.report_figures as rf

    assert not hasattr(rf, "_skill_interval")

    second_look = _make_second_look()
    mrms = second_look["tier_b_h1"]["mrms"]
    # Reproduce the real pathology: the absolute-scale CI upper bound is
    # close to (here, above) the point-estimate baseline MAE.
    mrms["strongest_baseline_mae"] = 0.1204
    interval = {"lower": 0.0791, "upper": 0.1325, "confidence_level": 0.95}
    mrms["rungs"]["cnn"]["improvement_interval_vs_strongest"] = interval

    bogus_upper = interval["upper"] / mrms["strongest_baseline_mae"]
    assert bogus_upper > 1.0  # sanity: this fixture does reproduce the pathology

    out_dir = tmp_path / "figures"
    tables_path = tmp_path / "tables.md"
    captions = build_report(
        test_open=_make_test_open(),
        second_look=second_look,
        threshold=_make_threshold(),
        out_dir=out_dir,
        tables_path=tables_path,
    )

    text = tables_path.read_text() + "\n".join(captions.values())
    assert f"{bogus_upper:.2f}" not in text
    assert f"{bogus_upper:.3f}" not in text


def test_main_with_explicit_paths_into_tmp_dir(tmp_path: Path):
    test_open_path = tmp_path / "test_open_report.json"
    second_look_path = tmp_path / "second_look_report.json"
    threshold_path = tmp_path / "threshold_sensitivity_validation.json"
    test_open_path.write_text(json.dumps(_make_test_open()))
    second_look_path.write_text(json.dumps(_make_second_look()))
    threshold_path.write_text(json.dumps(_make_threshold()))

    out_dir = tmp_path / "figures"
    tables_path = tmp_path / "tables" / "results.md"

    exit_code = main(
        [
            "--out-dir",
            str(out_dir),
            "--tables",
            str(tables_path),
            "--test-open",
            str(test_open_path),
            "--second-look",
            str(second_look_path),
            "--threshold",
            str(threshold_path),
        ]
    )

    assert exit_code == 0
    assert tables_path.is_file()
    for fig_id in FIGURE_ORDER:
        for ext in ("png", "pdf"):
            assert (out_dir / f"{fig_id}.{ext}").is_file()


def test_corrected_pass_report_builds_cleanly(tmp_path: Path):
    """A 'corrected-pass' report merges the test-open and second-look
    content into one JSON file (top-level tier_a_h3_family_holdout and
    tier_b_h1 keys alongside frozen/tier_a/tier_b), and Tier A h2 may carry
    event-level coverage keys beside the row-level ones. main() must accept
    the same path for both --test-open and --second-look in that case.
    """
    merged = copy.deepcopy(_make_test_open())
    second_look = _make_second_look()
    merged["tier_a_h3_family_holdout"] = second_look["tier_a_h3_family_holdout"]
    merged["tier_b_h1"] = second_look["tier_b_h1"]

    h2 = merged["tier_a"]["h2"]
    h2["overall_interval_coverage_event"] = h2["interval_coverage_event"]
    h2["by_family_interval_coverage_event"] = {
        fam: detail["interval_coverage_event"]
        for fam, detail in h2["by_family_interval_coverage_detail"].items()
    }

    merged_path = tmp_path / "corrected_pass_report.json"
    merged_path.write_text(json.dumps(merged))
    threshold_path = tmp_path / "threshold_sensitivity_validation.json"
    threshold_path.write_text(json.dumps(_make_threshold()))

    out_dir = tmp_path / "figures"
    tables_path = tmp_path / "tables.md"

    # Same path passed for both --test-open and --second-look, as a
    # corrected-pass report requires.
    exit_code = main(
        [
            "--out-dir",
            str(out_dir),
            "--tables",
            str(tables_path),
            "--test-open",
            str(merged_path),
            "--second-look",
            str(merged_path),
            "--threshold",
            str(threshold_path),
        ]
    )

    assert exit_code == 0
    assert tables_path.is_file()
    text = tables_path.read_text()
    assert "(event-level)" in text
    assert "FAIL full H2" in text
    assert "coverage 0.906" in text
    assert "configuration-level and exploratory" in text
    for fig_id in FIGURE_ORDER:
        for ext in ("png", "pdf"):
            assert (out_dir / f"{fig_id}.{ext}").is_file()
