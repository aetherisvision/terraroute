"""Tests for Wave-1 confirmatory evaluation (H1/H2/H3/H4/H6a), ablations, and stratification."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from terraroute.study.confirmatory_wave1 import (
    ABLATION_BASELINES,
    ABLATION_LADDER,
    DEFAULT_FLAT_STD_EPS,
    INCONCLUSIVE,
    NOT_SUPPORTED,
    STRATUM_ACTIVE,
    STRATUM_DRY_FLAT,
    SUPPORTED,
    Study1ImmutabilityError,
    Wave1EstateInput,
    Wave1EvaluationConfig,
    classify_activity_stratum,
    evaluate_wave1_confirmatory,
    guard_study1_immutability,
    holm_bonferroni,
    paired_family_cluster_bootstrap,
    write_wave1_confirmatory_record,
)
from terraroute.study.envelope import ThreePartApplicabilityEnvelope
from terraroute.study.features.frame import LadderFrame
from terraroute.study.holdout_wave1 import load_frozen_wave1
from terraroute.study.preregistration import build_wave1_preregistration

METHODS = ("nearest", "bilinear", "bicubic", "conservative")


def _build_planted_estate(
    estate: str,
    *,
    n_families: int = 44,
    per_family: int = 4,
    n_dry_flat_families: int = 4,
    ood_fraction: float = 0.125,
    in_env_coverage: float = 0.99,
    ood_coverage: float = 0.25,
    selective_loss_rate: float = 0.04,
    cross_projection: bool = True,
    calibrated_beats_all: bool = True,
    seed: int = 0,
) -> Wave1EstateInput:
    """Build a deterministic planted Wave-1 estate with known truth properties."""
    rng = np.random.default_rng(seed)
    n_configs = n_families * per_family

    key_rows = []
    input_rows = []
    outcome_rows = []

    config_ids: list[str] = []
    config_families: list[str] = []
    coarse_stds: list[float] = []
    in_env_flags: list[bool] = []
    covered_flags: list[bool] = []
    loss_l0: list[float] = []
    exec_l0: list[bool] = []
    uncal_covered: list[bool] = []
    uncal_loss: list[float] = []
    uncal_exec: list[bool] = []

    routes: dict[str, list[str]] = {rung: [] for rung in ABLATION_LADDER}

    # Spread OOD configs across many families (last config of selected active families)
    # so whole-family bootstrap reflects event-level covariate shift with realistic power.
    n_ood_configs = int(round(n_configs * ood_fraction)) if ood_fraction > 0 else 0
    ood_fams = set(range(n_dry_flat_families, min(n_families, n_dry_flat_families + n_ood_configs)))

    ood_seen = 0
    in_seen = 0
    for f_idx in range(n_families):
        fam = f"{estate}_fam_{f_idx:03d}"
        is_dry = f_idx < n_dry_flat_families

        for c_sub in range(per_family):
            is_ood = (
                (f_idx in ood_fams) and (c_sub == per_family - 1) and (ood_seen < n_ood_configs)
            )
            cid = f"{estate}_cfg_{f_idx:03d}_{c_sub}"
            config_ids.append(cid)
            config_families.append(fam)
            coarse_stds.append(1e-9 if is_dry else float(rng.uniform(0.5, 4.0)))
            in_env_flags.append(not is_ood)

            # Determine per-method NRMSE so the ablation ladder shows a clean ordering.
            # On active configs, calibrated_terraroute picks the best method (conservative or
            # bicubic); baselines pick progressively worse methods.
            if is_dry:
                err_map = {
                    "nearest": 0.002,
                    "bilinear": 0.002,
                    "bicubic": 0.002,
                    "conservative": 0.002,
                }
            elif is_ood:
                err_map = {
                    "nearest": 0.65,
                    "bilinear": 0.50,
                    "bicubic": 0.42,
                    "conservative": 0.35,
                }
            else:
                err_map = {
                    "nearest": 0.30,
                    "bilinear": 0.22,
                    "bicubic": 0.16,
                    "conservative": 0.08,
                }

            if calibrated_beats_all:
                routes["fixed"].append("bilinear")
                routes["physics_rule"].append("nearest" if (f_idx % 2 == 0) else "bilinear")
                routes["geostatistical"].append("bicubic")
                routes["uncalibrated_ml"].append("bicubic" if (f_idx % 3 == 0) else "conservative")
                routes["calibrated_terraroute"].append("conservative")
            else:
                # Deliberately reverse calibrated_terraroute to be worse than baselines.
                routes["fixed"].append("conservative")
                routes["physics_rule"].append("conservative")
                routes["geostatistical"].append("conservative")
                routes["uncalibrated_ml"].append("conservative")
                routes["calibrated_terraroute"].append("nearest")

            # Deterministic coverage pattern honoring target rates.
            idx_global = f_idx * per_family + c_sub
            if is_ood:
                cov_ok = (ood_seen % 20) < int(round(ood_coverage * 20))
                ood_seen += 1
            else:
                cov_ok = (in_seen % 100) < int(round(in_env_coverage * 100))
                in_seen += 1
            covered_flags.append(cov_ok)

            # Uncalibrated ML under-covers and violates selective risk more often.
            uncal_covered.append((idx_global % 10) < 7)
            uncal_loss.append(1.0 if (idx_global % 4 == 0) else 0.0)
            uncal_exec.append(True)

            # Selective risk loss for calibrated TerraRoute.
            n_fail = max(0, int(round(selective_loss_rate * n_configs)))
            loss_l0.append(1.0 if idx_global < n_fail else 0.0)
            exec_l0.append(not is_ood)

            for method in METHODS:
                key_rows.append({"config_id": cid, "family": fam, "split": "test"})
                input_rows.append(
                    {
                        "method": method,
                        "semantics": "flux_extensive",
                        "src_crs": (
                            "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
                            "+R=6371229 +units=m +no_defs +nadgrids=@null"
                            if cross_projection
                            else "EPSG:4326"
                        ),
                        "dst_crs": "EPSG:4326",
                    }
                )
                outcome_rows.append(
                    {
                        "nrmse": err_map[method],
                        "rmse": err_map[method] * 2.0,
                        "conservation_defect_rel": 0.0 if method == "conservative" else 0.08,
                    }
                )

    frame = LadderFrame(
        keys=pd.DataFrame(key_rows),
        inputs=pd.DataFrame(input_rows),
        outcomes=pd.DataFrame(outcome_rows),
        splits=("test",),
    )
    cfg_index = pd.Index(config_ids, name="config_id")
    ablation_routings = {
        rung: pd.Series(routes[rung], index=cfg_index, name="method") for rung in ABLATION_LADDER
    }
    return Wave1EstateInput(
        estate=estate,
        rows=frame,
        ablation_routings=ablation_routings,
        calibrated_covered=pd.Series(covered_flags, index=cfg_index),
        selective_losses={
            "level_0": pd.Series(loss_l0, index=cfg_index),
            "level_1_vacuous": pd.Series(np.zeros(n_configs), index=cfg_index),
        },
        selective_executed={
            "level_0": pd.Series(exec_l0, index=cfg_index),
            "level_1_vacuous": pd.Series(np.zeros(n_configs, dtype=bool), index=cfg_index),
        },
        selective_margins={"level_0": 0.15, "level_1_vacuous": float("inf")},
        in_envelope=pd.Series(in_env_flags, index=cfg_index),
        coarse_std=pd.Series(coarse_stds, index=cfg_index),
        is_cross_projection=pd.Series(
            np.full(n_configs, cross_projection, dtype=bool), index=cfg_index
        ),
        ablation_coverage={
            "uncalibrated_ml": pd.Series(uncal_covered, index=cfg_index),
        },
        ablation_selective_loss={
            "uncalibrated_ml": pd.Series(uncal_loss, index=cfg_index),
            "calibrated_terraroute": pd.Series(loss_l0, index=cfg_index),
        },
        ablation_executed={
            "uncalibrated_ml": pd.Series(uncal_exec, index=cfg_index),
            "calibrated_terraroute": pd.Series(exec_l0, index=cfg_index),
        },
    )


def test_holm_bonferroni_exact_step_down_and_monotonicity():
    raw = {"H1": 0.002, "H2": 0.015, "H3": 0.012, "H4": 0.04, "H6a": 0.005}
    adj = holm_bonferroni(raw)
    # Sorted order: H1(0.002)*5=0.010, H6a(0.005)*4=0.020, H3(0.012)*3=0.036,
    # H2(0.015)*2=0.036 (max with prev 0.036), H4(0.04)*1=0.040.
    assert adj["H1"] == pytest.approx(0.010)
    assert adj["H6a"] == pytest.approx(0.020)
    assert adj["H3"] == pytest.approx(0.036)
    assert adj["H2"] == pytest.approx(0.036)
    assert adj["H4"] == pytest.approx(0.040)


def test_paired_family_cluster_bootstrap_matches_bruteforce_loop():
    rng = np.random.default_rng(7)
    families = np.array([f"f{i:02d}" for i in range(15) for _ in range(3)])
    a = rng.normal(0.35, 0.05, size=len(families))
    b = rng.normal(0.20, 0.05, size=len(families))

    res = paired_family_cluster_bootstrap(
        a, b, families, resamples=250, seed=99, bound=0.05, direction="greater"
    )

    # Brute-force reference loop with identical RNG seed.
    uniq = sorted(pd.unique(families).tolist())
    ref_rng = np.random.default_rng(99)
    draws = ref_rng.integers(0, len(uniq), size=(250, len(uniq)))
    diff = a - b
    by_fam = {f: diff[families == f] for f in uniq}
    ref_stars = np.array(
        [np.concatenate([by_fam[uniq[idx]] for idx in row]).mean() for row in draws]
    )
    expected_p = (1 + np.count_nonzero(ref_stars <= 0.05)) / 251

    assert res["estimate"] == pytest.approx(float(diff.mean()))
    assert res["p"] == pytest.approx(expected_p)
    assert res["n_families"] == 15
    assert res["n_configs"] == 45


def test_classify_activity_stratum_separates_dry_flat_from_active():
    stds = pd.Series([0.0, 5e-7, 1e-6, 0.85], index=["c0", "c1", "c2", "c3"])
    strata = classify_activity_stratum(stds, flat_std_eps=DEFAULT_FLAT_STD_EPS)
    assert strata.tolist() == [STRATUM_DRY_FLAT, STRATUM_DRY_FLAT, STRATUM_ACTIVE, STRATUM_ACTIVE]

    with pytest.raises(ValueError, match="non-negative"):
        classify_activity_stratum(pd.Series([-0.1], index=["bad"]))


def test_evaluate_wave1_confirmatory_supports_h1_h2_h3_h4_h6a_with_holm_and_ablations():
    estates = {
        "tier_a_v2": _build_planted_estate(
            "tier_a_v2", n_families=44, per_family=4, cross_projection=True, seed=1
        ),
        "hrrr": _build_planted_estate(
            "hrrr", n_families=40, per_family=4, cross_projection=True, seed=2
        ),
    }
    cfg = Wave1EvaluationConfig(
        familywise_alpha=0.05,
        min_families=30,
        bootstrap_resamples=400,
        bootstrap_seed=20261228,
    )
    out = evaluate_wave1_confirmatory(estates, cfg)

    assert out["holm"]["m"] == 5
    assert out["holm"]["hypotheses"] == ["H1", "H2", "H3", "H4", "H6a"]
    for h_id in ("H1", "H2", "H3", "H4", "H6a"):
        assert out[h_id]["label"] == SUPPORTED, f"{h_id} unexpected: {out[h_id]}"
        assert out[h_id]["adjusted_p"] <= 0.05

    # Verify locked 5-rung ablation ladder metrics and paired Holm-adjusted p-values.
    assert out["ablation_ladder"]["locked_rungs"] == list(ABLATION_LADDER)
    for estate_name in estates:
        ladder = out["ablation_ladder"]["per_estate"][estate_name]
        assert list(ladder["rungs"]) == list(ABLATION_LADDER)
        cal_err = ladder["rungs"]["calibrated_terraroute"]["mean_nrmse"]
        fixed_err = ladder["rungs"]["fixed"]["mean_nrmse"]
        phys_err = ladder["rungs"]["physics_rule"]["mean_nrmse"]
        geo_err = ladder["rungs"]["geostatistical"]["mean_nrmse"]
        assert cal_err < geo_err < fixed_err
        assert cal_err < phys_err
        # Calibrated TerraRoute beats uncalibrated ML on selective risk and coverage.
        assert (
            ladder["rungs"]["calibrated_terraroute"]["selective_risk_rate"]
            < ladder["rungs"]["uncalibrated_ml"]["selective_risk_rate"]
        )
        assert (
            ladder["rungs"]["calibrated_terraroute"]["empirical_coverage"]
            > ladder["rungs"]["uncalibrated_ml"]["empirical_coverage"]
        )
        for baseline in ABLATION_BASELINES:
            pair = ladder["paired_vs_calibrated"][baseline]
            assert pair["delta_error_baseline_minus_calibrated"] > 0.0
            assert pair["holm_adjusted_p"] <= 0.05

    # Verify active wet/frontal vs dry/flat stratification.
    strat = out["stratification"]
    assert strat["dry_flat_separated"] is True
    assert strat["pooled_config_counts"][STRATUM_ACTIVE] == (44 - 4) * 4 + (40 - 4) * 4
    assert strat["pooled_config_counts"][STRATUM_DRY_FLAT] == 4 * 4 + 4 * 4
    for estate_name in estates:
        active_block = strat["per_estate"][estate_name][STRATUM_ACTIVE]
        dry_block = strat["per_estate"][estate_name][STRATUM_DRY_FLAT]
        assert active_block["configs"] > 0
        assert dry_block["configs"] == 16
        # Active stratum shows real error reduction; dry/flat has flat zero-regret errors.
        assert (
            active_block["ablation_ladder"]["rungs"]["fixed"]["mean_nrmse"]
            > active_block["ablation_ladder"]["rungs"]["calibrated_terraroute"]["mean_nrmse"]
        )
        assert dry_block["ablation_ladder"]["rungs"]["fixed"]["mean_regret"] == pytest.approx(0.0)


def test_unfavourable_and_inconclusive_verdicts_follow_wave1_precedence():
    # Case 1: H1 and H3 unfavourable (calibrated worse than baselines; selective risk 0.25 > 0.15).
    bad = {
        "mrms": _build_planted_estate(
            "mrms",
            n_families=32,
            calibrated_beats_all=False,
            selective_loss_rate=0.25,
            in_env_coverage=0.96,
            ood_coverage=1.0,  # no OOD selectivity (OOD covers even better than in-envelope)
            cross_projection=True,
            seed=10,
        )
    }
    cfg = Wave1EvaluationConfig(min_families=30, bootstrap_resamples=200, bootstrap_seed=1)
    out_bad = evaluate_wave1_confirmatory(bad, cfg)
    assert out_bad["H1"]["label"] == NOT_SUPPORTED
    assert out_bad["H3"]["label"] == NOT_SUPPORTED
    assert out_bad["H4"]["label"] == NOT_SUPPORTED
    assert out_bad["H6a"]["label"] == NOT_SUPPORTED
    assert out_bad["H2"]["label"] == SUPPORTED

    # Case 2: Too few families (< 30) and zero OOD configs -> inconclusive with p = 1.0.
    small = {
        "mrms": _build_planted_estate(
            "mrms",
            n_families=12,
            n_dry_flat_families=0,
            ood_fraction=0.0,
            cross_projection=False,
            seed=11,
        )
    }
    out_small = evaluate_wave1_confirmatory(small, cfg)
    for h_id in ("H1", "H2", "H3", "H4", "H6a"):
        assert out_small[h_id]["label"] == INCONCLUSIVE
        assert out_small[h_id]["p"] == 1.0
        assert out_small[h_id]["p_is_one_because"]
    # Empty dry_flat stratum handled cleanly without NaN.
    assert out_small["stratification"]["per_estate"]["mrms"][STRATUM_DRY_FLAT]["configs"] == 0
    assert (
        out_small["stratification"]["per_estate"]["mrms"][STRATUM_DRY_FLAT]["h2_coverage"] is None
    )


def test_study1_immutability_guard_and_canonical_record_writer(tmp_path: Path):
    for forbidden in (
        Path("data/holdout/holdout-manifest.json"),
        Path("data/confirmatory/confirmatory-record.json"),
        tmp_path / "data" / "holdout" / "anything.json",
        tmp_path / "data" / "confirmatory" / "wave1.json",
    ):
        with pytest.raises(Study1ImmutabilityError):
            guard_study1_immutability(forbidden)
        with pytest.raises(Study1ImmutabilityError):
            write_wave1_confirmatory_record({"ok": True}, forbidden)

    safe_out = tmp_path / "runs" / "wave1_confirmatory" / "record.json"
    written = write_wave1_confirmatory_record({"schema_version": "test", "b": 1, "a": 2}, safe_out)
    assert written == safe_out
    sidecar = safe_out.with_name("record.json.sha256")
    assert sidecar.is_file()
    digest = hashlib.sha256(safe_out.read_bytes()).hexdigest()
    assert sidecar.read_text(encoding="utf-8") == f"{digest}  record.json\n"
    assert json.loads(safe_out.read_text(encoding="utf-8")) == {
        "a": 2,
        "b": 1,
        "schema_version": "test",
    }

    # Refuse overwriting existing record.
    with pytest.raises(FileExistsError):
        write_wave1_confirmatory_record({"schema_version": "test"}, safe_out)


def test_wave1_config_from_preregistration_and_envelope_integration():
    repo_root = Path(__file__).resolve().parents[1]
    holdout_sha = load_frozen_wave1(repo_root / "data" / "holdout").sha256()
    dummy_sha = "a" * 64
    doc = build_wave1_preregistration(
        {
            "prepared": date(2026, 12, 28),
            "signed_by": ["Aetheris Vision"],
            "validation_gate": {
                "stage": "E4b",
                "validation_status": "completed",
                "validation_completed_on": date(2026, 12, 28),
                "validation_summary_sha256": dummy_sha,
                "calibration_started": False,
            },
            "holdout_wave1_sha256": holdout_sha,
            "estates": [
                {
                    "estate": "tier_a_v2",
                    "sha256": dummy_sha,
                    "validation_scale": 1.0,
                    "validation_scale_name": "pre_exec_source_std",
                    "n_calibration_families": 32,
                }
            ],
            "hypotheses": [
                {
                    "id": h,
                    "statistic": f"stat_{h}",
                    "comparison": f"comp_{h}",
                    "pass_rule": f"pass_{h}",
                    "opportunity_check": "both strata non-empty" if h == "H4" else None,
                }
                for h in ("H1", "H2", "H3", "H4", "H6a")
            ],
            "alpha": 0.10,
            "coverage_levels": [0.90],
            "metrics": {"nrmse": 1e-8},
            "tolerances": [
                {
                    "estate": "tier_a_v2",
                    "outcome": "nrmse",
                    "scale_normalized": True,
                    "normalization_basis": "pre_exec_source_std",
                    "levels": [0.05, 0.10],
                    "semantics": [],
                }
            ],
            "scores": {
                "primary": "cqr",
                "secondary": "locally_weighted",
                "comparison": "cqr",
                "family_statement": "hierarchical family conformal",
                "per_estate": [
                    {
                        "estate": "tier_a_v2",
                        "chosen": "cqr",
                        "event_unit": "config_id",
                        "family_unit": "family",
                    }
                ],
            },
            "decision": {
                "margin_grid": [0.0, 0.1, 0.25],
                "loss": "selective_tolerance_break",
                "cost_order": ["nearest", "bilinear", "bicubic", "conservative"],
            },
            "ladder": {
                "baselines": {"tier_a_v2": "fixed_bilinear"},
                "rungs": [
                    {
                        "name": "calibrated_terraroute",
                        "module": "terraroute.study.baselines.gradient_boosting",
                        "settings": {},
                        "seeds": [0],
                        "estates": ["tier_a_v2"],
                        "saved": [
                            {
                                "estate": "tier_a_v2",
                                "seed": 0,
                                "file": "gb_seed0.pkl",
                                "sha256": dummy_sha,
                                "validation_predictions_sha256": dummy_sha,
                            }
                        ],
                        "seed_aggregate": "single",
                    }
                ],
                "upper_quantile": {
                    "name": "cqr_upper",
                    "module": "terraroute.study.calibration.upper_quantile",
                    "settings": {},
                    "seeds": [0],
                    "estates": ["tier_a_v2"],
                    "saved": [],
                    "seed_aggregate": "single",
                },
            },
            "split": {
                "salt": "terraroute-ladder-split-v1",
                "fractions": {"train": 0.60, "validation": 0.20, "calibration": 0.20},
            },
            "analysis": {
                "order": "holm",
                "bootstrap_unit": "family",
                "bootstrap_resamples": 300,
                "bootstrap_seed": 20261228,
            },
            "envelope": {
                "in_analysis": True,
                "method": "ledoit_wolf_mahalanobis_plus_ensemble_spread",
                "deterministic_vetoes": ["crs_datum_mismatch", "unrotated_grid_relative_vector"],
                "model_pin": {
                    "estate": "tier_a_v2",
                    "seed": 0,
                    "file": "h4_envelope.json",
                    "sha256": dummy_sha,
                    "validation_predictions_sha256": dummy_sha,
                },
                "statement": "3-part pre-execution H4 envelope",
            },
            "confirmatory_tests": {
                "familywise_alpha": 0.05,
                "sided": "one-sided",
                "holm_family": ["H1", "H2", "H3", "H4", "H6a"],
                "coverage_margin": 0.05,
                "risk_margin": 0.05,
                "selective_risk_delta": 0.05,
                "min_families": 30,
                "min_execution_share": 0.05,
                "h1_min_effect": 0.0,
                "h2_unit": "family",
                "h3_levels": "every_non_vacuous",
                "h1_rungs": {"tier_a_v2": "calibrated_terraroute"},
            },
        }
    )
    cfg = Wave1EvaluationConfig.from_preregistration(doc)
    assert cfg.h2_bound == 0.85
    assert cfg.h3_bound == 0.15
    assert cfg.familywise_alpha == 0.05
    assert cfg.bootstrap_resamples == 300

    # Wire real ThreePartApplicabilityEnvelope verdicts directly into Wave1EstateInput.
    rng = np.random.default_rng(55)
    tr_df = pd.DataFrame(
        {
            "config_id": [f"tr_{i}" for i in range(100)],
            "family": [f"tf_{i // 2}" for i in range(100)],
            "src_dy_km": rng.uniform(2.0, 8.0, 100),
            "gradient_p95": rng.lognormal(0.5, 0.3, 100),
            "mask_fraction": np.zeros(100),
            "src_crs": ["EPSG:4326"] * 100,
            "dst_crs": ["EPSG:4326"] * 100,
        }
    )
    cal_df = pd.DataFrame(
        {
            "config_id": [f"cal_{i}" for i in range(64)],
            "family": [f"cf_{i // 2}" for i in range(64)],
            "src_dy_km": rng.uniform(2.0, 8.0, 64),
            "gradient_p95": rng.lognormal(0.5, 0.3, 64),
            "mask_fraction": np.zeros(64),
            "src_crs": ["EPSG:4326"] * 64,
            "dst_crs": ["EPSG:4326"] * 64,
        }
    )
    env = ThreePartApplicabilityEnvelope.fit_and_calibrate(
        tr_df,
        cal_df,
        numeric_features=("src_dy_km", "gradient_p95", "mask_fraction"),
        calibration_family_ids=cal_df["family"],
        calibration_unit_ids=cal_df["config_id"],
        calibration_ensemble_predictions=rng.normal(0.1, 0.01, (64, 4)),
        alpha=0.10,
    )

    planted = _build_planted_estate("tier_a_v2", n_families=44, per_family=4, seed=77)
    cfgs = list(planted.in_envelope.index)
    is_shifted = (~planted.in_envelope).to_numpy()
    test_pre = pd.DataFrame(
        {
            "config_id": cfgs,
            "src_dy_km": np.where(is_shifted, 80.0, rng.uniform(2.0, 8.0, len(cfgs))),
            "gradient_p95": np.where(is_shifted, 500.0, rng.lognormal(0.5, 0.3, len(cfgs))),
            "mask_fraction": np.zeros(len(cfgs)),
            "src_crs": ["EPSG:4326"] * len(cfgs),
            "dst_crs": ["EPSG:4326"] * len(cfgs),
        }
    )
    test_ens = np.where(
        is_shifted[:, None],
        rng.normal(0.1, 0.5, (len(cfgs), 4)),
        rng.normal(0.1, 0.01, (len(cfgs), 4)),
    )
    scored_env = env.score(test_pre, ensemble_predictions=test_ens)
    wired = Wave1EstateInput(
        estate=planted.estate,
        rows=planted.rows,
        ablation_routings=planted.ablation_routings,
        calibrated_covered=planted.calibrated_covered,
        selective_losses=planted.selective_losses,
        selective_executed=planted.selective_executed,
        selective_margins=planted.selective_margins,
        in_envelope=pd.Series(
            scored_env["in_envelope"].to_numpy(), index=planted.in_envelope.index
        ),
        coarse_std=planted.coarse_std,
        is_cross_projection=planted.is_cross_projection,
        ablation_coverage=planted.ablation_coverage,
        ablation_selective_loss=planted.ablation_selective_loss,
        ablation_executed=planted.ablation_executed,
    )
    report = evaluate_wave1_confirmatory({"tier_a_v2": wired}, cfg)
    assert report["H4"]["label"] == SUPPORTED
