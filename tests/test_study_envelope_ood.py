"""Unit tests for the Wave-1 3-part H4 pre-execution applicability envelope."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from terraroute.study import envelope as env_pkg
from terraroute.study.envelope import (
    MIN_CALIBRATION_FAMILIES,
    DeterministicVetoPolicy,
    EnsembleSpreadGate,
    MahalanobisOODModel,
    PreExecutionLeakageError,
    ThreePartApplicabilityEnvelope,
    assert_strictly_pre_execution,
    compute_epistemic_spread,
    evaluate_deterministic_vetoes,
)

HRRR_LCC_PROJ4 = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    "+R=6371229 +units=m +no_defs +nadgrids=@null"
)
UNSAFE_SPHERE_TOWGS84_PROJ4 = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    "+R=6371229 +towgs84=0,0,0 +units=m +no_defs"
)
MISSING_NADGRIDS_SPHERE_PROJ4 = (
    "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 "
    "+R=6371229 +units=m +no_defs"
)

NUMERIC_FEATURES = [
    "src_dy_km",
    "src_dx_km_collinear",
    "resolution_ratio",
    "mask_fraction",
    "gradient_p50",
    "gradient_p95",
    "variogram_range_km",
    "scale_src",
]


def _make_pre_exec_frame(
    rng: np.random.Generator,
    n_families: int,
    per_family: int = 2,
    *,
    prefix: str = "dev",
    mask_fraction_value: float = 0.0,
    src_crs: str = "EPSG:4326",
    dst_crs: str = "EPSG:4326",
    src_datum: str = "wgs84",
    dst_datum: str = "wgs84",
    datum_policy: str = "nadgrids_null",
    semantics: str = "smooth_intensive",
    method: str = "bilinear",
    uv_relative_to_grid: int = 0,
    vector_frame: str = "earth_relative",
    vector_rotated: bool = False,
) -> pd.DataFrame:
    n = n_families * per_family
    families = [f"{prefix}_fam_{f:03d}" for f in range(n_families) for _ in range(per_family)]
    configs = [f"{prefix}_cfg_{i:04d}" for i in range(n)]

    src_dy = rng.uniform(2.0, 12.0, size=n)
    # Construct an exact rho ~= 0.9997 near-collinear partner.
    noise_scale = float(np.std(src_dy)) * math.sqrt((1.0 / (0.9997**2)) - 1.0)
    src_dx_collinear = 0.82 * src_dy + rng.normal(0.0, 0.82 * noise_scale, size=n)

    return pd.DataFrame(
        {
            "config_id": configs,
            "family": families,
            "src_dy_km": src_dy,
            "src_dx_km_collinear": src_dx_collinear,
            "resolution_ratio": rng.choice([2.0, 4.0, 8.0], size=n),
            "mask_fraction": np.full(n, mask_fraction_value, dtype=float),
            "gradient_p50": rng.lognormal(mean=0.2, sigma=0.5, size=n),
            "gradient_p95": rng.lognormal(mean=1.2, sigma=0.6, size=n),
            "variogram_range_km": rng.lognormal(mean=3.0, sigma=0.4, size=n),
            "scale_src": rng.lognormal(mean=1.5, sigma=0.3, size=n),
            "src_crs": [src_crs] * n,
            "dst_crs": [dst_crs] * n,
            "src_datum": [src_datum] * n,
            "dst_datum": [dst_datum] * n,
            "datum_policy": [datum_policy] * n,
            "semantics": [semantics] * n,
            "method": [method] * n,
            "uv_relative_to_grid": [uv_relative_to_grid] * n,
            "vector_frame": [vector_frame] * n,
            "vector_rotated": [vector_rotated] * n,
        }
    )


def test_constant_mask_fraction_and_near_collinear_rho_09997_are_stable():
    rng = np.random.default_rng(42)
    train = _make_pre_exec_frame(rng, n_families=60, per_family=3, prefix="tr")
    calib = _make_pre_exec_frame(rng, n_families=35, per_family=2, prefix="cal")

    rho = float(np.corrcoef(train["src_dy_km"], train["src_dx_km_collinear"])[0, 1])
    assert 0.999 <= abs(rho) <= 1.0

    for transform in ("yeo-johnson", "log1p"):
        model = MahalanobisOODModel.fit(
            train,
            numeric_features=NUMERIC_FEATURES,
            categorical_features=("method", "semantics"),
            transform=transform,
            collinearity_threshold=0.995,
            coverage=0.95,
        ).calibrate(
            calib,
            family_ids=calib["family"],
            unit_ids=calib["config_id"],
            coverage=0.95,
            min_families=MIN_CALIBRATION_FAMILIES,
        )

        assert "mask_fraction" in model.screening.dropped_constant_features
        assert "mask_fraction" not in model.screening.retained_features
        assert "src_dx_km_collinear" in model.screening.dropped_collinear_features
        kept_partner, recorded_rho = model.screening.dropped_collinear_features[
            "src_dx_km_collinear"
        ]
        assert kept_partner == "src_dy_km"
        assert abs(recorded_rho) >= 0.995
        assert 0.0 <= model.shrinkage <= 1.0
        assert math.isfinite(model.lw_condition_number)
        assert model.lw_condition_number < 1e5
        assert math.isfinite(model.threshold)
        assert model.calibration_mode == "split_family"
        assert model.n_calibration_families == 35

        # Even if collinearity deduplication is disabled, Ledoit-Wolf stays finite & invertible.
        no_dedup = MahalanobisOODModel.fit(
            train,
            numeric_features=NUMERIC_FEATURES,
            collinearity_threshold=1.0,
            transform=transform,
        )
        assert math.isfinite(no_dedup.lw_condition_number)
        assert np.all(np.isfinite(no_dedup.distances(calib)))


def test_off_constant_mask_fraction_flags_out_of_envelope_while_constant_passes():
    rng = np.random.default_rng(7)
    train = _make_pre_exec_frame(rng, n_families=50, per_family=2, prefix="tr")
    calib = _make_pre_exec_frame(rng, n_families=32, per_family=2, prefix="cal")
    model = MahalanobisOODModel.fit(
        train, numeric_features=NUMERIC_FEATURES, coverage=0.95
    ).calibrate(calib, family_ids=calib["family"], unit_ids=calib["config_id"], coverage=0.95)

    inland = calib.iloc[[0]].copy()
    coastal = calib.iloc[[0]].copy()
    coastal["mask_fraction"] = 0.42

    s_inland = model.score(inland).iloc[0]
    s_coastal = model.score(coastal).iloc[0]
    assert s_inland["off_constant_features"] == 0
    assert s_coastal["off_constant_features"] == 1
    assert not s_coastal["in_envelope"]
    assert "off_constant_feature:mask_fraction" in s_coastal["ood_reasons"]


@pytest.mark.parametrize(
    "leaky_column",
    [
        "rmse",
        "nrmse",
        "residual",
        "residual_drift",
        "reference_field",
        "truth_value",
        "label_shift",
        "conservation_defect_rel",
        "y_true",
        "observed_error",
    ],
)
def test_score_fit_and_calibrate_refuse_all_reference_or_residual_inputs(leaky_column: str):
    rng = np.random.default_rng(11)
    train = _make_pre_exec_frame(rng, n_families=40, per_family=2, prefix="tr")
    calib = _make_pre_exec_frame(rng, n_families=32, per_family=2, prefix="cal")
    model = MahalanobisOODModel.fit(train, numeric_features=NUMERIC_FEATURES)

    # Leakage in fit()
    leaky_train = train.assign(**{leaky_column: 0.1})
    with pytest.raises(PreExecutionLeakageError):
        MahalanobisOODModel.fit(leaky_train, numeric_features=NUMERIC_FEATURES)

    # Leakage in calibrate()
    leaky_calib = calib.assign(**{leaky_column: 0.1})
    with pytest.raises(PreExecutionLeakageError):
        model.calibrate(leaky_calib, family_ids=leaky_calib["family"])

    # Leakage in score()
    leaky_cand = calib.iloc[:3].assign(**{leaky_column: 0.1})
    with pytest.raises(PreExecutionLeakageError):
        model.score(leaky_cand)

    # Leakage in unified 3-part envelope score()
    cal_ens = rng.normal(0.5, 0.05, size=(len(calib), 5))
    envelope = ThreePartApplicabilityEnvelope.fit_and_calibrate(
        train,
        calib,
        numeric_features=NUMERIC_FEATURES,
        calibration_family_ids=calib["family"],
        calibration_unit_ids=calib["config_id"],
        calibration_ensemble_predictions=cal_ens,
        alpha=0.10,
    )
    cand_ens = rng.normal(0.5, 0.05, size=(3, 5))
    with pytest.raises(PreExecutionLeakageError):
        envelope.score(leaky_cand, ensemble_predictions=cand_ens)


def test_deterministic_vetoes_crs_unrotated_vector_datum_and_quantity_operator():
    rng = np.random.default_rng(19)
    train = _make_pre_exec_frame(
        rng,
        n_families=40,
        per_family=2,
        src_crs=HRRR_LCC_PROJ4,
        dst_crs="EPSG:4326",
        src_datum="ncep_sphere",
        dst_datum="wgs84",
        datum_policy="nadgrids_null",
    )
    policy = DeterministicVetoPolicy.fit(train, categorical_features=("method",))

    # 1. Valid nominal row (same CRS, nadgrids=@null, not grid-relative) -> no veto.
    nominal = train.iloc[[0]].copy()
    vetoed, reasons = evaluate_deterministic_vetoes(nominal, policy)
    assert not vetoed[0]
    assert reasons[0] == ()

    # 2. Unseen CRS (Polar Stereo EPSG:3413 not in seen CRS) -> deterministic veto.
    unseen_crs = train.iloc[[0]].copy()
    unseen_crs["src_crs"] = "EPSG:3413"
    vetoed, reasons = evaluate_deterministic_vetoes(unseen_crs, policy)
    assert vetoed[0]
    assert "unseen_src_crs" in reasons[0]

    # 3. Unrotated GRIB2 uvRelativeToGrid = 1 vector field -> deterministic veto.
    unrot_snake = train.iloc[[0]].copy()
    unrot_snake["semantics"] = "vector"
    unrot_snake["uv_relative_to_grid"] = 1
    unrot_snake["vector_frame"] = "grid_relative"
    unrot_snake["vector_rotated"] = False
    vetoed, reasons = evaluate_deterministic_vetoes(unrot_snake, policy)
    assert vetoed[0]
    assert "unrotated_grid_relative_vector" in reasons[0]

    # CamelCase GRIB2 attribute uvRelativeToGrid = 1 also vetoed deterministically.
    unrot_camel = train.iloc[[0]].copy()
    unrot_camel["uvRelativeToGrid"] = 1
    unrot_camel["vector_rotated"] = False
    vetoed, reasons = evaluate_deterministic_vetoes(unrot_camel, policy)
    assert vetoed[0]
    assert "unrotated_grid_relative_vector" in reasons[0]

    # Properly rotated vector field passes Part 1.
    rotated_ok = train.iloc[[0]].copy()
    rotated_ok["semantics"] = "vector"
    rotated_ok["uv_relative_to_grid"] = 0
    rotated_ok["vector_frame"] = "earth_relative"
    rotated_ok["vector_rotated"] = True
    vetoed, reasons = evaluate_deterministic_vetoes(rotated_ok, policy)
    assert not vetoed[0]

    # 4. Spherical-to-WGS84 datum conflation (+towgs84 or missing +nadgrids=@null).
    bad_towgs = train.iloc[[0]].copy()
    bad_towgs["src_crs"] = UNSAFE_SPHERE_TOWGS84_PROJ4
    vetoed, reasons = evaluate_deterministic_vetoes(bad_towgs, policy)
    assert vetoed[0]
    assert "crs_datum_mismatch" in reasons[0]

    missing_null = train.iloc[[0]].copy()
    missing_null["src_crs"] = MISSING_NADGRIDS_SPHERE_PROJ4
    vetoed, reasons = evaluate_deterministic_vetoes(missing_null, policy)
    assert vetoed[0]
    assert "crs_datum_mismatch" in reasons[0]

    uncompensated_meta = train.iloc[[0]].copy()
    uncompensated_meta["datum_policy"] = "naive_geocentric"
    vetoed, reasons = evaluate_deterministic_vetoes(uncompensated_meta, policy)
    assert vetoed[0]
    assert "crs_datum_mismatch" in reasons[0]

    # 5. Forbidden quantity / operator pairings.
    bad_cat = train.iloc[[0]].copy()
    bad_cat["semantics"] = "categorical"
    bad_cat["method"] = "bilinear"
    vetoed, reasons = evaluate_deterministic_vetoes(bad_cat, policy)
    assert vetoed[0]
    assert "forbidden_quantity_operator" in reasons[0]

    bad_total = train.iloc[[0]].copy()
    bad_total["semantics"] = "cell_total"
    bad_total["method"] = "bilinear"
    vetoed, reasons = evaluate_deterministic_vetoes(bad_total, policy)
    assert vetoed[0]
    assert "forbidden_quantity_operator" in reasons[0]

    bad_frac = train.iloc[[0]].copy()
    bad_frac["semantics"] = "bounded_fraction"
    bad_frac["method"] = "bicubic"
    vetoed, reasons = evaluate_deterministic_vetoes(bad_frac, policy)
    assert vetoed[0]
    assert "forbidden_quantity_operator" in reasons[0]


def test_ensemble_spread_gate_enforces_k_ge_30_and_flags_high_epistemic_or_unresolved():
    rng = np.random.default_rng(123)
    # K = 20 < 30 must fail closed.
    small_fams = np.array([f"f{i:02d}" for i in range(20) for _ in range(2)])
    small_ens = rng.normal(1.0, 0.05, size=(len(small_fams), 5))
    with pytest.raises(ValueError, match="at least 30"):
        EnsembleSpreadGate.calibrate(
            family_ids=small_fams,
            ensemble_predictions=small_ens,
            coverage=0.95,
        )

    # K = 35 >= 30 calibrates finite thresholds.
    cal_fams = np.array([f"f{i:02d}" for i in range(35) for _ in range(2)])
    cal_units = np.array([f"u{i:03d}" for i in range(len(cal_fams))])
    cal_ens = rng.normal(1.0, 0.05, size=(len(cal_fams), 5))
    cal_unres = rng.uniform(0.02, 0.12, size=len(cal_fams))

    gate = EnsembleSpreadGate.calibrate(
        family_ids=cal_fams,
        unit_ids=cal_units,
        ensemble_predictions=cal_ens,
        unresolved_variance_ratio=cal_unres,
        coverage=0.95,
    )
    assert gate.n_calibration_families == 35
    assert math.isfinite(gate.spread_threshold)
    assert gate.unresolved_threshold is not None and math.isfinite(gate.unresolved_threshold)
    assert gate.certifiable_coverage == pytest.approx(35 / 36)

    # In-distribution test candidates should mostly pass; high spread / high unresolved should fail.
    id_ens = rng.normal(1.0, 0.05, size=(100, 5))
    id_unres = rng.uniform(0.02, 0.12, size=100)
    scored_id = gate.score(ensemble_predictions=id_ens, unresolved_variance_ratio=id_unres)
    assert scored_id["part3_in_envelope"].mean() >= 0.85

    ood_ens = rng.normal(1.0, 0.50, size=(20, 5))
    ood_unres = np.full(20, 0.05)
    scored_spread = gate.score(ensemble_predictions=ood_ens, unresolved_variance_ratio=ood_unres)
    assert scored_spread["spread_ood"].mean() >= 0.95
    assert all("epistemic_spread_exceeded" in r for r in scored_spread["part3_reasons"])

    hi_unres = np.full(20, 0.65)
    scored_unres = gate.score(
        ensemble_predictions=rng.normal(1.0, 0.03, size=(20, 5)),
        unresolved_variance_ratio=hi_unres,
    )
    assert scored_unres["unresolved_ood"].all()
    assert all("unresolved_variance_exceeded" in r for r in scored_unres["part3_reasons"])

    # Verify compute_epistemic_spread scale normalization helper.
    norm_spread = compute_epistemic_spread(id_ens[:5], scale_src=np.full(5, 2.0))
    raw_spread = compute_epistemic_spread(id_ens[:5])
    np.testing.assert_allclose(norm_spread, raw_spread / 2.0)


def test_three_part_envelope_unifies_all_three_gates_end_to_end():
    rng = np.random.default_rng(2026)
    train = _make_pre_exec_frame(rng, n_families=60, per_family=2, prefix="tr")
    calib = _make_pre_exec_frame(rng, n_families=35, per_family=2, prefix="cal")
    cal_ens = rng.normal(0.4, 0.04, size=(len(calib), 5))
    cal_unres = rng.uniform(0.05, 0.15, size=len(calib))

    envelope = ThreePartApplicabilityEnvelope.fit_and_calibrate(
        train,
        calib,
        numeric_features=NUMERIC_FEATURES,
        categorical_features=("method", "semantics"),
        calibration_family_ids=calib["family"],
        calibration_unit_ids=calib["config_id"],
        calibration_ensemble_predictions=cal_ens,
        calibration_unresolved_variance_ratio=cal_unres,
        alpha=0.10,
    )

    # Fresh in-distribution batch.
    nominal = _make_pre_exec_frame(rng, n_families=40, per_family=2, prefix="nom")
    nom_ens = rng.normal(0.4, 0.04, size=(len(nominal), 5))
    nom_unres = rng.uniform(0.05, 0.15, size=len(nominal))
    nom_scored = envelope.score(
        nominal, ensemble_predictions=nom_ens, unresolved_variance_ratio=nom_unres
    )
    assert nom_scored["in_envelope"].mean() >= 0.80
    assert set(nom_scored["envelope_status"]) <= {"in_envelope", "out_of_envelope"}

    # Construct 4 specific failure rows: (0) unseen CRS, (1) unrotated vector,
    # (2) extreme Mahalanobis shift, (3) high epistemic spread.
    probes = nominal.iloc[:4].copy().reset_index(drop=True)
    probes.loc[0, "src_crs"] = "EPSG:3857"
    probes.loc[1, "uv_relative_to_grid"] = 1
    probes.loc[1, "vector_frame"] = "grid_relative"
    probes.loc[2, "gradient_p95"] = 1e5
    probes.loc[2, "variogram_range_km"] = 5e4

    probe_ens = rng.normal(0.4, 0.04, size=(4, 5))
    probe_ens[3] = np.array([0.0, 1.5, 3.0, 4.5, 6.0])
    probe_unres = np.full(4, 0.08)

    scored = envelope.score(
        probes, ensemble_predictions=probe_ens, unresolved_variance_ratio=probe_unres
    )
    assert (~scored["in_envelope"]).all()
    assert (scored["envelope_status"] == "out_of_envelope").all()
    assert (scored["recommended_action"] == "validate_first").all()
    assert "unseen_src_crs" in scored.loc[0, "reasons"]
    assert "unrotated_grid_relative_vector" in scored.loc[1, "reasons"]
    assert "mahalanobis_ood" in scored.loc[2, "reasons"]
    assert "epistemic_spread_exceeded" in scored.loc[3, "reasons"]

    # Audit provenance dictionary is plain JSON-serializable and omits Energy OOD.
    payload = envelope.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    assert "energy" not in encoded.lower()
    assert not hasattr(env_pkg, "EnergyOOD")
    assert_strictly_pre_execution(probes)
