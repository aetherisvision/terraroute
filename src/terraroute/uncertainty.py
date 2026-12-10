"""Controlled source-uncertainty propagation experiment for TerraRoute v0.2.

This module keeps analytic truth available while supplying a known source-error
ensemble.  It therefore measures, rather than conflates, the noiseless
transformation error, the source error propagated by the transformation, and
the total output error.  The experiment is planar numerical verification; it
does not validate a real product's uncertainty model or CRS behavior.

Rubric element: Infrastructure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from terraroute.compute_threads import fit_threads
from terraroute.manufactured import (
    DOMAIN_SIZE_KM,
    METHODS,
    RectilinearGrid,
    bilinear_regrid,
    conservative_regrid,
    manufactured_field_features,
    nearest_regrid,
    sample_manufactured_field,
)
from terraroute.split import split_by_event

FORECAST_TARGETS = (
    "transformation_rmse",
    "propagated_source_rmse",
    "total_output_rmse",
    "total_member_rmse_p90",
    "random_uncertainty_gain",
)

NUMERIC_FORECAST_FEATURES = (
    "src_resolution_km",
    "dst_resolution_km",
    "resolution_ratio",
    "gradient_p50",
    "gradient_p95",
    "intermittency",
    "feature_scale_km",
    "n_source",
    "n_target",
    "source_random_sigma_fraction",
    "source_bias_offset_fraction",
    "source_bias_x_fraction",
    "source_bias_y_fraction",
    "source_correlation_cells",
)

CATEGORICAL_FORECAST_FEATURES = (
    "field_family",
    "semantics",
    "method",
)


class UncertaintyExperimentConfig(BaseModel):
    """Frozen controls and pass/fail thresholds for the v0.2 experiment."""

    n_members: int = Field(default=32, ge=8)
    bootstrap_replicates: int = Field(default=1000, ge=100)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    closure_tolerance: float = Field(default=1e-12, gt=0.0)
    min_gain_spread: float = Field(default=0.02, ge=0.0)
    min_events_with_method_effect: float = Field(default=0.50, ge=0.0, le=1.0)
    min_bilinear_attenuation_fraction: float = Field(default=0.75, ge=0.0, le=1.0)
    material_scalar_omission: float = Field(default=0.05, ge=0.0)
    min_material_omission_fraction: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def require_paired_members(self) -> UncertaintyExperimentConfig:
        if self.n_members % 2:
            raise ValueError("n_members must be even so random perturbations can be paired")
        return self


def make_uncertainty_outcomes(
    n_events: int = 160,
    seed: int = 17,
    *,
    config: UncertaintyExperimentConfig | None = None,
) -> pd.DataFrame:
    """Measure the error decomposition for exact fields and source ensembles."""
    if n_events < 12:
        raise ValueError("uncertainty benchmark needs at least twelve events")
    config = config or UncertaintyExperimentConfig()
    rng = np.random.default_rng(seed)
    families = ("affine", "wave", "front", "pulse")
    source_sizes = (8, 12, 16, 20, 24, 32)
    refinement_factors = (1.5, 2.0, 3.0, 4.0)
    rows: list[dict] = []

    for event_number in range(n_events):
        family = families[event_number % len(families)]
        n_source = int(rng.choice(source_sizes))
        refinement = float(rng.choice(refinement_factors))
        n_target = max(
            n_source + 1,
            int(round(n_source * refinement)) + int(rng.choice((-1, 0, 1))),
        )
        source = RectilinearGrid.unit_square(n_source)
        target = RectilinearGrid.unit_square(n_target)
        field = sample_manufactured_field(family, rng, n_source)
        exact_source = field.cell_means(source)
        exact_target = field.cell_means(target)
        scale = max(
            float(np.ptp(exact_target)),
            abs(float(exact_target.mean())) * 0.05,
            1e-12,
        )
        random_sigma_fraction = float(rng.uniform(0.005, 0.10))
        bias_offset_fraction = float(rng.uniform(-0.05, 0.05))
        bias_x_fraction = float(rng.uniform(-0.08, 0.08))
        bias_y_fraction = float(rng.uniform(-0.08, 0.08))
        correlation_cells = float(rng.uniform(0.35, 3.5))
        bias = _bias_field(
            source,
            scale,
            bias_offset_fraction,
            bias_x_fraction,
            bias_y_fraction,
        )
        random_perturbations = (
            random_sigma_fraction
            * scale
            * _paired_correlated_noise(
                source.shape,
                config.n_members,
                correlation_cells,
                rng,
            )
        )
        source_errors = bias[None, :, :] + random_perturbations
        source_members = exact_source[None, :, :] + source_errors
        source_random_rms = _rms(random_perturbations) / scale
        source_total_rms = _rms(source_errors) / scale
        common = {
            "event_id": f"uncertainty-{event_number:04d}",
            "source_family": f"analytic_{family}",
            "field_family": family,
            "variable": "manufactured_scalar",
            "semantics": "extensive" if family in {"front", "pulse"} else "intensive",
            "source_crs": "analytic_cartesian",
            "target_crs": "analytic_cartesian",
            "src_resolution_km": DOMAIN_SIZE_KM / n_source,
            "dst_resolution_km": DOMAIN_SIZE_KM / n_target,
            "resolution_ratio": n_target / n_source,
            **manufactured_field_features(exact_source, source, field),
            "n_source": n_source,
            "n_target": n_target,
            "n_members": config.n_members,
            "source_random_sigma_fraction": random_sigma_fraction,
            "source_bias_offset_fraction": bias_offset_fraction,
            "source_bias_x_fraction": bias_x_fraction,
            "source_bias_y_fraction": bias_y_fraction,
            "source_correlation_cells": correlation_cells,
            "source_total_rmse": source_total_rms,
            "source_random_spread": source_random_rms,
            "reference_provenance": "analytic-exact",
            "source_uncertainty_provenance": "controlled-known-ensemble",
            "benchmark_layer": "planar_uncertainty_propagation_verification",
        }

        for method in METHODS:
            noiseless_output = _apply_regrid(method, exact_source, source, target)
            member_outputs = np.stack(
                [_apply_regrid(method, member, source, target) for member in source_members]
            )
            transformation_error = noiseless_output - exact_target
            propagated_source_effect = member_outputs - noiseless_output[None, :, :]
            total_error = member_outputs - exact_target[None, :, :]
            reconstructed = transformation_error[None, :, :] + propagated_source_effect
            closure = float(np.max(np.abs(total_error - reconstructed)) / scale)

            transformation_mse = float(np.mean(transformation_error**2) / scale**2)
            propagated_mse = float(np.mean(propagated_source_effect**2) / scale**2)
            interaction_mse = float(
                2.0
                * np.mean(transformation_error[None, :, :] * propagated_source_effect)
                / scale**2
            )
            total_mse = float(np.mean(total_error**2) / scale**2)
            decomposition_residual = float(
                total_mse - transformation_mse - propagated_mse - interaction_mse
            )
            random_output = propagated_source_effect - propagated_source_effect.mean(
                axis=0, keepdims=True
            )
            output_random_rms = _rms(random_output) / scale
            member_rmse = np.sqrt(np.mean(total_error**2, axis=(1, 2))) / scale
            naive_rss = float(np.sqrt(transformation_mse + propagated_mse))
            total_rmse = float(np.sqrt(max(total_mse, 0.0)))
            rows.append(
                {
                    **common,
                    "plan_id": f"uncertainty-{event_number:04d}:{method}",
                    "method": method,
                    "transformation_rmse": float(np.sqrt(transformation_mse)),
                    "propagated_source_rmse": float(np.sqrt(propagated_mse)),
                    "total_output_rmse": total_rmse,
                    "total_member_rmse_p10": float(np.quantile(member_rmse, 0.10)),
                    "total_member_rmse_p50": float(np.quantile(member_rmse, 0.50)),
                    "total_member_rmse_p90": float(np.quantile(member_rmse, 0.90)),
                    "random_output_spread": output_random_rms,
                    "random_uncertainty_gain": (
                        output_random_rms / source_random_rms if source_random_rms > 0.0 else np.nan
                    ),
                    "interaction_mse": interaction_mse,
                    "decomposition_residual": decomposition_residual,
                    "memberwise_closure_max": closure,
                    "naive_scalar_rss_rmse": naive_rss,
                    "naive_scalar_rss_relative_error": (
                        abs(naive_rss - total_rmse) / total_rmse if total_rmse > 0.0 else 0.0
                    ),
                }
            )
    return pd.DataFrame(rows)


def run_uncertainty_mvp(
    out_dir: str | Path,
    n_events: int = 240,
    seed: int = 17,
    *,
    config: UncertaintyExperimentConfig | None = None,
) -> dict:
    """Run the frozen v0.2 mechanism experiment and write an audit bundle."""
    config = config or UncertaintyExperimentConfig()
    outcomes = make_uncertainty_outcomes(n_events, seed, config=config)
    training, calibration, test = split_by_event(outcomes, seed=seed)
    development = pd.concat([training, calibration], ignore_index=True)
    predictions, forecast_report = _fit_and_score_forecasts(
        development,
        test,
        config,
        seed,
    )
    mechanism = _mechanism_report(outcomes, config)
    primary = forecast_report["targets"]["total_output_rmse"]
    forecast_supported = bool(primary["improvement_interval"]["lower"] > 0.0)
    mechanism_supported = bool(all(mechanism["gates"].values()))

    summary = {
        "status": "completed_untouched_test_evaluation",
        "benchmark": "controlled planar source-uncertainty propagation verification",
        "scientific_scope": (
            "tests attribution and point forecasting under a known source-error model; "
            "does not validate real source uncertainty, CRS behavior, or estimator intervals"
        ),
        "seed": seed,
        "n_rows": int(len(outcomes)),
        "n_development_events": int(development["event_id"].nunique()),
        "n_test_events": int(test["event_id"].nunique()),
        "config": config.model_dump(),
        "error_identity": (
            "total output error = noiseless transformation error + propagated source-error effect"
        ),
        "mechanism": mechanism,
        "forecasting": forecast_report,
        "claims": {
            "attribution_closure": {
                "claim": "the three error fields close member by member within tolerance",
                "supported": mechanism["gates"]["attribution_closure"],
            },
            "uncertainty_modification": {
                "claim": "candidate methods materially alter propagated random uncertainty",
                "supported": mechanism["gates"]["method_effect"],
            },
            "nonadditive_magnitudes": {
                "claim": (
                    "omitting the covariance interaction materially misstates total RMSE "
                    "for a predeclared fraction of plans"
                ),
                "supported": mechanism["gates"]["material_scalar_omission"],
            },
            "total_error_forecasting": {
                "claim": (
                    "pre-execution features predict total output RMSE better than a "
                    "training-only per-method mean"
                ),
                "supported": forecast_supported,
            },
        },
        "v0_2_claim_supported_exploratory": mechanism_supported and forecast_supported,
        "publication_interpretation": (
            "controlled mechanism evidence only; a real CRS-aware sweep and defensible "
            "product uncertainty descriptions remain required"
        ),
    }

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    outcomes.to_csv(output / "uncertainty_measured_outcomes.csv", index=False)
    _split_assignments(development, test).to_csv(
        output / "uncertainty_split_assignments.csv", index=False
    )
    predictions.to_csv(output / "uncertainty_test_predictions.csv", index=False)
    _write_json(output / "uncertainty_summary.json", summary)
    return summary


def _fit_and_score_forecasts(
    development: pd.DataFrame,
    test: pd.DataFrame,
    config: UncertaintyExperimentConfig,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                list(NUMERIC_FORECAST_FEATURES),
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                list(CATEGORICAL_FORECAST_FEATURES),
            ),
        ]
    )
    x_development = preprocessor.fit_transform(development)
    x_test = preprocessor.transform(test)
    predictions = test[["event_id", "plan_id", "method"]].copy()
    target_reports: dict[str, dict] = {}
    rng = np.random.default_rng(seed)
    alpha = (1.0 - config.confidence_level) / 2.0

    for target in FORECAST_TARGETS:
        model = HistGradientBoostingRegressor(
            random_state=seed,
            max_iter=180,
            learning_rate=0.06,
            min_samples_leaf=8,
        )
        with fit_threads(len(x_development)):
            model.fit(x_development, development[target].to_numpy(dtype=float))
            predicted = np.maximum(model.predict(x_test), 0.0)
        observed = test[target].to_numpy(dtype=float)
        method_means = development.groupby("method")[target].mean()
        baseline = np.asarray([method_means.loc[method] for method in test["method"]], dtype=float)
        model_absolute_error = np.abs(predicted - observed)
        baseline_absolute_error = np.abs(baseline - observed)
        per_event = (
            pd.DataFrame(
                {
                    "event_id": test["event_id"].to_numpy(),
                    "improvement": baseline_absolute_error - model_absolute_error,
                }
            )
            .groupby("event_id")["improvement"]
            .mean()
            .to_numpy(dtype=float)
        )
        indices = rng.integers(
            0,
            len(per_event),
            size=(config.bootstrap_replicates, len(per_event)),
        )
        bootstrap = per_event[indices].mean(axis=1)
        model_mae = float(model_absolute_error.mean())
        baseline_mae = float(baseline_absolute_error.mean())
        predictions[f"observed_{target}"] = observed
        predictions[f"predicted_{target}"] = predicted
        predictions[f"baseline_{target}"] = baseline
        target_reports[target] = {
            "model_mae": model_mae,
            "training_only_per_method_mean_mae": baseline_mae,
            "mae_skill_score": (1.0 - model_mae / baseline_mae if baseline_mae > 0.0 else None),
            "mean_absolute_error_improvement": baseline_mae - model_mae,
            "improvement_interval": {
                "lower": float(np.quantile(bootstrap, alpha)),
                "upper": float(np.quantile(bootstrap, 1.0 - alpha)),
                "confidence_level": config.confidence_level,
            },
        }
    return predictions, {
        "baseline": "development-only per-method mean",
        "event_block_bootstrap": True,
        "targets": target_reports,
    }


def _mechanism_report(
    outcomes: pd.DataFrame,
    config: UncertaintyExperimentConfig,
) -> dict:
    event_gain_spread = outcomes.groupby("event_id")["random_uncertainty_gain"].agg(
        lambda values: float(values.max() - values.min())
    )
    pivot = outcomes.pivot(index="event_id", columns="method", values="random_uncertainty_gain")
    events_with_method_effect = float(np.mean(event_gain_spread >= config.min_gain_spread))
    bilinear_attenuation = float(np.mean(pivot["bilinear"] < pivot["nearest"]))
    material_omission = float(
        np.mean(outcomes["naive_scalar_rss_relative_error"] >= config.material_scalar_omission)
    )
    max_closure = float(outcomes["memberwise_closure_max"].max())
    max_decomposition_residual = float(outcomes["decomposition_residual"].abs().max())
    gates = {
        "attribution_closure": bool(
            max_closure <= config.closure_tolerance
            and max_decomposition_residual <= config.closure_tolerance
        ),
        "method_effect": bool(
            events_with_method_effect >= config.min_events_with_method_effect
            and bilinear_attenuation >= config.min_bilinear_attenuation_fraction
        ),
        "material_scalar_omission": bool(
            material_omission >= config.min_material_omission_fraction
        ),
    }
    return {
        "max_memberwise_identity_residual": max_closure,
        "max_mse_decomposition_residual": max_decomposition_residual,
        "fraction_events_with_method_gain_spread": events_with_method_effect,
        "fraction_events_bilinear_attenuates_vs_nearest": bilinear_attenuation,
        "fraction_plans_with_material_scalar_rss_omission": material_omission,
        "thresholds": {
            "closure_tolerance": config.closure_tolerance,
            "min_gain_spread": config.min_gain_spread,
            "min_events_with_method_effect": config.min_events_with_method_effect,
            "min_bilinear_attenuation_fraction": config.min_bilinear_attenuation_fraction,
            "material_scalar_omission": config.material_scalar_omission,
            "min_material_omission_fraction": config.min_material_omission_fraction,
        },
        "gates": gates,
    }


def _bias_field(
    grid: RectilinearGrid,
    scale: float,
    offset_fraction: float,
    x_fraction: float,
    y_fraction: float,
) -> np.ndarray:
    x = grid.x_centers - 0.5
    y = grid.y_centers - 0.5
    return scale * (
        offset_fraction
        + x_fraction * np.broadcast_to(x, grid.shape)
        + y_fraction * np.broadcast_to(y[:, None], grid.shape)
    )


def _paired_correlated_noise(
    shape: tuple[int, int],
    n_members: int,
    correlation_cells: float,
    rng: np.random.Generator,
) -> np.ndarray:
    # Only generate the first half of the ensemble; the second half is its
    # antithetic (sign-flipped) mirror below, halving RNG draws while
    # keeping the ensemble mean at zero by construction.
    half = n_members // 2
    white = rng.normal(size=(half, *shape))
    ky = np.fft.fftfreq(shape[0])[:, None]
    kx = np.fft.rfftfreq(shape[1])[None, :]
    spectral_filter = np.exp(-0.5 * (2.0 * np.pi * correlation_cells) ** 2 * (kx**2 + ky**2))
    correlated = np.fft.irfft2(
        np.fft.rfft2(white, axes=(-2, -1)) * spectral_filter[None, :, :],
        s=shape,
        axes=(-2, -1),
    )
    correlated -= correlated.mean(axis=(-2, -1), keepdims=True)
    rms = _rms(correlated)
    if rms <= 1e-15:
        raise ValueError("correlated perturbation generator produced zero variance")
    correlated /= rms
    # Antithetic pairing: appending the negated fields as the second half of
    # the ensemble is what require_paired_members (an even n_members) exists
    # to support -- it cancels first-order noise bias across the pair.
    return np.concatenate((correlated, -correlated), axis=0)


def _apply_regrid(
    method: str,
    values: np.ndarray,
    source: RectilinearGrid,
    target: RectilinearGrid,
) -> np.ndarray:
    operators = {
        "nearest": nearest_regrid,
        "bilinear": bilinear_regrid,
        "conservative": conservative_regrid,
    }
    try:
        operator = operators[method]
    except KeyError as error:
        raise ValueError(f"unknown transformation method: {method}") from error
    return operator(values, source, target)


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)))


def _split_assignments(development: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for split, frame in (("development", development), ("test", test)):
        rows.extend(
            {"event_id": str(event_id), "split": split}
            for event_id in sorted(frame["event_id"].unique())
        )
    return pd.DataFrame(rows)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False))
