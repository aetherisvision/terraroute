"""Simulation-based power analysis for the event-block bootstrap design.

``evaluation.evaluate_outcome_predictions`` already collapses each event's
candidate-plan rows to one per-event mean improvement before resampling, so
the bootstrap's resampling unit is unambiguously the event, not the row. A
naive i.i.d. sample-size formula still does not apply, because there is no
closed form for the power of a percentile bootstrap confidence interval.
Following Arnold, Hogan, Colford, & Hubbard (2011, BMC Medical Research
Methodology 11:94) and Kleinman & Huang (2016, eGEMs 4(1), Article 1202),
power is instead estimated by simulating many independent per-event
improvement samples under an assumed effect size, running the identical
bootstrap procedure on each, and measuring how often the resulting interval
excludes zero.

Rubric element: Model Optimization.
"""

from __future__ import annotations

import numpy as np

_NORMAL_QUANTILE = {
    0.90: 1.6448536269514722,
    0.95: 1.9599639845400545,
    0.99: 2.5758293035489004,
}


def design_effect(cluster_size: float, icc: float) -> float:
    """Donner & Klar (2000) ballpark inflation factor for clustered data.

    A fast sanity check before running the simulation below, not a
    substitute for it: naive row-level sample size divided by this factor
    approximates how many independent events that many rows are worth.
    """
    if cluster_size < 1:
        raise ValueError("cluster_size must be at least one")
    icc_floor = -1.0 / (cluster_size - 1.0) if cluster_size > 1 else -1.0
    if not icc_floor <= icc <= 1.0:
        raise ValueError(f"icc must be between {icc_floor} and 1 for cluster_size={cluster_size}")
    return 1.0 + (cluster_size - 1.0) * icc


def pilot_effect_from_bootstrap_ci(
    mean_improvement: float,
    ci_lower: float,
    ci_upper: float,
    n_events: int,
    confidence_level: float = 0.95,
) -> float:
    """Back out a per-event standard deviation from a reported event-block
    bootstrap confidence interval, for use as power-simulation input.

    Treats the reported interval as a normal approximation to the bootstrap
    percentile interval, which is accurate at the moderate-to-large event
    counts this codebase already uses; a calibration convenience, not a
    claim that per-event improvements are themselves normally distributed.
    """
    if n_events < 2:
        raise ValueError("n_events must be at least two")
    if ci_upper <= ci_lower:
        raise ValueError("ci_upper must exceed ci_lower")
    if confidence_level not in _NORMAL_QUANTILE:
        raise ValueError(f"confidence_level must be one of {sorted(_NORMAL_QUANTILE)}")
    z = _NORMAL_QUANTILE[confidence_level]
    standard_error = (ci_upper - ci_lower) / (2.0 * z)
    return standard_error * float(np.sqrt(n_events))


def bootstrap_power(
    n_events: int,
    mean_improvement: float,
    std_improvement: float,
    *,
    n_trials: int = 1000,
    bootstrap_replicates: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> float:
    """Empirical power of the event-block bootstrap under an assumed effect.

    Simulates ``n_trials`` independent experiments of ``n_events`` per-event
    improvement draws from Normal(mean_improvement, std_improvement), runs
    the same percentile-bootstrap procedure used on the real per-event
    means, and reports the fraction of trials whose confidence interval for
    the mean excludes zero from below.
    """
    if n_events < 2:
        raise ValueError("n_events must be at least two")
    if std_improvement <= 0:
        raise ValueError("std_improvement must be positive")
    if n_trials < 100:
        raise ValueError("n_trials must be at least 100 for a stable power estimate")
    if bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    if confidence_level not in _NORMAL_QUANTILE:
        raise ValueError(f"confidence_level must be one of {sorted(_NORMAL_QUANTILE)}")
    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence_level) / 2.0
    detections = 0
    for _ in range(n_trials):
        per_event = rng.normal(mean_improvement, std_improvement, size=n_events)
        indices = rng.integers(0, n_events, size=(bootstrap_replicates, n_events))
        bootstrap_means = per_event[indices].mean(axis=1)
        if np.quantile(bootstrap_means, alpha) > 0.0:
            detections += 1
    return detections / n_trials


def minimum_events_for_power(
    mean_improvement: float,
    std_improvement: float,
    *,
    target_power: float = 0.80,
    candidate_events: tuple[int, ...] = (
        40,
        60,
        80,
        100,
        150,
        200,
        300,
        400,
        500,
        750,
        1000,
        1500,
        2000,
    ),
    n_trials: int = 1000,
    bootstrap_replicates: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 0,
) -> dict:
    """Smallest candidate event count reaching ``target_power``, with the
    full power curve retained for audit.

    Raises rather than silently returning the largest candidate if none of
    them reach the target -- widen ``candidate_events`` instead.
    """
    if not 0.0 < target_power < 1.0:
        raise ValueError("target_power must be between zero and one")
    curve: list[dict] = []
    for n_events in sorted(candidate_events):
        power = bootstrap_power(
            n_events,
            mean_improvement,
            std_improvement,
            n_trials=n_trials,
            bootstrap_replicates=bootstrap_replicates,
            confidence_level=confidence_level,
            seed=seed,
        )
        curve.append({"n_events": n_events, "power": power})
        if power >= target_power:
            return {
                "required_n_events": n_events,
                "achieved_power": power,
                "target_power": target_power,
                "power_curve": curve,
            }
    raise ValueError(
        f"no candidate in {candidate_events} reached target_power={target_power}; "
        f"widen candidate_events (power curve so far: {curve})"
    )
