"""Wave-1 confirmatory evaluator (H1, H2, H3, H4, H6a), ablation ladder, and stratification.

Evaluates all five Wave-1 (AMS AIES) preregistered hypotheses with paired
whole-family cluster bootstrap resampling and Holm-Bonferroni familywise error
control (``alpha = 0.05``):

- **H1:** Constraint-aware routing skill of ``calibrated_terraroute`` over the
  baseline comparators (paired family-cluster bootstrap on per-config primary
  error differences).
- **H2:** Split family-level 90% coverage calibration (empirical coverage
  ``> 0.85`` via whole-family cluster bootstrap).
- **H3:** Non-negative-margin selective risk control across every non-vacuous
  tolerance level (violation rate ``< 0.15`` with execution share above the
  preregistered floor and ``lambda >= 0``).
- **H4:** 3-part pre-execution applicability envelope preservation & selectivity
  (in-envelope coverage remains ``> 0.85`` while out-of-envelope configs show
  strictly higher miscoverage / coverage shortfall without collapsing
  in-envelope share).
- **H6a:** Cross-projection / operator-aware transfer (positive paired routing
  skill and calibrated ``> 0.85`` coverage on projected / cross-CRS configs).

Alongside the Holm-controlled confirmatory tests, this module runs the locked
five-rung head-to-head ablation ladder:

    ``fixed`` -> ``physics_rule`` -> ``geostatistical`` ->
    ``uncalibrated_ml`` -> ``calibrated_terraroute``

and stratifies all-dry / flat cases (``std(coarse) < eps``, pre-execution)
separately from active wet / frontal cases (``std(coarse) >= eps``) so
zero-variance windows never silently inflate headline metrics.

Historical Study 1 artifacts under ``data/holdout/`` and ``data/confirmatory/``
are permanently closed and protected by :func:`guard_study1_immutability`.

Rubric element: Model Optimization.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from terraroute.study.baselines.physics_rule import complete_configs, score_choice
from terraroute.study.features.frame import LadderFrame
from terraroute.study.preregistration import (
    WAVE1_HYPOTHESES,
    WAVE1_MIN_CALIBRATION_FAMILIES,
    Wave1Preregistration,
)

SCHEMA = "terraroute-confirmatory-wave1/1"

ABLATION_BASELINES: tuple[str, ...] = (
    "fixed",
    "physics_rule",
    "geostatistical",
    "uncalibrated_ml",
)
PRIMARY_RUNG = "calibrated_terraroute"
ABLATION_LADDER: tuple[str, ...] = (*ABLATION_BASELINES, PRIMARY_RUNG)

STRATUM_ACTIVE = "active_wet_frontal"
STRATUM_DRY_FLAT = "dry_flat"
DEFAULT_FLAT_STD_EPS = 1e-6

SUPPORTED = "supported"
NOT_SUPPORTED = "not supported"
INCONCLUSIVE = "inconclusive"

PROTECTED_STUDY1_DIRS: tuple[tuple[str, ...], ...] = (
    ("data", "holdout"),
    ("data", "confirmatory"),
)

_PLACES = 12
_KEYS = ("config_id", "family", "split")
_INPUTS = ("method", "semantics")


class Study1ImmutabilityError(PermissionError):
    """Raised when a Wave-1 write targets Study 1's permanently closed directories."""


def guard_study1_immutability(path: str | Path) -> Path:
    """Refuse any write path inside historical Study 1 ``data/holdout`` or ``data/confirmatory``."""
    target = Path(path)
    normalized = tuple(part.lower() for part in target.resolve(strict=False).parts)
    raw_parts = tuple(part.lower() for part in target.parts)
    for parts in (normalized, raw_parts):
        for protected in PROTECTED_STUDY1_DIRS:
            span = len(protected)
            for idx in range(len(parts) - span + 1):
                if parts[idx : idx + span] == protected:
                    joined = "/".join(protected)
                    raise Study1ImmutabilityError(
                        f"refusing write to {target}: historical Study 1 directory "
                        f"{joined!r} is permanently closed"
                    )
    return target


def write_wave1_confirmatory_record(
    record: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Write a canonical Wave-1 confirmatory JSON record and ``.sha256`` once.

    Refuses Study 1's ``data/holdout/`` and ``data/confirmatory/`` directories
    and refuses overwriting an existing Wave-1 record.
    """
    target = guard_study1_immutability(output_path)
    hash_path = target.with_name(target.name + ".sha256")
    if target.exists() or hash_path.exists():
        raise FileExistsError(f"{target} already exists; confirmatory records are written once")
    target.parent.mkdir(parents=True, exist_ok=True)
    canonical = json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    with target.open("xb") as handle:
        handle.write(canonical)
    try:
        with hash_path.open("x", encoding="utf-8") as handle:
            handle.write(f"{digest}  {target.name}\n")
    except BaseException:
        target.unlink()
        raise
    return target


@dataclass(frozen=True)
class Wave1EvaluationConfig:
    """Frozen thresholds and bootstrap settings for Wave-1 confirmatory evaluation."""

    familywise_alpha: float = 0.05
    coverage_target: float = 0.90
    coverage_margin: float = 0.05
    risk_alpha: float = 0.10
    risk_margin: float = 0.05
    h1_min_effect: float = 0.0
    h1_comparators: tuple[str, ...] = ("fixed", "physics_rule", "geostatistical")
    h4_min_selectivity: float = 0.0
    h4_min_in_envelope_share: float = 0.05
    h6a_min_effect: float = 0.0
    h6a_baseline: str = "fixed"
    min_families: int = WAVE1_MIN_CALIBRATION_FAMILIES
    min_execution_share: float = 0.05
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 20261228
    flat_std_eps: float = DEFAULT_FLAT_STD_EPS
    primary_outcome: str = "nrmse"

    def __post_init__(self) -> None:
        if not 0.0 < self.familywise_alpha < 1.0:
            raise ValueError("familywise_alpha must be in (0, 1)")
        if not 0.0 < self.coverage_target < 1.0:
            raise ValueError("coverage_target must be in (0, 1)")
        if not 0.0 <= self.coverage_margin < self.coverage_target:
            raise ValueError("coverage_margin must be in [0, coverage_target)")
        if not 0.0 < self.risk_alpha < 1.0:
            raise ValueError("risk_alpha must be in (0, 1)")
        if not 0.0 <= self.risk_margin < 1.0 - self.risk_alpha:
            raise ValueError("risk_margin must be in [0, 1 - risk_alpha)")
        if self.min_families < 1:
            raise ValueError("min_families must be >= 1")
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be >= 1")
        if self.flat_std_eps <= 0.0 or not math.isfinite(self.flat_std_eps):
            raise ValueError("flat_std_eps must be positive and finite")
        invalid_comp = sorted(set(self.h1_comparators) - set(ABLATION_BASELINES))
        if invalid_comp or not self.h1_comparators:
            raise ValueError(
                f"h1_comparators must be a non-empty subset of {ABLATION_BASELINES}, "
                f"got {self.h1_comparators}"
            )
        if self.h6a_baseline not in ABLATION_BASELINES:
            raise ValueError(
                f"h6a_baseline must be one of {ABLATION_BASELINES}, got {self.h6a_baseline!r}"
            )

    @property
    def h2_bound(self) -> float:
        return round(self.coverage_target - self.coverage_margin, _PLACES)

    @property
    def h3_bound(self) -> float:
        return round(self.risk_alpha + self.risk_margin, _PLACES)

    @classmethod
    def from_preregistration(
        cls,
        document: Wave1Preregistration,
        *,
        flat_std_eps: float = DEFAULT_FLAT_STD_EPS,
        primary_outcome: str = "nrmse",
    ) -> Wave1EvaluationConfig:
        tests = document.confirmatory_tests
        return cls(
            familywise_alpha=tests.familywise_alpha,
            coverage_target=round(1.0 - document.alpha, _PLACES),
            coverage_margin=tests.coverage_margin,
            risk_alpha=document.alpha,
            risk_margin=tests.risk_margin,
            h1_min_effect=tests.h1_min_effect,
            min_families=tests.min_families,
            min_execution_share=tests.min_execution_share,
            bootstrap_resamples=document.analysis.bootstrap_resamples,
            bootstrap_seed=document.analysis.bootstrap_seed,
            flat_std_eps=flat_std_eps,
            primary_outcome=primary_outcome,
        )


@dataclass(frozen=True)
class Wave1EstateInput:
    """Confirmatory evaluation inputs for one Wave-1 estate."""

    estate: str
    rows: LadderFrame
    ablation_routings: Mapping[str, pd.Series]
    calibrated_covered: pd.Series
    selective_losses: Mapping[str, pd.Series]
    selective_executed: Mapping[str, pd.Series]
    selective_margins: Mapping[str, float]
    in_envelope: pd.Series
    coarse_std: pd.Series
    is_cross_projection: pd.Series | None = None
    ablation_coverage: Mapping[str, pd.Series] = field(default_factory=dict)
    ablation_selective_loss: Mapping[str, pd.Series] = field(default_factory=dict)
    ablation_executed: Mapping[str, pd.Series] = field(default_factory=dict)


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving input order on ties."""
    if not p_values:
        raise ValueError("holm_bonferroni requires at least one p-value")
    for name, p in p_values.items():
        if not (isinstance(p, int | float) and math.isfinite(p) and 0.0 <= float(p) <= 1.0):
            raise ValueError(f"p-value for {name!r} must be in [0, 1], got {p!r}")
    ordered = sorted(p_values, key=lambda name: float(p_values[name]))
    m = len(ordered)
    adjusted: dict[str, float] = {}
    running = 0.0
    for idx, name in enumerate(ordered):
        running = max(running, (m - idx) * float(p_values[name]))
        adjusted[name] = min(1.0, running)
    return adjusted


def classify_activity_stratum(
    coarse_std: pd.Series,
    *,
    flat_std_eps: float = DEFAULT_FLAT_STD_EPS,
) -> pd.Series:
    """Classify configs into ``dry_flat`` (``std(coarse) < eps``) vs. ``active_wet_frontal``.

    Uses strictly pre-execution coarse-field standard deviation so all-dry or
    constant-field windows are stratified separately from active wet/frontal
    regimes.
    """
    if flat_std_eps <= 0.0 or not math.isfinite(flat_std_eps):
        raise ValueError("flat_std_eps must be positive and finite")
    vals = coarse_std.to_numpy(dtype=float)
    if not np.isfinite(vals).all() or (vals < 0.0).any():
        raise ValueError("coarse_std must be finite and non-negative")
    labels = np.where(vals < flat_std_eps, STRATUM_DRY_FLAT, STRATUM_ACTIVE)
    return pd.Series(labels, index=coarse_std.index, name="activity_stratum")


def _p_up(resampled: np.ndarray, bound: float) -> float:
    return float((1 + np.count_nonzero(resampled <= bound)) / (len(resampled) + 1))


def _p_down(resampled: np.ndarray, bound: float) -> float:
    return float((1 + np.count_nonzero(resampled >= bound)) / (len(resampled) + 1))


def _counts_from_draws(draws: np.ndarray, k: int) -> np.ndarray:
    counts = np.zeros((draws.shape[0], k), dtype=float)
    np.add.at(counts, (np.arange(draws.shape[0])[:, None], draws), 1.0)
    return counts


def paired_family_cluster_bootstrap(
    values_a: np.ndarray | pd.Series,
    values_b: np.ndarray | pd.Series | None,
    family_ids: np.ndarray | pd.Series,
    *,
    resamples: int = 2000,
    seed: int = 0,
    bound: float = 0.0,
    direction: Literal["greater", "less"] = "greater",
    counts: np.ndarray | None = None,
    families_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Paired (or single-sample) whole-family cluster bootstrap hypothesis test.

    Resamples whole families with replacement and recomputes the weighted mean
    ``(counts @ family_sum) / (counts @ family_n)`` on each resample.
    """
    a = np.asarray(values_a, dtype=float)
    if values_b is None:
        diff = a
    else:
        b = np.asarray(values_b, dtype=float)
        if b.shape != a.shape:
            raise ValueError("values_a and values_b must have the same shape")
        diff = a - b
    fams = np.asarray(family_ids)
    if diff.ndim != 1 or len(diff) == 0 or len(fams) != len(diff):
        raise ValueError("values and family_ids must be non-empty 1-D arrays of equal length")
    if not np.isfinite(diff).all():
        raise ValueError("bootstrap values must be finite")

    unique_fams = (
        list(families_order) if families_order is not None else sorted(pd.unique(fams).tolist())
    )
    k = len(unique_fams)
    fam_idx = pd.Index(unique_fams).get_indexer(fams)
    if (fam_idx < 0).any():
        raise ValueError("family_ids contains a family absent from families_order")

    if counts is None:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, k, size=(resamples, k))
        counts_mat = _counts_from_draws(draws, k)
    else:
        counts_mat = counts

    fam_sum = np.bincount(fam_idx, weights=diff, minlength=k)
    fam_n = np.bincount(fam_idx, minlength=k).astype(float)
    num = counts_mat @ fam_sum
    den = counts_mat @ fam_n
    missing_val = -math.inf if direction == "greater" else math.inf
    t_star = np.full(len(den), missing_val, dtype=float)
    held = den > 0.0
    t_star[held] = num[held] / den[held]

    point = float(diff.mean())
    finite_star = t_star[np.isfinite(t_star)]
    ci_low = float(np.percentile(finite_star, 2.5)) if len(finite_star) else None
    ci_high = float(np.percentile(finite_star, 97.5)) if len(finite_star) else None
    p_val = _p_up(t_star, bound) if direction == "greater" else _p_down(t_star, bound)
    favourable = point > bound if direction == "greater" else point < bound

    return {
        "estimate": point,
        "bound": bound,
        "direction": direction,
        "favourable": favourable,
        "p": p_val,
        "ci_95": [ci_low, ci_high],
        "n_configs": int(len(diff)),
        "n_families": int(np.count_nonzero(fam_n > 0.0)),
    }


@dataclass(frozen=True)
class _ResolvedEstate:
    name: str
    given: Wave1EstateInput
    configs: pd.Index
    families: list[str]
    family_of: np.ndarray
    counts: np.ndarray
    activity_stratum: np.ndarray
    cross_projection: np.ndarray
    in_envelope: np.ndarray
    calibrated_covered: np.ndarray
    calibrated_error: np.ndarray
    rung_errors: dict[str, np.ndarray]
    complete_mask: np.ndarray

    @property
    def k(self) -> int:
        return len(self.families)


def _chosen_outcome(
    rows: LadderFrame, chosen: pd.Series, configs: pd.Index, outcome: str
) -> np.ndarray:
    config = rows.keys["config_id"]
    picked = rows.inputs["method"] == config.map(chosen)
    return rows.outcomes[outcome][picked].set_axis(config[picked]).reindex(configs).to_numpy(float)


def _align_bool_series(
    series: pd.Series, configs: pd.Index, *, label: str, estate: str
) -> np.ndarray:
    if set(series.index) != set(configs) or len(series) != len(configs):
        raise ValueError(f"estate {estate!r}: {label} index does not match estate configs")
    aligned = series.reindex(configs)
    if aligned.isna().any():
        raise ValueError(f"estate {estate!r}: {label} contains missing values")
    return aligned.astype(bool).to_numpy()


def _align_float_series(
    series: pd.Series, configs: pd.Index, *, label: str, estate: str
) -> np.ndarray:
    if set(series.index) != set(configs) or len(series) != len(configs):
        raise ValueError(f"estate {estate!r}: {label} index does not match estate configs")
    aligned = series.reindex(configs).to_numpy(dtype=float)
    if not np.isfinite(aligned).all():
        raise ValueError(f"estate {estate!r}: {label} contains non-finite values")
    return aligned


def _infer_cross_projection(rows: LadderFrame, configs: pd.Index) -> np.ndarray:
    if "src_crs" in rows.inputs.columns and "dst_crs" in rows.inputs.columns:
        per_cfg_src = (
            rows.inputs["src_crs"]
            .astype(str)
            .groupby(rows.keys["config_id"])
            .first()
            .reindex(configs)
        )
        per_cfg_dst = (
            rows.inputs["dst_crs"]
            .astype(str)
            .groupby(rows.keys["config_id"])
            .first()
            .reindex(configs)
        )
        non_geo = (per_cfg_src.str.upper() != "EPSG:4326") | (
            per_cfg_dst.str.upper() != "EPSG:4326"
        )
        return ((per_cfg_src != per_cfg_dst) | non_geo).to_numpy(dtype=bool)
    return np.zeros(len(configs), dtype=bool)


def _validate_and_resolve_estate(
    estate_name: str,
    given: Wave1EstateInput,
    config: Wave1EvaluationConfig,
    draws: np.ndarray,
) -> _ResolvedEstate:
    rows = given.rows
    where = f"estate {estate_name!r}"
    for table, required, label in (
        (rows.keys, _KEYS, "keys"),
        (rows.inputs, _INPUTS, "inputs"),
        (rows.outcomes, (config.primary_outcome, "conservation_defect_rel"), "outcomes"),
    ):
        missing = sorted(set(required) - set(table.columns))
        if missing:
            raise ValueError(f"{where}: rows.{label} lacks required columns {missing}")
    if len(rows.keys) == 0 or not rows.keys.index.is_unique:
        raise ValueError(f"{where}: rows are empty or have non-unique index")
    if not rows.inputs.index.equals(rows.keys.index) or not rows.outcomes.index.equals(
        rows.keys.index
    ):
        raise ValueError(f"{where}: rows tables are not index-aligned")
    if rows.keys[["config_id", "family"]].isna().any().any():
        raise ValueError(f"{where}: config_id or family has missing values")
    if (rows.keys["family"].groupby(rows.keys["config_id"]).nunique() > 1).any():
        raise ValueError(f"{where}: a config belongs to more than one family")

    missing_rungs = sorted(set(ABLATION_LADDER) - set(given.ablation_routings))
    if missing_rungs:
        raise ValueError(
            f"{where}: ablation_routings must include all 5 locked rungs {ABLATION_LADDER}; "
            f"missing {missing_rungs}"
        )
    for rung in ABLATION_LADDER:
        try:
            score_choice(rows, given.ablation_routings[rung], outcome=config.primary_outcome)
        except ValueError as err:
            raise ValueError(f"{where}: routing {rung!r}: {err}") from err

    configs = pd.Index(pd.unique(rows.keys["config_id"]), name="config_id")
    families = sorted(rows.keys["family"].unique().tolist())
    per_cfg_fam = rows.keys["family"].groupby(rows.keys["config_id"]).first().reindex(configs)
    family_of = pd.Index(families).get_indexer(per_cfg_fam)
    counts = _counts_from_draws(draws, len(families))

    # Validate selective-risk level maps and non-negative Wave-1 margins.
    if not given.selective_margins:
        raise ValueError(f"{where}: selective_margins must define at least one tolerance level")
    if set(given.selective_losses) != set(given.selective_margins) or set(
        given.selective_executed
    ) != set(given.selective_margins):
        raise ValueError(
            f"{where}: selective_losses, selective_executed, and selective_margins must share keys"
        )
    for level_key, margin in given.selective_margins.items():
        if math.isnan(margin) or margin < 0.0:
            raise ValueError(
                f"{where}: selective margin for {level_key!r} must be >= 0 or +inf, got {margin!r}"
            )
        loss_arr = _align_float_series(
            given.selective_losses[level_key],
            configs,
            label=f"selective_losses[{level_key}]",
            estate=estate_name,
        )
        if not np.isin(loss_arr, (0.0, 1.0)).all():
            raise ValueError(f"{where}: selective_losses[{level_key!r}] must be binary 0/1")
        _align_bool_series(
            given.selective_executed[level_key],
            configs,
            label=f"selective_executed[{level_key}]",
            estate=estate_name,
        )

    cal_cov = _align_bool_series(
        given.calibrated_covered, configs, label="calibrated_covered", estate=estate_name
    )
    in_env = _align_bool_series(given.in_envelope, configs, label="in_envelope", estate=estate_name)
    coarse_std_aligned = pd.Series(
        _align_float_series(given.coarse_std, configs, label="coarse_std", estate=estate_name),
        index=configs,
    )
    activity = classify_activity_stratum(
        coarse_std_aligned, flat_std_eps=config.flat_std_eps
    ).to_numpy()
    if given.is_cross_projection is not None:
        cross_proj = _align_bool_series(
            given.is_cross_projection, configs, label="is_cross_projection", estate=estate_name
        )
    else:
        cross_proj = _infer_cross_projection(rows, configs)

    rung_errors = {
        rung: _chosen_outcome(rows, given.ablation_routings[rung], configs, config.primary_outcome)
        for rung in ABLATION_LADDER
    }
    complete_ids = pd.Index(complete_configs(rows).keys["config_id"].unique())
    complete_mask = configs.isin(complete_ids)

    return _ResolvedEstate(
        name=estate_name,
        given=given,
        configs=configs,
        families=families,
        family_of=family_of,
        counts=counts,
        activity_stratum=activity,
        cross_projection=cross_proj,
        in_envelope=in_env,
        calibrated_covered=cal_cov,
        calibrated_error=rung_errors[PRIMARY_RUNG],
        rung_errors=rung_errors,
        complete_mask=complete_mask,
    )


def _boot_sum_size(
    estate: _ResolvedEstate, values: np.ndarray, member: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    fam = estate.family_of[member]
    total = np.bincount(fam, weights=values[member], minlength=estate.k)
    size = np.bincount(fam, minlength=estate.k).astype(float)
    return total, size


def _resampled_mean(
    estate: _ResolvedEstate,
    total: np.ndarray,
    size: np.ndarray,
    *,
    missing_value: float = -math.inf,
) -> np.ndarray:
    num = estate.counts @ total
    den = estate.counts @ size
    out = np.full(len(den), missing_value, dtype=float)
    held = den > 0.0
    out[held] = num[held] / den[held]
    return out


def _eval_h1(estate: _ResolvedEstate, config: Wave1EvaluationConfig) -> dict[str, Any]:
    member = estate.complete_mask
    fams_with = int(len(np.unique(estate.family_of[member])))
    primary_err = estate.calibrated_error
    components: list[dict[str, Any]] = []
    for comparator in config.h1_comparators:
        diff = estate.rung_errors[comparator] - primary_err
        total, size = _boot_sum_size(estate, diff, member)
        t_star = _resampled_mean(estate, total, size, missing_value=-math.inf)
        est = None if size.sum() == 0.0 else float(total.sum() / size.sum())
        finite_star = t_star[np.isfinite(t_star)]
        components.append(
            {
                "estate": estate.name,
                "comparator": comparator,
                "estimate": est,
                "bound": config.h1_min_effect,
                "favourable": est is not None and est > config.h1_min_effect,
                "p": _p_up(t_star, config.h1_min_effect),
                "ci_95": (
                    [
                        float(np.percentile(finite_star, 2.5)),
                        float(np.percentile(finite_star, 97.5)),
                    ]
                    if len(finite_star)
                    else [None, None]
                ),
                "complete_configs": int(member.sum()),
                "families_with_complete_config": fams_with,
            }
        )
    return {"components": components, "families": fams_with}


def _eval_h2(estate: _ResolvedEstate, config: Wave1EvaluationConfig) -> dict[str, Any]:
    everything = np.ones(len(estate.configs), dtype=bool)
    cov = estate.calibrated_covered.astype(float)
    total, size = _boot_sum_size(estate, cov, everything)
    t_star = _resampled_mean(estate, total, size, missing_value=-math.inf)
    est = float(cov.mean())
    bound = config.h2_bound
    return {
        "component": {
            "estate": estate.name,
            "estimate": est,
            "bound": bound,
            "favourable": est > bound,
            "p": _p_up(t_star, bound),
            "ci_95": [float(np.percentile(t_star, 2.5)), float(np.percentile(t_star, 97.5))],
            "configs": len(estate.configs),
            "families": estate.k,
        }
    }


def _eval_h3(estate: _ResolvedEstate, config: Wave1EvaluationConfig) -> dict[str, Any]:
    everything = np.ones(len(estate.configs), dtype=bool)
    bound = config.h3_bound
    components: list[dict[str, Any]] = []
    for level_key in sorted(estate.given.selective_margins):
        margin = float(estate.given.selective_margins[level_key])
        executed = _align_bool_series(
            estate.given.selective_executed[level_key],
            estate.configs,
            label=f"selective_executed[{level_key}]",
            estate=estate.name,
        )
        share = float(executed.mean())
        vacuous_reasons: list[str] = []
        if math.isinf(margin):
            vacuous_reasons.append("margin is infinite")
        if share < config.min_execution_share:
            vacuous_reasons.append(
                f"execution_share {share:.4f} is below {config.min_execution_share:.4f}"
            )
        comp: dict[str, Any] = {
            "estate": estate.name,
            "level": level_key,
            "margin": "inf" if math.isinf(margin) else margin,
            "execution_share": share,
            "vacuous": bool(vacuous_reasons),
            "vacuous_reasons": vacuous_reasons,
            "bound": bound,
            "events": len(estate.configs),
            "families": estate.k,
        }
        if math.isinf(margin):
            comp.update(estimate=None, favourable=False, p=None, ci_95=[None, None])
        else:
            loss = _align_float_series(
                estate.given.selective_losses[level_key],
                estate.configs,
                label=f"selective_losses[{level_key}]",
                estate=estate.name,
            )
            total, size = _boot_sum_size(estate, loss, everything)
            t_star = _resampled_mean(estate, total, size, missing_value=math.inf)
            est = float(loss.mean())
            comp.update(
                estimate=est,
                favourable=est < bound,
                p=_p_down(t_star, bound),
                ci_95=[float(np.percentile(t_star, 2.5)), float(np.percentile(t_star, 97.5))],
            )
        components.append(comp)
    return {"components": components}


def _eval_h4(estate: _ResolvedEstate, config: Wave1EvaluationConfig) -> dict[str, Any]:
    in_mask = estate.in_envelope
    ood_mask = ~in_mask
    in_share = float(in_mask.mean())
    n_in = int(in_mask.sum())
    n_ood = int(ood_mask.sum())

    opportunity_reasons: list[str] = []
    if n_in == 0:
        opportunity_reasons.append(f"{estate.name}: no in-envelope configs")
    if n_ood == 0:
        opportunity_reasons.append(
            f"{estate.name}: no out-of-envelope configs for selectivity test"
        )
    if in_share < config.h4_min_in_envelope_share:
        opportunity_reasons.append(
            f"{estate.name}: in_envelope_share {in_share:.4f} is below "
            f"{config.h4_min_in_envelope_share:.4f}"
        )

    cov = estate.calibrated_covered.astype(float)
    miscov = 1.0 - cov
    err = estate.calibrated_error

    # Component 1: in-envelope coverage > h2_bound.
    in_total, in_size = _boot_sum_size(estate, cov, in_mask)
    in_star = _resampled_mean(estate, in_total, in_size, missing_value=-math.inf)
    in_cov_est = float(cov[in_mask].mean()) if n_in > 0 else None
    p_in_cov = _p_up(in_star, config.h2_bound) if n_in > 0 else 1.0

    # Component 2: OOD selectivity (miscoverage_ood - miscoverage_in > h4_min_selectivity).
    ood_m_total, ood_size = _boot_sum_size(estate, miscov, ood_mask)
    in_m_total, _ = _boot_sum_size(estate, miscov, in_mask)
    ood_m_star = _resampled_mean(estate, ood_m_total, ood_size, missing_value=math.nan)
    in_m_star = _resampled_mean(estate, in_m_total, in_size, missing_value=math.nan)
    both_ok = np.isfinite(ood_m_star) & np.isfinite(in_m_star)
    sel_star = np.full(len(ood_m_star), -math.inf, dtype=float)
    sel_star[both_ok] = ood_m_star[both_ok] - in_m_star[both_ok]

    ood_miscov_est = float(miscov[ood_mask].mean()) if n_ood > 0 else None
    in_miscov_est = float(miscov[in_mask].mean()) if n_in > 0 else None
    sel_est = (
        float(ood_miscov_est - in_miscov_est)
        if ood_miscov_est is not None and in_miscov_est is not None
        else None
    )
    p_sel = _p_up(sel_star, config.h4_min_selectivity) if (n_in > 0 and n_ood > 0) else 1.0

    # Diagnostic error gap (out_of_envelope - in_envelope).
    err_gap = (
        float(err[ood_mask].mean() - err[in_mask].mean()) if (n_in > 0 and n_ood > 0) else None
    )

    components = [
        {
            "estate": estate.name,
            "subtest": "in_envelope_coverage",
            "estimate": in_cov_est,
            "bound": config.h2_bound,
            "favourable": in_cov_est is not None and in_cov_est > config.h2_bound,
            "p": p_in_cov,
            "in_envelope_configs": n_in,
            "in_envelope_share": in_share,
            "families": estate.k,
        },
        {
            "estate": estate.name,
            "subtest": "ood_miscoverage_selectivity",
            "estimate": sel_est,
            "bound": config.h4_min_selectivity,
            "favourable": sel_est is not None and sel_est > config.h4_min_selectivity,
            "p": p_sel,
            "in_envelope_miscoverage": in_miscov_est,
            "out_of_envelope_miscoverage": ood_miscov_est,
            "ood_error_gap": err_gap,
            "out_of_envelope_configs": n_ood,
            "families": estate.k,
        },
    ]
    return {"components": components, "opportunity_reasons": opportunity_reasons}


def _eval_h6a(estate: _ResolvedEstate, config: Wave1EvaluationConfig) -> dict[str, Any]:
    cp_mask = estate.cross_projection
    if not cp_mask.any():
        return {"applicable": False, "components": [], "families": 0}

    cp_complete = cp_mask & estate.complete_mask
    cp_families = int(len(np.unique(estate.family_of[cp_mask])))
    cp_complete_families = int(len(np.unique(estate.family_of[cp_complete])))

    # Subtest 1: cross-projection routing gain over static baseline.
    diff = estate.rung_errors[config.h6a_baseline] - estate.calibrated_error
    r_total, r_size = _boot_sum_size(estate, diff, cp_complete)
    r_star = _resampled_mean(estate, r_total, r_size, missing_value=-math.inf)
    r_est = None if r_size.sum() == 0.0 else float(r_total.sum() / r_size.sum())

    # Subtest 2: cross-projection calibrated coverage > h2_bound.
    cov = estate.calibrated_covered.astype(float)
    c_total, c_size = _boot_sum_size(estate, cov, cp_mask)
    c_star = _resampled_mean(estate, c_total, c_size, missing_value=-math.inf)
    c_est = float(cov[cp_mask].mean())

    components = [
        {
            "estate": estate.name,
            "subtest": "cross_projection_routing_gain",
            "baseline": config.h6a_baseline,
            "estimate": r_est,
            "bound": config.h6a_min_effect,
            "favourable": r_est is not None and r_est > config.h6a_min_effect,
            "p": _p_up(r_star, config.h6a_min_effect),
            "configs": int(cp_complete.sum()),
            "families": cp_complete_families,
        },
        {
            "estate": estate.name,
            "subtest": "cross_projection_coverage",
            "estimate": c_est,
            "bound": config.h2_bound,
            "favourable": c_est > config.h2_bound,
            "p": _p_up(c_star, config.h2_bound),
            "configs": int(cp_mask.sum()),
            "families": cp_families,
        },
    ]
    return {
        "applicable": True,
        "components": components,
        "families": min(cp_families, cp_complete_families),
    }


def evaluate_ablation_ladder(
    estate: _ResolvedEstate,
    config: Wave1EvaluationConfig,
    *,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run the locked 5-rung head-to-head ablation comparison on one estate (or stratum)."""
    use_mask = np.ones(len(estate.configs), dtype=bool) if mask is None else mask
    sub_configs = estate.configs[use_mask]
    n_configs = int(use_mask.sum())
    if n_configs == 0:
        return {"n_configs": 0, "n_families": 0, "rungs": {}, "paired_vs_calibrated": {}}

    rows = estate.given.rows
    keep_rows = rows.keys["config_id"].isin(sub_configs)
    sub_frame = LadderFrame(
        rows.keys[keep_rows],
        rows.inputs[keep_rows],
        rows.outcomes[keep_rows],
        rows.splits,
    )
    n_fams = int(len(np.unique(estate.family_of[use_mask])))

    rungs_summary: dict[str, Any] = {}
    for rung in ABLATION_LADDER:
        chosen = estate.given.ablation_routings[rung].reindex(sub_configs)
        metrics = score_choice(sub_frame, chosen, outcome=config.primary_outcome)
        rung_entry: dict[str, Any] = {
            "n_configs": int(metrics["n_configs"]),
            f"mean_{config.primary_outcome}": float(metrics[f"mean_{config.primary_outcome}"]),
            "median_error": float(np.median(estate.rung_errors[rung][use_mask])),
            "mean_regret": float(metrics["mean_regret"]),
            "median_regret": float(metrics["median_regret"]),
            "zero_regret_rate": float(metrics["zero_regret_rate"]),
            "mean_abs_conservation_defect": float(metrics["mean_abs_conservation_defect"]),
        }
        if rung == PRIMARY_RUNG:
            rung_entry["empirical_coverage"] = float(estate.calibrated_covered[use_mask].mean())
        elif rung in estate.given.ablation_coverage:
            cov_arr = _align_bool_series(
                estate.given.ablation_coverage[rung],
                estate.configs,
                label=f"ablation_coverage[{rung}]",
                estate=estate.name,
            )
            rung_entry["empirical_coverage"] = float(cov_arr[use_mask].mean())
        if rung in estate.given.ablation_selective_loss:
            loss_arr = _align_float_series(
                estate.given.ablation_selective_loss[rung],
                estate.configs,
                label=f"ablation_selective_loss[{rung}]",
                estate=estate.name,
            )
            rung_entry["selective_risk_rate"] = float(loss_arr[use_mask].mean())
        if rung in estate.given.ablation_executed:
            exec_arr = _align_bool_series(
                estate.given.ablation_executed[rung],
                estate.configs,
                label=f"ablation_executed[{rung}]",
                estate=estate.name,
            )
            rung_entry["execution_share"] = float(exec_arr[use_mask].mean())
        rungs_summary[rung] = rung_entry

    paired: dict[str, Any] = {}
    raw_ps: dict[str, float] = {}
    primary_err = estate.calibrated_error
    for baseline in ABLATION_BASELINES:
        diff = estate.rung_errors[baseline] - primary_err
        total, size = _boot_sum_size(estate, diff, use_mask)
        t_star = _resampled_mean(estate, total, size, missing_value=-math.inf)
        est = float(total.sum() / size.sum())
        finite_star = t_star[np.isfinite(t_star)]
        p_val = _p_up(t_star, 0.0)
        raw_ps[baseline] = p_val
        paired[baseline] = {
            "delta_error_baseline_minus_calibrated": est,
            "calibrated_better": est > 0.0,
            "p": p_val,
            "ci_95": (
                [float(np.percentile(finite_star, 2.5)), float(np.percentile(finite_star, 97.5))]
                if len(finite_star)
                else [None, None]
            ),
        }
    adj_ps = holm_bonferroni(raw_ps)
    for baseline, adj in adj_ps.items():
        paired[baseline]["holm_adjusted_p"] = adj

    return {
        "n_configs": n_configs,
        "n_families": n_fams,
        "rungs": rungs_summary,
        "paired_vs_calibrated": paired,
    }


def _stratified_estate_summary(
    estate: _ResolvedEstate,
    config: Wave1EvaluationConfig,
) -> dict[str, Any]:
    """Stratify active wet / frontal vs. all-dry / flat configs strictly pre-execution."""
    out: dict[str, Any] = {}
    for stratum_name in (STRATUM_ACTIVE, STRATUM_DRY_FLAT):
        mask = estate.activity_stratum == stratum_name
        n_cfg = int(mask.sum())
        if n_cfg == 0:
            out[stratum_name] = {
                "configs": 0,
                "families": 0,
                "h2_coverage": None,
                "h3_selective_risk": {},
                "h4_in_envelope_share": None,
                "h4_in_envelope_coverage": None,
                "h4_out_of_envelope_coverage": None,
                "ablation_ladder": {
                    "n_configs": 0,
                    "n_families": 0,
                    "rungs": {},
                    "paired_vs_calibrated": {},
                },
            }
            continue
        fams = int(len(np.unique(estate.family_of[mask])))
        in_m = mask & estate.in_envelope
        ood_m = mask & (~estate.in_envelope)
        h3_rates: dict[str, float | None] = {}
        for level_key in sorted(estate.given.selective_margins):
            margin = float(estate.given.selective_margins[level_key])
            if math.isinf(margin):
                h3_rates[level_key] = None
            else:
                loss = _align_float_series(
                    estate.given.selective_losses[level_key],
                    estate.configs,
                    label=f"selective_losses[{level_key}]",
                    estate=estate.name,
                )
                h3_rates[level_key] = float(loss[mask].mean())
        out[stratum_name] = {
            "configs": n_cfg,
            "families": fams,
            "h2_coverage": float(estate.calibrated_covered[mask].mean()),
            "h3_selective_risk": h3_rates,
            "h4_in_envelope_share": float(estate.in_envelope[mask].mean()),
            "h4_in_envelope_coverage": (
                float(estate.calibrated_covered[in_m].mean()) if in_m.any() else None
            ),
            "h4_out_of_envelope_coverage": (
                float(estate.calibrated_covered[ood_m].mean()) if ood_m.any() else None
            ),
            "ablation_ladder": evaluate_ablation_ladder(estate, config, mask=mask),
        }
    return out


def _verdict_label(reasons: list[str], unfavourable: bool, adjusted_p: float, alpha: float) -> str:
    if reasons:
        return INCONCLUSIVE
    if unfavourable:
        return NOT_SUPPORTED
    return SUPPORTED if adjusted_p <= alpha else INCONCLUSIVE


def evaluate_wave1_confirmatory(
    estates: Mapping[str, Wave1EstateInput],
    config: Wave1EvaluationConfig | None = None,
) -> dict[str, Any]:
    """Run Wave-1 confirmatory statistics (H1, H2, H3, H4, H6a), ablations, and stratification.

    Uses a single shared ``numpy.random.default_rng(config.bootstrap_seed)``
    generator across estates in input order, paired whole-family cluster
    resamples, and Holm-Bonferroni correction across ``("H1", "H2", "H3",
    "H4", "H6a")`` at ``config.familywise_alpha`` (default ``0.05``).
    """
    cfg = Wave1EvaluationConfig() if config is None else config
    if not estates:
        raise ValueError("evaluate_wave1_confirmatory requires at least one estate")

    order = list(estates)
    rng = np.random.default_rng(cfg.bootstrap_seed)
    resolved: dict[str, _ResolvedEstate] = {}
    bootstrap_meta: list[dict[str, Any]] = []

    for position, name in enumerate(order):
        given = estates[name]
        if given.estate != name:
            raise ValueError(
                f"estate key {name!r} does not match Wave1EstateInput.estate {given.estate!r}"
            )
        fams = sorted(given.rows.keys["family"].unique().tolist())
        draws = rng.integers(0, len(fams), size=(cfg.bootstrap_resamples, len(fams)))
        resolved[name] = _validate_and_resolve_estate(name, given, cfg, draws)
        bootstrap_meta.append(
            {
                "estate": name,
                "draw_order": position,
                "families": len(fams),
                "shape": [cfg.bootstrap_resamples, len(fams)],
            }
        )

    hyp: dict[str, dict[str, Any]] = {
        h: {"components": [], "reasons": []} for h in WAVE1_HYPOTHESES
    }
    ablation_by_estate: dict[str, Any] = {}
    stratified_by_estate: dict[str, Any] = {}
    h6a_applicable_estates = 0

    for name in order:
        est = resolved[name]

        # H1
        h1_part = _eval_h1(est, cfg)
        hyp["H1"]["components"].extend(h1_part["components"])
        if h1_part["families"] < cfg.min_families:
            hyp["H1"]["reasons"].append(
                f"{name}: {h1_part['families']} families with complete configs, "
                f"fewer than {cfg.min_families}"
            )

        # H2
        h2_part = _eval_h2(est, cfg)
        hyp["H2"]["components"].append(h2_part["component"])
        if est.k < cfg.min_families:
            hyp["H2"]["reasons"].append(f"{name}: {est.k} families, fewer than {cfg.min_families}")

        # H3
        h3_part = _eval_h3(est, cfg)
        hyp["H3"]["components"].extend(h3_part["components"])
        if est.k < cfg.min_families:
            hyp["H3"]["reasons"].append(f"{name}: {est.k} families, fewer than {cfg.min_families}")
        if all(c["vacuous"] for c in h3_part["components"]):
            hyp["H3"]["reasons"].append(f"{name}: every tolerance level is vacuous")

        # H4
        h4_part = _eval_h4(est, cfg)
        hyp["H4"]["components"].extend(h4_part["components"])
        hyp["H4"]["reasons"].extend(h4_part["opportunity_reasons"])
        if est.k < cfg.min_families:
            hyp["H4"]["reasons"].append(f"{name}: {est.k} families, fewer than {cfg.min_families}")

        # H6a
        h6a_part = _eval_h6a(est, cfg)
        if h6a_part["applicable"]:
            h6a_applicable_estates += 1
            hyp["H6a"]["components"].extend(h6a_part["components"])
            if h6a_part["families"] < cfg.min_families:
                hyp["H6a"]["reasons"].append(
                    f"{name}: {h6a_part['families']} cross-projection families, "
                    f"fewer than {cfg.min_families}"
                )

        ablation_by_estate[name] = evaluate_ablation_ladder(est, cfg)
        stratified_by_estate[name] = _stratified_estate_summary(est, cfg)

    if h6a_applicable_estates == 0:
        hyp["H6a"]["reasons"].append("no estate contains cross-projection configs for H6a")

    for h_id in WAVE1_HYPOTHESES:
        entry = hyp[h_id]
        tested = [c for c in entry["components"] if not c.get("vacuous", False)]
        entry["tested_components"] = len(tested)
        entry["unfavourable"] = any(not c["favourable"] for c in tested)
        entry["p"] = 1.0 if entry["reasons"] else max((float(c["p"]) for c in tested), default=1.0)

    raw_p = {h_id: float(hyp[h_id]["p"]) for h_id in WAVE1_HYPOTHESES}
    adjusted = holm_bonferroni(raw_p)

    for h_id in WAVE1_HYPOTHESES:
        entry = hyp[h_id]
        reasons = list(entry.pop("reasons"))
        unfavourable = bool(entry.pop("unfavourable"))
        entry["p_is_one_because"] = reasons
        entry["adjusted_p"] = adjusted[h_id]
        entry["label"] = _verdict_label(reasons, unfavourable, adjusted[h_id], cfg.familywise_alpha)

    # Pooled activity stratum counts across all estates.
    pooled_strata_counts = {
        STRATUM_ACTIVE: sum(
            int(stratified_by_estate[e][STRATUM_ACTIVE]["configs"]) for e in order
        ),
        STRATUM_DRY_FLAT: sum(
            int(stratified_by_estate[e][STRATUM_DRY_FLAT]["configs"]) for e in order
        ),
    }

    return {
        "schema_version": SCHEMA,
        "primary_outcome": cfg.primary_outcome,
        "bootstrap": {
            "generator": "numpy.random.default_rng",
            "seed": cfg.bootstrap_seed,
            "resamples": cfg.bootstrap_resamples,
            "unit": "family",
            "estates": bootstrap_meta,
        },
        "bounds": {
            "H1": cfg.h1_min_effect,
            "H2": cfg.h2_bound,
            "H3": cfg.h3_bound,
            "H4_in_envelope_coverage": cfg.h2_bound,
            "H4_selectivity": cfg.h4_min_selectivity,
            "H6a_routing": cfg.h6a_min_effect,
            "H6a_coverage": cfg.h2_bound,
        },
        "holm": {
            "familywise_alpha": cfg.familywise_alpha,
            "hypotheses": list(WAVE1_HYPOTHESES),
            "m": len(WAVE1_HYPOTHESES),
            "p": raw_p,
            "adjusted_p": adjusted,
        },
        **hyp,
        "ablation_ladder": {
            "locked_rungs": list(ABLATION_LADDER),
            "per_estate": ablation_by_estate,
        },
        "stratification": {
            "dry_flat_separated": True,
            "flat_std_eps": cfg.flat_std_eps,
            "pooled_config_counts": pooled_strata_counts,
            "per_estate": stratified_by_estate,
        },
    }


__all__ = [
    "ABLATION_BASELINES",
    "ABLATION_LADDER",
    "DEFAULT_FLAT_STD_EPS",
    "INCONCLUSIVE",
    "NOT_SUPPORTED",
    "PRIMARY_RUNG",
    "PROTECTED_STUDY1_DIRS",
    "SCHEMA",
    "STRATUM_ACTIVE",
    "STRATUM_DRY_FLAT",
    "SUPPORTED",
    "Study1ImmutabilityError",
    "Wave1EstateInput",
    "Wave1EvaluationConfig",
    "classify_activity_stratum",
    "evaluate_ablation_ladder",
    "evaluate_wave1_confirmatory",
    "guard_study1_immutability",
    "holm_bonferroni",
    "paired_family_cluster_bootstrap",
    "write_wave1_confirmatory_record",
]
