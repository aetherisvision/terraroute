"""Phase 5, seam (a): the statistics of H1 to H3 of the one confirmatory run, and H4 recorded.

Every number here is read from the frozen preregistration
(``terraroute/data/preregistration/preregistration.json``): ``alpha``, ``analysis``,
``confirmatory_tests``, ``coverage_levels``, ``decision``, ``ladder``, ``metrics``,
``scores.per_estate`` and ``tolerances``. Where the frozen text admits more than one reading,
the dated clarification note of Nov 23, 2026 (``notes/clarifications-2026-11-23.md``) binds:

1. One generator, ``numpy.random.default_rng(analysis.bootstrap_seed)``, created once per call.
   For each estate in ``scores.per_estate`` order the estate's K families, sorted by name, get
   one matrix ``rng.integers(0, K, size=(B, K))``. Every estate's matrix is drawn, in order,
   even below ``min_families`` and on MRMS, where H1 is not declared. K counts every family of
   the estate's rows. An estate missing from the input stops the run before any draw.
2. H2 on MRMS tests the signed locally weighted score ``(error - prediction) / spread`` at or
   below the calibrated value, and only that reading enters Holm. The absolute reading is
   reported as a point estimate with no p-value. Tier A and IMERG use CQR.
3. H1 counts, for ``min_families``, only the families with a complete config. A resample that
   holds no complete config has ``T* = -inf``, so it counts in ``#{T* <= h1_min_effect}`` for
   each comparator and each seed, and is never dropped.

``T*`` of resample ``b`` is the statistic recomputed over all configs of the resampled
families, with repeats: ``(counts @ family_sum) / (counts @ family_n)``, ``counts`` being the
B x K draw counts. A larger-is-better statistic (H1, H2) has ``p = (1 + #{T* <= bound}) /
(B + 1)`` and a smaller-is-better one (H3) has ``p = (1 + #{T* >= bound}) / (B + 1)``.

The H2 and H3 bounds are computed from the document and rounded to 12 places, so that a rate
of exactly 0.15 or a coverage of exactly 0.85 is equal to its bound and not favourable.

The labels follow the frozen precedence: inconclusive with ``p = 1`` (too few families, an
all-vacuous H3 estate), then not supported (a component estimate unfavourable or equal to its
bound), then supported (Holm-adjusted p at most ``familywise_alpha``), else inconclusive. H4 is
recorded and not tested, and is outside the Holm family.

Besides the tests, the output holds what only this run can compute, with no p-values: the
per-family table of H1 gaps and the point estimates of every statistic per stratum.

Rubric element: Model Optimization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from terraroute.study.baselines.physics_rule import complete_configs, score_choice
from terraroute.study.calibration import risk_control
from terraroute.study.calibration.compare import OUTCOME
from terraroute.study.calibration.cqr import conformity_scores
from terraroute.study.features.frame import LadderFrame
from terraroute.study.preregistration import Preregistration

SCHEMA = "terraroute-confirmatory-statistics/1"
BASELINE = "baseline"
EXPECTED_ERROR = "expected_error"
COMPARATORS = (BASELINE, EXPECTED_ERROR)
SUPPORTED = "supported"
NOT_SUPPORTED = "not supported"
INCONCLUSIVE = "inconclusive"
_H2_BOUND = 0.85
_H3_BOUND = 0.15
_PLACES = 12
_KEYS = ("config_id", "family", "split")
_INPUTS = ("method", "semantics")


@dataclass(frozen=True)
class EstateInputs:
    """What the statistics read of one estate.

    ``rows`` are the estate's confirmatory rows pooled over windows, spans and designs.
    ``stratum`` is one descriptive label per row. ``quantiles`` holds the upper-quantile
    prediction in log units per row, one column per tolerance outcome of the estate.
    ``prediction`` and ``spread`` are rung 3's point prediction and its spread floored at
    ``EPSILON["rmse"]``, as ``compare.table_of`` makes them. ``routings`` holds, per config, the
    method chosen by ``"baseline"``, by ``"expected_error"`` and by ``"rung:<seed>"`` for each
    seed of the estate's primary rung, and is empty where H1 is not declared. ``record`` is the
    estate's entry of the Phase 4 record.
    """

    rows: LadderFrame
    stratum: pd.Series
    quantiles: pd.DataFrame
    prediction: pd.Series
    spread: pd.Series
    routings: Mapping[str, pd.Series]
    record: Mapping


# --- the input ---------------------------------------------------------------------------


def _number(value, what: str) -> float:
    """A finite number as it is and ``"inf"`` as infinity, as the Phase 4 record writes them."""
    if isinstance(value, str) and value == "inf":
        return math.inf
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{what} is {value!r}, not a finite number or 'inf'")
    return float(value)


def _bounds(document: Preregistration) -> tuple[float, float, float]:
    tests = document.confirmatory_tests
    h2 = round(1.0 - document.alpha - tests.coverage_margin, _PLACES)
    h3 = round(document.alpha + tests.risk_margin, _PLACES)
    if h2 != _H2_BOUND or h3 != _H3_BOUND:
        raise ValueError(f"the bounds are {h2} and {h3}; the frozen text states 0.85 and 0.15")
    return tests.h1_min_effect, h2, h3


def _check_document(document: Preregistration) -> None:
    if document.analysis.order != "holm" or document.analysis.bootstrap_unit != "family":
        raise ValueError("the analysis is Holm over family resamples")
    if document.confirmatory_tests.holm_family != ("H1", "H2", "H3"):
        raise ValueError("the Holm family is H1, H2 and H3")
    if tuple(document.coverage_levels) != (0.9,):
        raise ValueError("H2 is tested at the one coverage level 0.9")
    if document.confirmatory_tests.h2_unit != "event":
        raise ValueError("H2 is tested at the event unit")


def _routing_names(rung) -> set[str]:
    return {BASELINE, EXPECTED_ERROR, *(f"rung:{seed}" for seed in rung.seeds)}


def _fixed_method(name: str) -> str:
    if not name.startswith("fixed_") or len(name) == len("fixed_"):
        raise ValueError(f"the baseline {name!r} is not a fixed method")
    return name[len("fixed_") :]


def _check_estate(document: Preregistration, estate: str, given: EstateInputs) -> None:
    rows = given.rows
    where = f"estate {estate!r}"
    for table, columns, label in (
        (rows.keys, _KEYS, "keys"),
        (rows.inputs, _INPUTS, "inputs"),
        (rows.outcomes, tuple(document.metrics), "outcomes"),
    ):
        missing = sorted(set(columns) - set(table.columns))
        if missing:
            raise ValueError(f"{where}: the rows' {label} lack {missing}")
    index = rows.keys.index
    if len(index) == 0 or not index.is_unique:
        raise ValueError(f"{where}: the rows are empty or their index repeats")
    for name, part in (
        ("inputs", rows.inputs),
        ("outcomes", rows.outcomes),
        ("stratum", given.stratum),
        ("quantiles", given.quantiles),
        ("prediction", given.prediction),
        ("spread", given.spread),
    ):
        if not part.index.equals(index):
            raise ValueError(f"{where}: {name} is not aligned with the rows' index")
    if rows.keys[["config_id", "family"]].isna().any().any() or given.stratum.isna().any():
        raise ValueError(f"{where}: a config, family or stratum label is missing")
    for column, labels in (("family", rows.keys["family"]), ("stratum", given.stratum)):
        if (labels.groupby(rows.keys["config_id"]).nunique() > 1).any():
            raise ValueError(f"{where}: a config has rows of more than one {column}")
    outcomes = [t.outcome for t in document.tolerances if t.estate == estate]
    if not outcomes or set(given.quantiles.columns) != set(outcomes) or OUTCOME not in outcomes:
        raise ValueError(f"{where}: the quantiles need one column per tolerance outcome")
    if not np.isfinite(given.quantiles.to_numpy(dtype=float)).all():
        raise ValueError(f"{where}: a quantile is not finite")
    if not np.isfinite(given.prediction.to_numpy(dtype=float)).all():
        raise ValueError(f"{where}: a prediction is not finite")
    spread = given.spread.to_numpy(dtype=float)
    if not (np.isfinite(spread).all() and (spread > 0.0).all()):
        raise ValueError(f"{where}: a spread is not positive and finite")
    if rows.outcomes[outcomes].isna().any().any():
        raise ValueError(f"{where}: an outcome is not a number on some rows")
    _check_record(document, estate, given.record)
    _check_routings(document, estate, given)


def _check_record(document: Preregistration, estate: str, record: Mapping) -> None:
    chosen = _chosen(document, estate)
    level = str(document.coverage_levels[0])
    levels = {len(t.levels) for t in document.tolerances if t.estate == estate}
    try:
        corrected = record["corrections"][level][chosen]
        _number(corrected["event"], "the event correction")
        _number(corrected["family"], "the family correction")
        _number(corrected["families"], "the family count")
        margins = [_number(entry["margin"], "a margin") for entry in record["margins"]]
    except (KeyError, TypeError) as missing:
        raise ValueError(f"estate {estate!r}: the Phase 4 record lacks {missing}") from missing
    if len(levels) != 1 or len(margins) != next(iter(levels)):
        raise ValueError(f"estate {estate!r}: the record's margins do not match the tolerances")


def _check_routings(document: Preregistration, estate: str, given: EstateInputs) -> None:
    declared = document.confirmatory_tests.h1_rungs
    routings = dict(given.routings)
    if estate not in declared:
        if routings:
            raise ValueError(f"estate {estate!r}: H1 is not declared, so no routing is given")
        return
    rung = _rung(document, estate)
    if set(routings) != _routing_names(rung):
        raise ValueError(
            f"estate {estate!r}: the routings are {sorted(routings)}, "
            f"not {sorted(_routing_names(rung))}"
        )
    for name, chosen in routings.items():
        try:
            score_choice(given.rows, chosen)
        except ValueError as refusal:
            raise ValueError(f"estate {estate!r}: routing {name!r}: {refusal}") from refusal
    method = _fixed_method(document.ladder.baselines[estate])
    if not (routings[BASELINE] == method).all():
        raise ValueError(f"estate {estate!r}: the baseline routing sends a config past {method}")


def _rung(document: Preregistration, estate: str):
    name = document.confirmatory_tests.h1_rungs[estate]
    rungs = [r for r in document.ladder.rungs if r.name == name]
    if len(rungs) != 1:
        raise ValueError(f"estate {estate!r}: the primary rung {name!r} is not in the ladder")
    return rungs[0]


def _chosen(document: Preregistration, estate: str) -> str:
    chosen = {s.estate: s.chosen for s in document.scores.per_estate}[estate]
    if chosen not in ("cqr", "locally_weighted"):
        raise ValueError(f"estate {estate!r}: H2 has no reading of the score {chosen!r}")
    return chosen


# --- one estate's configs and its resample matrix ----------------------------------------


@dataclass(frozen=True)
class _Estate:
    """An estate's configs in order of first appearance, and what is drawn for it."""

    name: str
    given: EstateInputs
    configs: pd.Index
    families: list[str]
    family_of: np.ndarray  # per config, its position among the sorted families
    stratum_of: np.ndarray  # per config
    counts: np.ndarray  # B x K, how often each family is drawn in each resample

    @property
    def k(self) -> int:
        return len(self.families)


def _per_config(rows: LadderFrame, values: pd.Series) -> pd.Series:
    configs = pd.Index(pd.unique(rows.keys["config_id"]), name="config_id")
    return values.groupby(rows.keys["config_id"]).first().reindex(configs)


def _resolve(name: str, given: EstateInputs, draws: np.ndarray) -> _Estate:
    families = sorted(given.rows.keys["family"].unique())
    configs = pd.Index(pd.unique(given.rows.keys["config_id"]), name="config_id")
    family_of = pd.Index(families).get_indexer(_per_config(given.rows, given.rows.keys["family"]))
    counts = np.zeros(draws.shape, dtype=float)
    np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1.0)
    return _Estate(
        name,
        given,
        configs,
        families,
        family_of,
        _per_config(given.rows, given.stratum.astype(str)).to_numpy(),
        counts,
    )


def _boot(estate: _Estate, values: np.ndarray, member: np.ndarray) -> tuple[np.ndarray, ...]:
    """Per family, the sum of ``values`` and the number of configs over ``member`` configs."""
    family = estate.family_of[member]
    total = np.bincount(family, weights=values[member], minlength=estate.k)
    size = np.bincount(family, minlength=estate.k).astype(float)
    return total, size


def _resampled(estate: _Estate, total: np.ndarray, size: np.ndarray) -> np.ndarray:
    """``T*`` per resample, ``-inf`` where the drawn families hold no config of ``size``."""
    numerator, denominator = estate.counts @ total, estate.counts @ size
    out = np.full(len(denominator), -math.inf)
    held = denominator > 0.0
    out[held] = numerator[held] / denominator[held]
    return out


def _p_up(resampled: np.ndarray, bound: float) -> float:
    """Larger is better: ``(1 + #{T* <= bound}) / (B + 1)``."""
    return float((1 + np.count_nonzero(resampled <= bound)) / (len(resampled) + 1))


def _p_down(resampled: np.ndarray, bound: float) -> float:
    """Smaller is better: ``(1 + #{T* >= bound}) / (B + 1)``."""
    return float((1 + np.count_nonzero(resampled >= bound)) / (len(resampled) + 1))


# --- H1 ----------------------------------------------------------------------------------


def _chosen_rmse(rows: LadderFrame, chosen: pd.Series, configs: pd.Index) -> np.ndarray:
    """The rmse of the method ``chosen`` names for each config, in ``configs`` order."""
    config = rows.keys["config_id"]
    picked = rows.inputs["method"] == config.map(chosen)
    return rows.outcomes["rmse"][picked].set_axis(config[picked]).reindex(configs).to_numpy()


def _h1(document: Preregistration, estate: _Estate) -> dict:
    tests = document.confirmatory_tests
    rung = _rung(document, estate.name)
    rows = estate.given.rows
    routings = estate.given.routings
    complete = pd.Index(complete_configs(rows).keys["config_id"].unique())
    member = estate.configs.isin(complete)
    families_with = len(np.unique(estate.family_of[member]))
    seeds = list(rung.seeds)
    primary = {s: _chosen_rmse(rows, routings[f"rung:{s}"], estate.configs) for s in seeds}
    bound = tests.h1_min_effect
    components, table, by_config = [], {}, {}
    for comparator in COMPARATORS:
        other = _chosen_rmse(rows, routings[comparator], estate.configs)
        per_seed = {s: other - primary[s] for s in seeds}
        by_config[comparator] = np.mean([per_seed[s] for s in seeds], axis=0)
        sums = {s: _boot(estate, per_seed[s], member) for s in seeds}
        size = sums[seeds[0]][1]
        resampled = np.mean([_resampled(estate, sums[s][0], size) for s in seeds], axis=0)
        point = {s: _point(sums[s][0], size) for s in seeds}
        estimate = None if size.sum() == 0.0 else float(np.mean(list(point.values())))
        p = _p_up(resampled, bound)
        components.append(
            {
                "estate": estate.name,
                "comparator": comparator,
                "rung": rung.name,
                "estimate": estimate,
                "bound": bound,
                "favourable": estimate is not None and estimate > bound,
                "p": p,
                "per_seed_estimates": {str(s): point[s] for s in seeds},
                "complete_configs": int(member.sum()),
                "families_with_a_complete_config": families_with,
                "resamples_without_a_complete_config": int(np.isneginf(resampled).sum()),
            }
        )
        table[comparator] = _family_gaps(sums, size)
    names = estate.families
    family_table = [
        {
            "family": names[i],
            "complete_configs": int(size[i]),
            **{c: table[c][i] for c in COMPARATORS},
        }
        for i in range(estate.k)
    ]
    strata = {}
    for label in sorted({str(x) for x in estate.stratum_of}):
        here = member & (estate.stratum_of == label)
        strata[label] = {
            "complete_configs": int(here.sum()),
            **{c: float(by_config[c][here].mean()) if here.any() else None for c in COMPARATORS},
        }
    return {
        "components": components,
        "family_table": family_table,
        "families": families_with,
        "strata": strata,
    }


def _point(total: np.ndarray, size: np.ndarray) -> float | None:
    return None if size.sum() == 0.0 else float(total.sum() / size.sum())


def _family_gaps(sums: dict, size: np.ndarray) -> list[float | None]:
    out = []
    for i in range(len(size)):
        if size[i] == 0.0:
            out.append(None)
        else:
            out.append(float(np.mean([total[i] / size[i] for total, _ in sums.values()])))
    return out


# --- H2 ----------------------------------------------------------------------------------


def _row_scores(document: Preregistration, estate: _Estate) -> dict[str, pd.Series]:
    """Per row, the score the estate's chosen score reads; MRMS also has the absolute one."""
    given = estate.given
    rows = given.rows
    error = rows.outcomes[OUTCOME].astype(float)
    if _chosen(document, estate.name) == "cqr":
        values = conformity_scores(
            errors=error,
            quantiles=given.quantiles[OUTCOME],
            unit_ids=rows.keys["config_id"],
            epsilon=document.metrics[OUTCOME],
        )
        return {"signed": pd.Series(values, index=rows.keys.index)}
    signed = (error - given.prediction) / given.spread
    return {"signed": signed, "absolute": signed.abs()}


def _covered(estate: _Estate, score: pd.Series, value: float) -> np.ndarray:
    """Per config, 1.0 when every one of its rows has a score at or below ``value``."""
    config = estate.given.rows.keys["config_id"]
    inside = pd.Series(score.to_numpy() <= value, index=config.index)
    return inside.groupby(config).all().reindex(estate.configs).to_numpy(dtype=float)


def _h2(document: Preregistration, estate: _Estate, bound: float) -> dict:
    record = estate.given.record
    chosen = _chosen(document, estate.name)
    level = str(document.coverage_levels[0])
    entry = record["corrections"][level][chosen]
    value = _number(entry["event"], "the event correction")
    scores = _row_scores(document, estate)
    everything = np.ones(len(estate.configs), dtype=bool)
    covered = {name: _covered(estate, score, value) for name, score in scores.items()}
    total, size = _boot(estate, covered["signed"], everything)
    resampled = _resampled(estate, total, size)
    estimate = float(covered["signed"].mean())
    component = {
        "estate": estate.name,
        "score": chosen,
        "reading": "signed",
        "calibrated_value": entry["event"],
        "estimate": estimate,
        "bound": bound,
        "favourable": estimate > bound,
        "p": _p_up(resampled, bound),
        "configs": len(estate.configs),
        "families": estate.k,
    }
    reported = {
        "family_unit": {
            "value": entry["family"],
            "families": entry["families"],
            "tested": False,
        }
    }
    if "absolute" in covered:
        reported["absolute_reading"] = {
            "estimate": float(covered["absolute"].mean()),
            "p": None,
            "tested": False,
        }
    return {"component": component, "reported": reported, "covered": covered["signed"]}


# --- H3 ----------------------------------------------------------------------------------


def _decision_inputs(document: Preregistration, estate: _Estate) -> dict:
    """The inputs of the decision rule, built as ``calibration.run._margins`` builds them."""
    given = estate.given
    rows = given.rows
    tolerances = [t for t in document.tolerances if t.estate == estate.name]
    outcomes = [t.outcome for t in tolerances]
    quantiles = given.quantiles[outcomes]
    semantics = rows.inputs["semantics"].astype(str)
    applicable = pd.DataFrame(
        {t.outcome: semantics.isin(t.semantics) if t.semantics else True for t in tolerances},
        index=rows.inputs.index,
    ).astype(bool)
    order = {method: rank for rank, method in enumerate(document.decision.cost_order)}
    methods = rows.inputs["method"].astype(str)
    if not set(methods) <= set(order):
        raise ValueError(f"methods {sorted(set(methods) - set(order))} have no place in the cost")
    return {
        "tolerances": tolerances,
        "outcomes": outcomes,
        "quantiles": quantiles,
        "applicable": applicable,
        "cost": methods.map(order).to_numpy(),
    }


def _by_config(estate: _Estate, losses: np.ndarray, event_ids: pd.Index) -> np.ndarray:
    """The per-event losses, keyed by their event id and put in ``estate.configs`` order."""
    keyed = pd.Series(losses, index=pd.Index(event_ids))
    if len(keyed) != len(losses) or set(keyed.index) != set(estate.configs):
        raise ValueError(
            f"estate {estate.name!r}: the events of the losses are not the estate's configs"
        )
    return keyed.reindex(estate.configs).to_numpy()


def _h3(document: Preregistration, estate: _Estate, bound: float) -> dict:
    rows = estate.given.rows
    shared = _decision_inputs(document, estate)
    tolerances, outcomes = shared["tolerances"], shared["outcomes"]
    events = rows.keys["config_id"].to_numpy()
    codes, uniques = pd.factorize(events)
    margins = estate.given.record["margins"]
    minimum = document.confirmatory_tests.min_execution_share
    everything = np.ones(len(estate.configs), dtype=bool)
    levels, rates = [], []
    for level, entry in enumerate(margins):
        margin = _number(entry["margin"], "a margin")
        at_level = {t.outcome: t.levels[level] for t in tolerances}
        headroom = risk_control.headroom(
            quantiles=shared["quantiles"],
            tolerances=at_level,
            epsilons={o: document.metrics[o] for o in outcomes},
            applicable=shared["applicable"],
        )
        supported = np.bincount(codes, weights=(headroom > margin).astype(float)) > 0.0
        share = float(supported.mean())
        reasons = []
        if math.isinf(margin):
            reasons.append("the margin is infinite")
        if share < minimum:
            reasons.append(f"the execution share {share} is below {minimum}")
        component = {
            "estate": estate.name,
            "level": level,
            "tolerances": at_level,
            "margin": entry["margin"],
            "execution_share": share,
            "vacuous": bool(reasons),
            "vacuous_reasons": reasons,
            "bound": bound,
            "events": len(estate.configs),
            "families": estate.k,
        }
        if math.isinf(margin):
            component.update(estimate=None, favourable=False, p=None)
            rates.append(None)
        else:
            breaks = risk_control.breaks_tolerance(
                errors=rows.outcomes[outcomes],
                tolerances=at_level,
                applicable=shared["applicable"],
            )
            by_event = risk_control.raw_event_losses(
                headroom=headroom,
                breaks=breaks,
                cost=shared["cost"],
                event_ids=events,
                margins=np.array([margin]),
            )[:, 0]
            loss = _by_config(estate, by_event, uniques)
            total, size = _boot(estate, loss, everything)
            resampled = _resampled(estate, total, size)
            estimate = float(loss.mean())
            component.update(
                estimate=estimate,
                favourable=estimate < bound,
                p=_p_down(resampled, bound),
            )
            rates.append(loss)
        levels.append(component)
    return {"components": levels, "losses": rates}


# --- the labels and Holm -----------------------------------------------------------------


def _holm(ps: Mapping[str, float]) -> dict[str, float]:
    """``min(1, max_{j<=i} (m - j + 1) p_(j))`` over the sorted p-values, per hypothesis."""
    ordered = sorted(ps, key=lambda name: ps[name])  # equal p-values keep the document's order
    m = len(ordered)
    adjusted, running = {}, 0.0
    for j, name in enumerate(ordered):
        running = max(running, (m - j) * ps[name])
        adjusted[name] = min(1.0, running)
    return adjusted


def _label(reasons: list[str], unfavourable: bool, adjusted: float, alpha: float) -> str:
    if reasons:
        return INCONCLUSIVE
    if unfavourable:
        return NOT_SUPPORTED
    return SUPPORTED if adjusted <= alpha else INCONCLUSIVE


# --- strata ------------------------------------------------------------------------------


def _strata(estate: _Estate, h1: dict | None, h2: dict, h3: dict) -> dict:
    out = {}
    for label in sorted({str(x) for x in estate.stratum_of}):
        here = estate.stratum_of == label
        entry = {
            "configs": int(here.sum()),
            "H2_coverage": float(h2["covered"][here].mean()),
            "H3_rates": {},
        }
        for component, loss in zip(h3["components"], h3["losses"], strict=True):
            entry["H3_rates"][str(component["level"])] = (
                None if loss is None else float(loss[here].mean())
            )
        if h1 is not None:
            entry["H1_gaps"] = h1[label]
        out[label] = entry
    return out


# --- the entry point ---------------------------------------------------------------------


def statistics(preregistration: Preregistration, inputs: Mapping[str, EstateInputs]) -> dict:
    """The statistics of H1 to H3, Holm over them, and H4 recorded and not tested.

    Raises ``ValueError`` before any draw when the input does not match the preregistration.
    The result is plain JSON: infinite values are the string ``"inf"``.
    """
    document = preregistration
    _check_document(document)
    h1_bound, h2_bound, h3_bound = _bounds(document)
    order = [s.estate for s in document.scores.per_estate]
    missing = [estate for estate in order if estate not in inputs]
    if missing:
        raise ValueError(f"the input lacks the estates {missing}; the run stops before any draw")
    stray = sorted(set(inputs) - set(order))
    if stray:
        raise ValueError(f"the input holds estates {stray} that scores.per_estate does not name")
    declared = set(document.confirmatory_tests.h1_rungs)
    if not declared <= set(order):
        raise ValueError(f"H1 is declared on estates {sorted(declared - set(order))} with no score")
    for estate in order:
        _check_estate(document, estate, inputs[estate])

    resamples = document.analysis.bootstrap_resamples
    rng = np.random.default_rng(document.analysis.bootstrap_seed)
    estates, bootstrap = {}, []
    for position, name in enumerate(order):
        families = sorted(inputs[name].rows.keys["family"].unique())
        draws = rng.integers(0, len(families), size=(resamples, len(families)))
        estates[name] = _resolve(name, inputs[name], draws)
        bootstrap.append(
            {
                "estate": name,
                "draw_order": position,
                "families": len(families),
                "shape": [resamples, len(families)],
            }
        )

    minimum = document.confirmatory_tests.min_families
    alpha = document.confirmatory_tests.familywise_alpha
    h1, h2, h3 = ({"components": [], "reasons": []} for _ in range(3))
    families_table, strata = {}, {}
    for name in order:
        estate = estates[name]
        h1_strata = None
        if name in declared:
            part = _h1(document, estate)
            h1["components"] += part["components"]
            families_table[name] = part["family_table"]
            h1_strata = part["strata"]
            if part["families"] < minimum:
                h1["reasons"].append(
                    f"{name}: {part['families']} families have a complete config, "
                    f"fewer than {minimum}"
                )
        two = _h2(document, estate, h2_bound)
        h2["components"].append(two["component"])
        h2.setdefault("reported", {})[name] = two["reported"]
        if estate.k < minimum:
            h2["reasons"].append(f"{name}: {estate.k} families, fewer than {minimum}")
        three = _h3(document, estate, h3_bound)
        h3["components"] += three["components"]
        if estate.k < minimum:
            h3["reasons"].append(f"{name}: {estate.k} families, fewer than {minimum}")
        if all(c["vacuous"] for c in three["components"]):
            h3["reasons"].append(f"{name}: every level is vacuous")
        strata[name] = _strata(estate, h1_strata, two, three)

    results = {"H1": h1, "H2": h2, "H3": h3}
    for hypothesis in results.values():
        tested = [c for c in hypothesis["components"] if not c.get("vacuous", False)]
        hypothesis["tested_components"] = len(tested)
        hypothesis["unfavourable"] = any(not c["favourable"] for c in tested)
        hypothesis["p"] = (
            1.0
            if hypothesis["reasons"]
            else max((c["p"] for c in tested), default=1.0)
        )
    adjusted = _holm({k: v["p"] for k, v in results.items()})
    for name, hypothesis in results.items():
        hypothesis["p_is_one_because"] = list(hypothesis.pop("reasons"))
        hypothesis["adjusted_p"] = adjusted[name]
        hypothesis["label"] = _label(
            hypothesis["p_is_one_because"], hypothesis.pop("unfavourable"), adjusted[name], alpha
        )

    return {
        "schema_version": SCHEMA,
        "bootstrap": {
            "generator": "numpy.random.default_rng",
            "seed": document.analysis.bootstrap_seed,
            "resamples": resamples,
            "unit": document.analysis.bootstrap_unit,
            "estates": bootstrap,
        },
        "bounds": {"H1": h1_bound, "H2": h2_bound, "H3": h3_bound},
        "holm": {
            "familywise_alpha": alpha,
            "m": len(results),
            "p": {k: v["p"] for k, v in results.items()},
            "adjusted_p": adjusted,
        },
        **results,
        "H4": {
            "tested": False,
            "statistic": document.hypotheses[3].statistic,
            "in_holm_family": False,
        },
        "descriptive": {
            "note": "no p-values; point estimates only",
            "H1_family_table": families_table,
            "strata": strata,
        },
    }
