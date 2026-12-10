"""Item 7: the one-pass, run-once test-open evaluation. NEVER call this in a
development session -- the untouched test split opens exactly once, on
Marston's explicit go-ahead (docs/ROADMAP.md M4 🔒).

``check_test_open_allowed`` is factored out from :func:`run_test_open` so
every refusal path is testable on its own, with a ``tmp_path`` that never
exists, without this module ever loading Tier A's manufactured benchmark or
opening a single Tier B ``.nc`` pair file. All four refusal conditions
(threshold frozen, ``--i-am-the-owner`` passed, ``--out-dir`` does not
already exist, and -- Fable review item 10, 2026-09-03 -- the persistent
open-once sentinel does not already record a first pass) are checked before
anything else runs.

Rubric element: Model/Pipeline Analysis and Discussion.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from terraroute.applicability import ApplicabilityModel
from terraroute.benchmark_store import (
    load_manufactured_benchmark,
    save_manufactured_benchmark,
)
from terraroute.budgets import add_joint_pass
from terraroute.data.family_split import read_event_index, tierb_family_key
from terraroute.evaluation import (
    BASELINE_SELECTION,
    _event_block_bootstrap_interval,
    evaluate_baselines,
    evaluate_outcome_predictions,
    evaluate_routing,
    event_interval_coverage,
    expected_calibration_error,
    hierarchical_lookup,
    sbs_vbs_gap_closed,
    select_strongest_baseline,
)
from terraroute.frozen import FROZEN, frozen_summary
from terraroute.manufactured import make_manufactured_plan_outcomes
from terraroute.model import TerraRouteConfig, TerraRouteModel
from terraroute.opportunity import (
    DecisionValueConfig,
    assess_decision_value,
    compare_router_with_baseline,
    compare_router_with_fixed,
)
from terraroute.split import split_by_event, subdivide_train_events
from terraroute.tierb_budgets import (
    TIERB_REGISTERED_BUDGETS,
    add_tierb_accuracy_scale,
    add_tierb_joint_pass,
    load_tierb_pair_arrays,
)
from terraroute.tierb_cnn import TierBCNNModel
from terraroute.tierb_data import (
    TIERB_NUMERIC_FEATURES,
    TIERB_ROUTING_CATEGORICAL_FEATURES,
    load_tierb_estate,
)
from terraroute.tierb_gam import TierBGAModel
from terraroute.tierb_gb import TierBGBModel
from terraroute.tierb_policy import (
    evaluate_tierb_routing,
    evaluate_tierb_violations,
    route_with_applicability,
    tierb_physics_rule,
)
from terraroute.verdicts import tier_a_verdicts, tier_b_product_verdicts

_SECOND_LOOK_LOOKUP_MIN_GROUP_SIZE = 3

_TIERB_LOOKUP_KEY_LEVELS: tuple[tuple[str, ...], ...] = (
    ("method", "region", "resolution_ratio"),
    ("method", "resolution_ratio"),
    ("method",),
)

# Configurable so tests can point at a tmp_path and never touch the real one.
DEFAULT_SENTINEL_PATH = Path("runs/.test-open-sentinel.json")


def _read_sentinel(sentinel_path: Path) -> dict:
    """The open-once sentinel's current contents, or ``{}`` if it does not exist yet."""
    if not sentinel_path.is_file():
        return {}
    return json.loads(sentinel_path.read_text())


def _write_sentinel(sentinel_path: Path, data: dict) -> None:
    sentinel_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel_path.write_text(json.dumps(data, indent=2))


def _record_sentinel_first_pass(sentinel_path: Path, out_dir: Path, run_date: date) -> dict:
    """Record a first pass in the sentinel, called only after a first pass
    has actually completed. Returns the updated sentinel contents."""
    sentinel = _read_sentinel(sentinel_path)
    sentinel["first_pass"] = {"run_date": run_date.isoformat(), "out_dir": str(out_dir)}
    _write_sentinel(sentinel_path, sentinel)
    return sentinel


def _record_sentinel_second_look(sentinel_path: Path, out_dir: Path, run_date: date) -> dict:
    """Append to the sentinel's second-look counter/log. Returns the updated
    sentinel contents."""
    sentinel = _read_sentinel(sentinel_path)
    sentinel["second_look_count"] = int(sentinel.get("second_look_count", 0)) + 1
    looks = sentinel.setdefault("second_looks", [])
    looks.append({"run_date": run_date.isoformat(), "out_dir": str(out_dir)})
    _write_sentinel(sentinel_path, sentinel)
    return sentinel


def _record_sentinel_corrected_pass(sentinel_path: Path, out_dir: Path, run_date: date) -> dict:
    """Append to the sentinel's corrected-pass counter/log. Returns the updated
    sentinel contents."""
    sentinel = _read_sentinel(sentinel_path)
    sentinel["corrected_passes"] = int(sentinel.get("corrected_passes", 0)) + 1
    passes = sentinel.setdefault("corrected_pass_log", [])
    passes.append({"run_date": run_date.isoformat(), "out_dir": str(out_dir)})
    _write_sentinel(sentinel_path, sentinel)
    return sentinel


def check_test_open_allowed(
    out_dir: Path,
    *,
    i_am_the_owner: bool,
    second_look: bool = False,
    sentinel_path: str | Path = DEFAULT_SENTINEL_PATH,
    corrected_pass: bool = False,
) -> None:
    """Every refusal check ``terraroute-test-open`` must pass, checked before
    anything is loaded. Raises ``SystemExit`` with a human-readable reason.

    ``second_look`` does not relax any condition -- a disclosed second pass
    still requires the threshold to be frozen, ``--i-am-the-owner``, and a
    fresh ``--out-dir`` (a second look gets its own new directory, never the
    first pass's own ``runs/test-open-2026-09-03/``). It is accepted here
    only so the refusal message can name which mode is being refused.

    ``sentinel_path`` (Fable review item 10, 2026-09-03): a persistent
    open-once sentinel, JSON at ``sentinel_path`` (default
    ``runs/.test-open-sentinel.json``, overridable so a test never touches
    the real one -- see :func:`run_test_open`, which is the only place the
    sentinel is ever written). A first-pass attempt (``second_look=False``)
    refuses while the sentinel already records one; a second look is never
    refused on the sentinel's account -- an already-open test split is
    exactly the situation a disclosed second look is for. This check is
    read-only: nothing here ever writes the sentinel.
    """

    if not FROZEN.test_open_allowed():
        raise SystemExit(
            "terraroute-test-open refuses: FROZEN.h4_probability_threshold is "
            "still None -- run terraroute-select-threshold and record the "
            "chosen value in terraroute/frozen.py by hand "
            "before the test split may open"
        )
    if not i_am_the_owner:
        raise SystemExit(
            "terraroute-test-open refuses without --i-am-the-owner: the "
            "untouched test set opens exactly once, on Marston's explicit "
            "go-ahead (docs/ROADMAP.md M4)"
        )
    if out_dir.exists():
        mode = (
            "corrected-pass" if corrected_pass else ("second-look" if second_look else "test-open")
        )
        raise SystemExit(
            f"terraroute-test-open refuses ({mode}): --out-dir already exists "
            f"({out_dir}) -- the test split opens exactly once (a second look "
            "included); point at a fresh directory"
        )
    sentinel = _read_sentinel(Path(sentinel_path))
    if corrected_pass and sentinel.get("first_pass") is None:
        raise SystemExit(
            "terraroute-test-open refuses (corrected-pass): the open-once "
            f"sentinel at {sentinel_path} records no first pass -- a corrected "
            "pass re-scores an already-opened test split and is never a first look"
        )
    if not second_look and not corrected_pass and sentinel.get("first_pass") is not None:
        raise SystemExit(
            "terraroute-test-open refuses: the open-once sentinel at "
            f"{sentinel_path} already records a first pass "
            f"({sentinel['first_pass']}) -- the test split opens exactly "
            "once; pass --second-look for a disclosed second pass"
        )


def run_test_open(
    out_dir: str | Path,
    *,
    mrms_export_dir: str | Path,
    imerg_export_dir: str | Path,
    i_am_the_owner: bool,
    seed: int = 0,
    n_events: int = 2500,
    validation_fraction: float = 0.25,
    second_look: bool = False,
    sentinel_path: str | Path = DEFAULT_SENTINEL_PATH,
    run_date: date | None = None,
    benchmark_path: str | Path | None = None,
    corrected_pass: bool = False,
) -> dict:
    """Evaluate every H1-H4 gate at the frozen thresholds, in a single pass.

    ``corrected_pass=True`` (owner-authorized 2026-09-03, after a Fable code
    review found five evaluation defects in the first pass and second look)
    runs :func:`_run_corrected_pass`: the full first-pass computation AND the
    second-look computations, with the corrected metrics, over the same
    frozen test rows, reusing ONE persisted Tier A benchmark frame. It is
    never a first look: it refuses unless the sentinel already records a
    first pass, writes ``corrected_pass_disclosure.txt`` before any data
    load, and increments the sentinel's ``corrected_passes`` counter.

    Refuses (:func:`check_test_open_allowed`) before touching any data.
    Writes ``frozen_summary.json`` and ``prior_exposure_note.txt`` into
    ``out_dir`` first, then Tier A (the manufactured benchmark -- see
    ``benchmark_path`` below) and Tier B (each real product's export, loaded
    with ``include_test=True``), and finally the combined
    ``test_open_report.json``. Records the pass in the open-once sentinel
    (:func:`_record_sentinel_first_pass`/:func:`_record_sentinel_second_look`,
    Fable review item 10, 2026-09-03) only after it actually completes.

    ``benchmark_path`` (Fable review item 5, 2026-09-03), when given, loads
    the Tier A manufactured benchmark from there
    (:func:`benchmark_store.load_manufactured_benchmark`) instead of
    regenerating it -- ``cold_latency_s`` is measured wall-clock, so a fresh
    generation is not bit-reproducible even at the same ``seed``. Omitted
    (the default), a fresh benchmark is generated with the same
    train/validation/calibration/test split the frozen threshold was chosen
    on, and saved to ``<out_dir>/manufactured_benchmark.arrow`` so the exact
    frame this run scored is available to a later pass.

    ``run_date`` (Fable review item 10, 2026-09-03) sets the disclosure date
    recorded in a second look's ``second_look_disclosure.txt``/
    ``second_look_report.json`` and in the sentinel; defaults to today.

    ``second_look=True`` runs a narrower, disclosed second pass instead
    (:func:`_run_second_look`): the one-time 2026-09-03 test open
    (``runs/test-open-2026-09-03/test_open_report.json``, left untouched)
    did not produce the Tier A whole-family holdout (H3) or the Tier B H1
    statistic the proposal names (the first pass now computes Tier B H1
    itself, from the same predictions it already makes for routing -- see
    ``_run_tier_b_product`` -- but this mode is kept for the record and for
    the still-missing Tier A H3). This mode computes only those two
    statistics, over the same frozen test rows, and writes a disclosure
    file first -- it never re-touches or recomputes the first pass's own
    report. Every refusal condition in :func:`check_test_open_allowed`
    still applies unchanged, ``--out-dir`` included: point a second look at
    its own fresh directory, never at ``runs/test-open-2026-09-03/``.
    """
    out_path = Path(out_dir)
    if second_look and corrected_pass:
        raise ValueError("second_look and corrected_pass are mutually exclusive modes")
    check_test_open_allowed(
        out_path,
        i_am_the_owner=i_am_the_owner,
        second_look=second_look,
        sentinel_path=sentinel_path,
        corrected_pass=corrected_pass,
    )
    run_date = run_date or date.today()

    if corrected_pass:
        result = _run_corrected_pass(
            out_path,
            mrms_export_dir=mrms_export_dir,
            imerg_export_dir=imerg_export_dir,
            seed=seed,
            n_events=n_events,
            validation_fraction=validation_fraction,
            run_date=run_date,
            benchmark_path=benchmark_path,
        )
        _record_sentinel_corrected_pass(Path(sentinel_path), out_path, run_date)
        return result

    if second_look:
        result = _run_second_look(
            out_path,
            mrms_export_dir=mrms_export_dir,
            imerg_export_dir=imerg_export_dir,
            seed=seed,
            n_events=n_events,
            validation_fraction=validation_fraction,
            run_date=run_date,
        )
        _record_sentinel_second_look(Path(sentinel_path), out_path, run_date)
        return result

    out_path.mkdir(parents=True)
    (out_path / "frozen_summary.json").write_text(json.dumps(frozen_summary(), indent=2))
    (out_path / "prior_exposure_note.txt").write_text(FROZEN.test_open_note)

    save_benchmark_path = (
        None if benchmark_path is not None else out_path / "manufactured_benchmark.arrow"
    )
    tier_a = _run_tier_a(
        seed=seed,
        n_events=n_events,
        validation_fraction=validation_fraction,
        benchmark_path=benchmark_path,
        save_benchmark_path=save_benchmark_path,
    )
    tier_b = {
        product: _run_tier_b_product(product, export_dir, seed=seed, out_dir=out_path)
        for product, export_dir in (
            ("mrms", mrms_export_dir),
            ("imerg", imerg_export_dir),
        )
    }

    report = {"frozen": frozen_summary(), "tier_a": tier_a, "tier_b": tier_b}
    (out_path / "test_open_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    _record_sentinel_first_pass(Path(sentinel_path), out_path, run_date)
    return report


def _run_tier_a(
    *,
    seed: int,
    n_events: int,
    validation_fraction: float,
    benchmark_path: str | Path | None = None,
    save_benchmark_path: str | Path | None = None,
) -> dict:
    threshold = FROZEN.h4_probability_threshold
    if threshold is None:
        raise ValueError("h4_probability_threshold must be frozen before Tier A test evaluation")

    if benchmark_path is not None:
        outcomes = load_manufactured_benchmark(benchmark_path)
    else:
        outcomes = make_manufactured_plan_outcomes(
            n_events=n_events, seed=seed, budgets=FROZEN.tier_a_budgets
        )
        if save_benchmark_path is not None:
            save_manufactured_benchmark(outcomes, save_benchmark_path, n_events=n_events, seed=seed)
    training, calibration, test = split_by_event(outcomes, seed=seed)
    reduced_train, validation = subdivide_train_events(
        training, seed=seed, validation_fraction=validation_fraction
    )

    decision_value_validation = assess_decision_value(
        reduced_train, validation, DecisionValueConfig(seed=seed)
    )

    model = TerraRouteModel.fit(
        reduced_train,
        calibration,
        TerraRouteConfig(random_state=seed, probability_threshold=threshold),
        applicability_fit_split=FROZEN.tier_a_applicability_fit_split,
    )
    predictions = model.predict(test)

    routing_summary, decisions = evaluate_routing(predictions, test, threshold)
    outcome_prediction = evaluate_outcome_predictions(
        reduced_train, predictions, test, validation=validation, seed=seed
    )
    baselines = evaluate_baselines(reduced_train, test)
    gap_closed = sbs_vbs_gap_closed(routing_summary, baselines)
    paired_single_best = compare_router_with_fixed(
        reduced_train, predictions, test, threshold, seed=seed
    )
    paired_incumbent = compare_router_with_baseline(
        reduced_train,
        predictions,
        test,
        threshold,
        baseline="deterministic_incumbent",
        seed=seed,
    )

    h2 = _tier_a_h2(predictions, test)
    # Applicability is scored once per event and broadcast to every one of
    # that event's candidate rows (model.py::TerraRouteModel.predict) --
    # counting over every row over-counts each event by its number of
    # candidate methods. Dedup by event_id first (Fable review item 10,
    # 2026-09-03), matching tier_a_family_holdout's own identical dedup.
    applicability_events = predictions.drop_duplicates(subset="event_id")
    applicability_counts = {
        str(key): int(value)
        for key, value in applicability_events["applicability"].value_counts().items()
    }

    report = {
        "n_train_events": int(reduced_train["event_id"].nunique()),
        "n_validation_events": int(validation["event_id"].nunique()),
        "n_calibration_events": int(calibration["event_id"].nunique()),
        "n_test_events": int(test["event_id"].nunique()),
        "applicability_fit_split": model.applicability_fit_split,
        "decision_value_validation": {
            key: value for key, value in decision_value_validation.items() if key != "event_records"
        },
        "h1_outcome_prediction": outcome_prediction,
        "h2": h2,
        "h4_probability_threshold": threshold,
        "routing": routing_summary,
        "decisions": decisions,
        "paired_single_best": {
            key: value for key, value in paired_single_best.items() if key != "event_records"
        },
        "paired_deterministic_incumbent": {
            key: value for key, value in paired_incumbent.items() if key != "event_records"
        },
        "baselines": baselines,
        "sbs_vbs_gap_closed": gap_closed,
        "applicability_counts": applicability_counts,
    }
    report["verdicts"] = tier_a_verdicts(report, frozen=FROZEN)
    return report


def _tier_a_h2(predictions: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Tier A's H2 report.

    Fable review item 1, 2026-09-03 (unit mismatch): the conformal radius is
    calibrated per event (the max residual over that event's own candidate
    rows -- model.py's ``TerraRouteModel.fit``), so the frozen 0.85-0.95
    band applies to *event*-level coverage (every one of an event's rows
    covered), not a per-row average. ``overall_interval_coverage``/
    ``by_family_interval_coverage`` are kept, unchanged, as the plain
    per-row figures they always were (existing consumers, e.g.
    ``report_figures.py``, read them that way); ``interval_coverage_event``/
    ``interval_coverage_row`` (overall) and each family's own entry in
    ``by_family_interval_coverage_detail`` report BOTH units side by side,
    with ``interval_coverage_event`` being the one the frozen band actually
    applies to.
    """
    observed = add_joint_pass(test)
    merged = predictions.merge(
        observed[["event_id", "plan_id", "joint_pass", "accuracy_error", "source_family"]],
        on=["event_id", "plan_id"],
        validate="one_to_one",
    )
    eligible = merged.loc[merged["eligible"].astype(bool)]
    covered = (eligible["accuracy_error"] >= eligible["accuracy_interval_lower"]) & (
        eligible["accuracy_error"] <= eligible["accuracy_interval_upper"]
    )
    overall_row = float(covered.mean())
    overall_event = event_interval_coverage(covered, eligible["event_id"])

    by_family_row: dict[str, float] = {}
    by_family_detail: dict[str, dict] = {}
    for family, group in eligible.groupby("source_family"):
        family_covered = covered.loc[group.index]
        row_value = float(family_covered.mean())
        event_value = event_interval_coverage(family_covered, group["event_id"])
        by_family_row[str(family)] = row_value
        by_family_detail[str(family)] = {
            "interval_coverage_row": row_value,
            "interval_coverage_event": event_value,
        }

    ece = expected_calibration_error(
        eligible["joint_pass_probability"].to_numpy(dtype=float),
        eligible["joint_pass"].to_numpy(dtype=bool),
        n_bins=10,
    )
    return {
        "overall_interval_coverage": overall_row,
        "by_family_interval_coverage": by_family_row,
        "interval_coverage_row": overall_row,
        "interval_coverage_event": overall_event,
        "by_family_interval_coverage_detail": by_family_detail,
        "ece_joint_pass_probability": ece,
        "target_overall_coverage_band": list(FROZEN.h2_overall_coverage),
        "target_group_coverage_band": list(FROZEN.h2_group_coverage),
        "target_ece_max": FROZEN.h2_ece_max,
    }


def _run_tier_b_product(
    product: str, export_dir: str | Path, *, seed: int, out_dir: str | Path | None = None
) -> dict:
    """One Tier B product's first-pass report.

    Fable review item 9, 2026-09-03 (resource use): every pair file under
    ``export_dir/pairs`` is opened exactly once for this whole function --
    :func:`tierb_budgets.load_tierb_pair_arrays` reads ``fine_truth``/
    ``mask``/``coarse`` together, feeding both
    :func:`tierb_budgets.add_tierb_accuracy_scale` (``pair_arrays=``) and
    the CNN's ``fit``/``predict`` (``coarse_fields=``), instead of each
    opening the same files separately. Each rung's ``predict`` is likewise
    called exactly once; routing is derived from that same predictions
    frame via each model's ``route_from_predictions`` classmethod
    (``tierb_gam.TierBGAModel``/``tierb_gb.TierBGBModel``/
    ``tierb_cnn.TierBCNNModel``), and interval coverage and the Tier B H1
    statistic below both reuse it too, rather than predicting again.
    """
    export_dir = Path(export_dir)
    estate = load_tierb_estate(export_dir, include_test=True)
    pair_arrays = load_tierb_pair_arrays(export_dir, estate["config_id"].unique())
    scaled = add_tierb_accuracy_scale(estate, export_dir, pair_arrays=pair_arrays)
    # Fable review item 3, 2026-09-03: product resolved from event_index.json's
    # structured field, not parsed out of config_id text.
    scored = add_tierb_joint_pass(scaled, export_dir=export_dir)

    train = scored.loc[scored["split"] == "train"].reset_index(drop=True)
    validation = scored.loc[scored["split"] == "validation"].reset_index(drop=True)
    calibration = scored.loc[scored["split"] == "calibration"].reset_index(drop=True)
    test = scored.loc[scored["split"] == "test"].reset_index(drop=True)
    if train.empty or validation.empty or calibration.empty or test.empty:
        raise ValueError(
            f"{product}: train/validation/calibration/test must all be non-empty "
            "after splitting -- did terraroute-freeze-validation run against this "
            "export before terraroute-test-open?"
        )

    coarse_fields = {config_id: arrays["coarse"] for config_id, arrays in pair_arrays.items()}

    gam_model = TierBGAModel.fit(train, calibration)
    gb_model = TierBGBModel.fit(train, calibration, random_state=seed)
    cnn_model = TierBCNNModel.fit(
        train, calibration, export_dir=export_dir, seed=seed, coarse_fields=coarse_fields
    )

    # Fable review item 10, 2026-09-03: the shared, promoted "everything
    # except method" categorical list, not a locally rederived copy.
    train_configs = train.drop_duplicates(subset="config_id")
    applicability_model = ApplicabilityModel.fit(
        train_configs,
        numeric_features=TIERB_NUMERIC_FEATURES,
        categorical_features=TIERB_ROUTING_CATEGORICAL_FEATURES,
        coverage=FROZEN.applicability_coverage,
        k=FROZEN.applicability_k,
    )
    test_configs = test.drop_duplicates(subset="config_id")
    applicability_scores = applicability_model.score(test_configs)

    # Predict each rung exactly once (Fable review item 9); routing,
    # interval coverage, and the Tier B H1 statistic below all derive from
    # these same three frames.
    gam_predictions = gam_model.predict(test)
    gb_predictions = gb_model.predict(test)
    cnn_predictions = cnn_model.predict(test, export_dir, coarse_fields=coarse_fields)
    rung_predictions = {"gam": gam_predictions, "gb": gb_predictions, "cnn": cnn_predictions}

    policies = {
        "always_conservative": _constant_chosen(test["config_id"], tierb_physics_rule()),
        "always_bilinear": _constant_chosen(test["config_id"], "bilinear"),
        "gam": TierBGAModel.route_from_predictions(gam_predictions, gam_model.outcome),
        "gb": TierBGBModel.route_from_predictions(gb_predictions, gb_model.outcome),
        "cnn": TierBCNNModel.route_from_predictions(cnn_predictions, cnn_model.outcome),
    }

    policy_reports: dict[str, dict] = {}
    for name, chosen in policies.items():
        wired_chosen = route_with_applicability(chosen, applicability_scores)
        policy_reports[name] = {
            "unwired": {
                "regret": evaluate_tierb_routing(test, chosen),
                "violations": evaluate_tierb_violations(test, chosen),
            },
            "wired": {
                "regret": evaluate_tierb_routing(test, wired_chosen),
                "violations": evaluate_tierb_violations(test, wired_chosen),
            },
        }

    # Fable review item 2, 2026-09-03: interval coverage restricted to
    # reconstruction geometry by default, matching every other Tier B
    # evaluation (shifted geometry's conservative candidate is
    # definitionally near-exact and would trivially inflate coverage) -- a
    # separately labeled all-geometry number is kept alongside since it is
    # trivial to compute from the same predictions.
    reconstruction_test = test.loc[test["resolution_ratio"] != 1.0].reset_index(drop=True)
    reconstruction_config_ids = set(reconstruction_test["config_id"].astype(str))
    family_by_config = tierb_family_key(read_event_index(export_dir))
    missing_family_keys = sorted(reconstruction_config_ids - set(family_by_config))
    if missing_family_keys:
        raise ValueError(
            "event_index.json is missing family metadata for reconstruction "
            f"test config(s): {missing_family_keys[:3]}"
        )
    n_test_families = len(
        {family_by_config[config_id] for config_id in reconstruction_config_ids}
    )

    def _restrict_to_reconstruction(predicted: pd.DataFrame) -> pd.DataFrame:
        return predicted.loc[predicted["config_id"].astype(str).isin(reconstruction_config_ids)]

    interval_coverage_all_geometry = {
        name: _interval_coverage(predicted, test) for name, predicted in rung_predictions.items()
    }
    interval_coverage = {
        name: _interval_coverage(_restrict_to_reconstruction(predicted), reconstruction_test)
        for name, predicted in rung_predictions.items()
    }
    # Fable review item 1, 2026-09-03: the event/config-calibrated unit the
    # frozen H2 band actually applies to, alongside the plain per-row figure.
    interval_coverage_event = {
        name: _interval_coverage_event(_restrict_to_reconstruction(predicted), reconstruction_test)
        for name, predicted in rung_predictions.items()
    }

    applicability_low_fraction = float((applicability_scores["applicability"] == "low").mean())

    # Fable review item 6 (verdicts)/3 (baseline fix), 2026-09-03: the Tier B
    # H1 statistic (predicted-rmse skill vs. the strongest training-only
    # comparator), computed here in the first pass from the SAME
    # reconstruction-geometry predictions already made above for routing --
    # no re-predicting, so this is not a second look at test, unlike the
    # disclosed --second-look path this statistic previously required (see
    # VERIFICATION_MAP.md section 12.2's closing paragraph).
    region_by_config = _tierb_region_by_config(export_dir)
    reconstruction_rung_predictions = {
        name: _restrict_to_reconstruction(predicted).reset_index(drop=True)
        for name, predicted in rung_predictions.items()
    }
    tier_b_h1 = tier_b_h1_from_predictions(
        train,
        reconstruction_test,
        region_by_config,
        reconstruction_rung_predictions,
        validation=validation,
        seed=seed,
    )

    if out_dir is not None:
        _persist_tierb_rung_artifacts(
            Path(out_dir), product, rung_predictions, gam_model, gb_model, cnn_model
        )

    report = {
        "n_train_configs": int(train["config_id"].nunique()),
        "n_calibration_configs": int(calibration["config_id"].nunique()),
        "n_test_configs": int(test["config_id"].nunique()),
        "n_test_families": n_test_families,
        "budgets_applied": TIERB_REGISTERED_BUDGETS[product].model_dump(),
        "applicability_fit_split": FROZEN.tier_b_applicability_fit_split,
        "policies": policy_reports,
        "interval_coverage": interval_coverage,
        "interval_coverage_all_geometry": interval_coverage_all_geometry,
        "interval_coverage_event": interval_coverage_event,
        "applicability_low_fraction_of_test_configs": applicability_low_fraction,
        "h1": tier_b_h1,
    }
    report["verdicts"] = tier_b_product_verdicts(report, tier_b_h1, frozen=FROZEN)
    return report


def _persist_tierb_rung_artifacts(
    out_dir: Path,
    product: str,
    rung_predictions: dict[str, pd.DataFrame],
    gam_model: TierBGAModel,
    gb_model: TierBGBModel,
    cnn_model: TierBCNNModel,
) -> None:
    """Persist test predictions and fitted models so a later pass can read
    rather than refit (Fable review item 9, 2026-09-03).

    ``<out_dir>/tierb_artifacts/<product>/``:
    ``<rung>_test_predictions.csv`` per rung; ``gam_model.joblib``/
    ``gb_model.joblib`` (the full fitted dataclass -- every field is a
    plain sklearn object or plain data, so joblib round-trips it whole);
    ``cnn_state_dict.pt`` (``torch.save`` of just the network's own
    ``state_dict``, not the whole dataclass, per the review finding) plus
    ``cnn_metadata.json`` carrying everything else a loader would need to
    reconstruct a working ``TierBCNNModel`` around that state dict
    (conformal radius, method vocabulary, numeric standardization,
    architecture sizing) -- building that loader is left to whichever later
    pass actually needs it; this only makes the artifacts exist.
    """
    import joblib
    import torch

    artifacts_dir = out_dir / "tierb_artifacts" / product
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    for name, predicted in rung_predictions.items():
        predicted.to_csv(artifacts_dir / f"{name}_test_predictions.csv", index=False)

    joblib.dump(gam_model, artifacts_dir / "gam_model.joblib")
    joblib.dump(gb_model, artifacts_dir / "gb_model.joblib")
    torch.save(cnn_model.net.state_dict(), artifacts_dir / "cnn_state_dict.pt")
    cnn_metadata = {
        "outcome": cnn_model.outcome,
        "conformal_radius": cnn_model.conformal_radius,
        "methods": cnn_model.methods,
        "numeric_median": cnn_model.numeric_median.to_dict(),
        "numeric_scale": cnn_model.numeric_scale.to_dict(),
        "n_parameters": cnn_model.n_parameters,
        "best_epoch": cnn_model.best_epoch,
        "n_numeric_features": len(TIERB_NUMERIC_FEATURES),
        "n_methods": len(cnn_model.methods),
    }
    (artifacts_dir / "cnn_metadata.json").write_text(json.dumps(cnn_metadata, indent=2))


def _constant_chosen(config_ids: pd.Series, method: str) -> pd.Series:
    unique_ids = pd.Index(sorted(set(config_ids.astype(str))), name="config_id")
    return pd.Series(method, index=unique_ids)


def _interval_coverage(
    predicted: pd.DataFrame, actual: pd.DataFrame, outcome: str = "rmse"
) -> float:
    merged = predicted.merge(
        actual[["config_id", "method", outcome]],
        on=["config_id", "method"],
        validate="one_to_one",
    )
    covered = (merged[outcome] >= merged["interval_lower"]) & (
        merged[outcome] <= merged["interval_upper"]
    )
    return float(covered.mean())


def _interval_coverage_event(
    predicted: pd.DataFrame, actual: pd.DataFrame, outcome: str = "rmse"
) -> float:
    """Config-unit (calibrated-unit) counterpart of :func:`_interval_coverage`
    -- see ``evaluation.event_interval_coverage``'s own docstring for why
    this, not the plain row-level figure, is the number the frozen H2 band
    applies to (Fable review item 1, 2026-09-03)."""
    merged = predicted.merge(
        actual[["config_id", "method", outcome]],
        on=["config_id", "method"],
        validate="one_to_one",
    )
    covered = (merged[outcome] >= merged["interval_lower"]) & (
        merged[outcome] <= merged["interval_upper"]
    )
    return event_interval_coverage(covered, merged["config_id"])


# ---------------------------------------------------------------------------
# Second look: the two H1-H3 statistics the 2026-09-03 test open did not
# produce (docs/VERIFICATION_MAP.md §12.1's H3 entry and §12.2's closing
# paragraph). Everything below reuses the frozen thresholds and the exact
# splitting/fitting shapes the first pass used; nothing here changes a
# threshold, a budget, or a model configuration.
# ---------------------------------------------------------------------------


def _second_look_disclosure(run_date: date) -> str:
    """The disclosure text written to ``second_look_disclosure.txt`` first,
    before anything else in a second-look run touches the test split.

    ``run_date`` (Fable review item 10, 2026-09-03) is an explicit argument,
    not an implicit ``date.today()`` read here, so a caller controls and can
    later verify exactly what date was disclosed -- defaults to today at the
    one call site, :func:`run_test_open`.
    """

    return (
        "SECOND LOOK -- disclosed second pass over the frozen test split.\n\n"
        f"Date: {run_date.isoformat()}\n\n"
        "Reason: the one-time test open run on 2026-09-03 "
        "(runs/test-open-2026-09-03/test_open_report.json, left unmodified; "
        "see docs/VERIFICATION_MAP.md section 12) did not produce two "
        "statistics the proposal names -- the Tier A whole-family holdout "
        "(H3) and the Tier B H1 statistic (test-set MAE skill of predicted "
        "rmse against the strongest baseline) -- because its script did not "
        "compute them. This run computes only those two statistics, over "
        "the same frozen test rows already opened on 2026-09-03: a second "
        "look at test labels for those two statistics specifically, not a "
        "first one.\n\n"
        "No threshold, budget, or model configuration was changed from the "
        "first pass -- FROZEN (terraroute.frozen) is read "
        "as-is, unmodified, and this run does not recompute or alter the "
        "first pass's own test_open_report.json in any way."
    )


def _run_second_look(
    out_path: Path,
    *,
    mrms_export_dir: str | Path,
    imerg_export_dir: str | Path,
    seed: int,
    n_events: int,
    validation_fraction: float,
    run_date: date,
) -> dict:
    """The disclosed second pass: Tier A H3 (whole-family holdout) and Tier
    B H1 (test-set MAE skill of predicted rmse), and nothing else.

    ``out_path`` must already have passed :func:`check_test_open_allowed`
    (checked by the caller, :func:`run_test_open`, before this function is
    ever reached) -- this function only creates it and writes into it.
    """

    out_path.mkdir(parents=True)
    disclosure = _second_look_disclosure(run_date)
    (out_path / "second_look_disclosure.txt").write_text(disclosure)

    threshold = FROZEN.h4_probability_threshold
    if threshold is None:
        raise ValueError("h4_probability_threshold must be frozen before Tier A test evaluation")

    outcomes = make_manufactured_plan_outcomes(
        n_events=n_events, seed=seed, budgets=FROZEN.tier_a_budgets
    )
    tier_a_h3 = tier_a_family_holdout(
        outcomes, seed=seed, validation_fraction=validation_fraction, threshold=threshold
    )

    tier_b_h1 = {
        product: _run_tier_b_h1_product(product, export_dir, seed=seed)
        for product, export_dir in (
            ("mrms", mrms_export_dir),
            ("imerg", imerg_export_dir),
        )
    }

    report = {
        "second_look": True,
        "run_date": run_date.isoformat(),
        "disclosure": disclosure,
        "tier_a_h3_family_holdout": tier_a_h3,
        "tier_b_h1": tier_b_h1,
    }
    (out_path / "second_look_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    _print_second_look_summary(tier_a_h3, tier_b_h1)
    return report


def _corrected_pass_disclosure(run_date: date) -> str:
    return (
        "CORRECTED EVALUATION PASS -- disclosed third pass over the frozen test split.\n\n"
        f"Date: {run_date.isoformat()}\n\n"
        "Reason: the 2026-09-03 first pass (runs/test-open-2026-09-03/) and the "
        "disclosed second look (runs/test-open-2026-09-03-second-look/) scored H2 "
        "interval coverage per candidate row instead of per event (the calibrated "
        "unit), included shifted-geometry rows in Tier B H2, used a Tier B baseline "
        "without a geometry key, omitted the ECE condition from the H3 rule, and "
        "regenerated a manufactured benchmark whose cold_latency_s column is "
        "wall-clock and therefore not reproducible from seed. This pass re-scores "
        "the same frozen test rows with the corrected metrics and ONE persisted "
        "benchmark frame reused by every Tier A computation. No model, threshold, "
        "budget, or split was changed; FROZEN is read as-is. Both earlier reports "
        "are left unmodified and are superseded by corrected_report.json.\n"
    )


def _run_corrected_pass(
    out_path: Path,
    *,
    mrms_export_dir: str | Path,
    imerg_export_dir: str | Path,
    seed: int,
    n_events: int,
    validation_fraction: float,
    run_date: date,
    benchmark_path: str | Path | None,
) -> dict:
    """Owner-authorized corrected evaluation: first-pass and second-look
    computations with the corrected metrics, one benchmark frame.

    ``out_path`` has already passed :func:`check_test_open_allowed` with
    ``corrected_pass=True`` (a recorded first pass is required)."""

    out_path.mkdir(parents=True)
    disclosure = _corrected_pass_disclosure(run_date)
    (out_path / "corrected_pass_disclosure.txt").write_text(disclosure)
    (out_path / "frozen_summary.json").write_text(json.dumps(frozen_summary(), indent=2))
    (out_path / "prior_exposure_note.txt").write_text(FROZEN.test_open_note)

    threshold = FROZEN.h4_probability_threshold
    if threshold is None:
        raise ValueError("h4_probability_threshold must be frozen before Tier A test evaluation")

    # One benchmark frame for every Tier A computation in this pass.
    if benchmark_path is None:
        outcomes = make_manufactured_plan_outcomes(
            n_events=n_events, seed=seed, budgets=FROZEN.tier_a_budgets
        )
        benchmark_path = out_path / "manufactured_benchmark.arrow"
        save_manufactured_benchmark(outcomes, benchmark_path, n_events=n_events, seed=seed)
    else:
        outcomes = load_manufactured_benchmark(benchmark_path)

    tier_a = _run_tier_a(
        seed=seed,
        n_events=n_events,
        validation_fraction=validation_fraction,
        benchmark_path=benchmark_path,
        save_benchmark_path=None,
    )
    tier_a_h3 = tier_a_family_holdout(
        outcomes, seed=seed, validation_fraction=validation_fraction, threshold=threshold
    )
    tier_b = {}
    tier_b_h1 = {}
    for product, export_dir in (("mrms", mrms_export_dir), ("imerg", imerg_export_dir)):
        tier_b[product] = _run_tier_b_product(product, export_dir, seed=seed, out_dir=out_path)
        tier_b_h1[product] = _run_tier_b_h1_product(product, export_dir, seed=seed)

    report = {
        "corrected_pass": True,
        "run_date": run_date.isoformat(),
        "disclosure": disclosure,
        "supersedes": ["runs/test-open-2026-09-03", "runs/test-open-2026-09-03-second-look"],
        "benchmark_path": str(benchmark_path),
        "frozen": frozen_summary(),
        "tier_a": tier_a,
        "tier_b": tier_b,
        "tier_a_h3_family_holdout": tier_a_h3,
        "tier_b_h1": tier_b_h1,
    }
    (out_path / "corrected_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    _print_second_look_summary(tier_a_h3, tier_b_h1)
    return report


def tier_a_family_holdout(
    outcomes: pd.DataFrame,
    *,
    seed: int = 0,
    validation_fraction: float = 0.25,
    threshold: float,
    bootstrap_replicates: int = 1000,
    confidence_level: float = 0.95,
) -> dict:
    """Tier A H3: whole-family holdout, scored under the frozen H1/H2 rules.

    For each ``source_family`` present in the reduced-train split, fits a
    fresh :class:`TerraRouteModel` with that family removed from *both* the
    reduced-train and the calibration frame (so neither the conformal
    radius nor the applicability envelope ever see it), predicts on that
    family's own frozen test rows, and scores H1 (skill vs. the strongest
    baseline restricted to the family, via :func:`evaluate_outcome_predictions`
    with training and validation frames that have no rows of the family --
    its hierarchical lookup necessarily falls back to the coarsest
    ``(method,)`` key, so both comparators coincide on the family's test
    rows and the comparator chosen on validation rows the held-out family
    never contributes to has no numeric effect there) and H2 (interval
    coverage, applicability) on that family alone.

    Takes the already-generated ``outcomes`` frame (rather than generating
    it itself) so a test can hand it a small, synthetic, seed-controlled
    benchmark (:func:`terraroute.manufactured
    .make_manufactured_plan_outcomes`) and exercise the whole holdout
    procedure without touching any real or frozen test split.

    A family "passes" H3 (recorded as ``h3_pass`` per family) exactly when
    all four frozen conditions hold on that family's own ``accuracy_error``
    outcome (Fable review item 4, 2026-09-03: the ATBD's own H3 rule is "H1
    and H2 pass," and H2 includes the ECE bound -- an earlier version of
    this function checked coverage but not ECE): skill vs. the strongest
    baseline is at least ``FROZEN.h1_min_relative_mae_improvement``, the
    bootstrap improvement interval excludes zero, interval coverage (the
    event unit -- Fable review item 1 -- falls within
    ``FROZEN.h2_group_coverage``, and the calibrated joint-pass
    probability's ECE is at most ``FROZEN.h2_ece_max``.
    """

    if bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")

    training, calibration, test = split_by_event(outcomes, seed=seed)
    reduced_train, validation = subdivide_train_events(
        training, seed=seed, validation_fraction=validation_fraction
    )

    families = sorted(reduced_train["source_family"].astype(str).unique())
    if not families:
        raise ValueError("reduced_train has no source_family values to hold out")

    coverage_band = FROZEN.h2_group_coverage
    per_family: dict[str, dict] = {}
    for family in families:
        train_removed = reduced_train.loc[reduced_train["source_family"] != family].copy()
        validation_removed = validation.loc[validation["source_family"] != family].copy()
        calibration_removed = calibration.loc[calibration["source_family"] != family].copy()
        test_family = test.loc[test["source_family"] == family].copy()
        if train_removed.empty or validation_removed.empty or calibration_removed.empty:
            raise ValueError(
                f"removing family {family!r} left an empty reduced-train, validation, "
                "or calibration split -- need more manufactured events"
            )
        if test_family.empty:
            raise ValueError(f"no frozen test events for family {family!r}")

        model = TerraRouteModel.fit(
            train_removed,
            calibration_removed,
            TerraRouteConfig(random_state=seed, probability_threshold=threshold),
            applicability_fit_split=FROZEN.tier_a_applicability_fit_split,
        )
        predictions_family = model.predict(test_family)

        outcome_prediction = evaluate_outcome_predictions(
            train_removed,
            predictions_family,
            test_family,
            validation=validation_removed,
            bootstrap_replicates=bootstrap_replicates,
            confidence_level=confidence_level,
            seed=seed,
        )
        h2_family = _tier_a_h2(predictions_family, test_family)

        # One applicability verdict per event (it is scored per event and
        # broadcast onto every one of that event's candidate rows -- see
        # model.py's TerraRouteModel.predict), so this fraction is dedup'd
        # by event_id rather than counted over the broadcast row set.
        events_only = predictions_family.drop_duplicates(subset="event_id")
        applicability_counts = events_only["applicability"].value_counts()
        applicability_low_fraction = float(events_only["applicability"].eq("low").mean())

        accuracy = outcome_prediction["outcomes"]["accuracy_error"]
        skill = accuracy["mae_skill_vs_strongest"]
        interval = accuracy["improvement_interval_vs_strongest"]
        # Fable review item 1, 2026-09-03: the event unit the frozen band
        # actually applies to, not the plain per-row figure.
        coverage = h2_family["interval_coverage_event"]
        ece = h2_family["ece_joint_pass_probability"]

        excludes_zero = interval["lower"] > 0.0
        skill_ok = skill is not None and skill >= FROZEN.h1_min_relative_mae_improvement
        coverage_ok = coverage_band[0] <= coverage <= coverage_band[1]
        ece_ok = ece <= FROZEN.h2_ece_max

        per_family[family] = {
            "n_train_events": int(train_removed["event_id"].nunique()),
            "n_calibration_events": int(calibration_removed["event_id"].nunique()),
            "n_test_events": int(test_family["event_id"].nunique()),
            "applicability_fit_split": model.applicability_fit_split,
            "h1_outcome_prediction": outcome_prediction,
            "h2": h2_family,
            "applicability_low_fraction": applicability_low_fraction,
            "applicability_counts": {
                str(key): int(value) for key, value in applicability_counts.items()
            },
            "h3_pass": bool(skill_ok and excludes_zero and coverage_ok and ece_ok),
            "h3_conditions": {
                "skill_vs_strongest": skill,
                "skill_meets_min": skill_ok,
                "interval_excludes_zero": excludes_zero,
                "improvement_interval_vs_strongest": interval,
                "coverage": coverage,
                "coverage_within_band": coverage_ok,
                "coverage_band": list(coverage_band),
                "ece": ece,
                "ece_max": FROZEN.h2_ece_max,
                "ece_within_max": ece_ok,
            },
        }

    return {
        "note": (
            "whole-family holdout: for each source_family F, TerraRouteModel "
            "is refit with F removed from the reduced-train, validation, and "
            "calibration frames (never seen by the conformal radius, the "
            "applicability envelope, or the strongest-baseline selection), "
            "then scored only on F's own frozen test rows"
        ),
        "h1_min_relative_mae_improvement": FROZEN.h1_min_relative_mae_improvement,
        "h2_group_coverage": list(coverage_band),
        "families": per_family,
        "all_pass": bool(all(v["h3_pass"] for v in per_family.values())),
    }


def _tierb_region_by_config(export_dir: str | Path) -> dict[str, str]:
    """``config_id -> region``, read from ``event_index.json``'s structured
    ``region`` field.

    Fable review item 3, 2026-09-03: previously parsed out of the split
    file's ``family_key`` string (``"product|region|season"`` -- region
    always the middle field), which is fragile precisely because region
    names can themselves contain the ``"-"``/``"|"`` characters a splitter
    would have to guess around. ``event_index.json``
    (:func:`terraroute.data.family_split.read_event_index`, written by
    ``TierBSweepWriter``) already carries the structured field directly, the
    same source :func:`terraroute.tierb_budgets
    .product_by_config_from_event_index` reads its own ``product`` field
    from -- there is no modeling feature ``region`` stands in for; it exists
    only to key the Tier B H1 lookup baseline below, which has no Tier A
    analog (Tier A's own hierarchical lookup keys on
    ``source_family``/``n_source_bucket``/``resolution_band``, none of
    which Tier B's real schema carries).
    """

    event_index = read_event_index(export_dir)
    return {config_id: str(entry["region"]) for config_id, entry in event_index.items()}


def _tierb_lookup_baseline(
    train: pd.DataFrame,
    train_region: pd.Series,
    candidates: pd.DataFrame,
    candidate_region: pd.Series,
    outcome: str,
) -> np.ndarray:
    """Training-only hierarchical lookup keyed
    ``(method, region, resolution_ratio) -> (method, resolution_ratio) ->
    (method,)``, built on the shared cascade
    (:func:`evaluation.hierarchical_lookup`, Fable review item 3,
    2026-09-03) Tier A's own :func:`evaluation.lookup_baseline_predictions`
    also uses.

    ``resolution_ratio`` was added to the key (previously just
    ``(method, region)``) because a lookup that pools across geometries
    understated the strongest baseline's real error: reconstruction-
    geometry error and shifted-geometry's near-zero, definitionally
    vacuous error (see ``tierb_data.load_tierb_estate``'s own filtering)
    are not comparable, and this baseline is only ever scored against
    reconstruction-geometry test rows (:func:`tier_b_h1_from_predictions`
    itself now restricts its ``train`` argument to reconstruction geometry
    before calling this, for the identical reason) -- keying on
    ``resolution_ratio`` too keeps the lookup's own fallback behavior
    correct even if a future caller ever passed an unfiltered ``train``.
    ``region`` has no Tier A analog, see :func:`_tierb_region_by_config`.
    """

    training_keyed = train.assign(region=train_region.to_numpy())
    candidate_keyed = candidates.assign(region=candidate_region.to_numpy())
    return hierarchical_lookup(
        training_keyed,
        candidate_keyed,
        outcome,
        _TIERB_LOOKUP_KEY_LEVELS,
        _SECOND_LOOK_LOOKUP_MIN_GROUP_SIZE,
    )


def _aligned_predictions(base: pd.DataFrame, predicted: pd.DataFrame, outcome: str) -> np.ndarray:
    """``predicted``'s ``predicted_<outcome>`` column, reordered/validated
    to exactly match ``base``'s ``(config_id, method)`` row order."""

    column = f"predicted_{outcome}"
    merged = base[["config_id", "method"]].merge(
        predicted[["config_id", "method", column]],
        on=["config_id", "method"],
        how="left",
        validate="one_to_one",
    )
    values = merged[column].to_numpy(dtype=float)
    if np.isnan(values).any():
        missing = merged.loc[merged[column].isna(), ["config_id", "method"]]
        raise ValueError(
            f"missing predictions for {len(missing)} (config_id, method) row(s), "
            f"e.g. {missing.iloc[0].to_dict() if len(missing) else {}}"
        )
    return values


def tier_b_h1_from_predictions(
    train: pd.DataFrame,
    test: pd.DataFrame,
    region_by_config: dict[str, str],
    rung_predictions: dict[str, pd.DataFrame],
    *,
    validation: pd.DataFrame,
    outcome: str = "rmse",
    seed: int = 0,
    bootstrap_replicates: int = 1000,
    confidence_level: float = 0.95,
) -> dict:
    """Tier B H1: MAE skill of each rung's ``outcome`` prediction on
    ``test`` against the lowest-MAE of two training-derived comparators.

    Pure computation -- takes already-fitted rung predictions
    (``rung_predictions``: rung name -> a frame carrying ``config_id``,
    ``method``, and ``predicted_<outcome>``, the shape every
    ``TierB*Model.predict`` already returns) rather than fitting anything
    itself, so it is directly unit-testable on hand-built frames without a
    real Tier B export or a real CNN fit.

    The two training-only comparators, selected the same way Tier A's
    ``evaluate_outcome_predictions`` picks its own "strongest baseline"
    (``evaluation.select_strongest_baseline``): a flat training per-method
    mean, and :func:`_tierb_lookup_baseline` (keyed ``(method, region,
    resolution_ratio)`` with fallback to ``(method, resolution_ratio)`` then
    ``(method,)``) -- whichever has the lower MAE on ``validation`` (the
    families ``terraroute-freeze-validation`` carved out of train, never the
    test rows) is "strongest," both validation MAEs are recorded under
    ``validation_mae``, and every rung's skill and config-block bootstrap
    interval (``evaluation._event_block_bootstrap_interval``, grouped by
    ``config_id``) are computed against the strongest comparator's error on
    ``test``. The validation-selected comparator is held fixed within each
    bootstrap replicate, so the interval does not account for
    baseline-selection uncertainty. Configs are nested within
    held-out product-region-season families; this bootstrap does not
    resample those families and is descriptive, not a family-level
    generalization interval. A rung passes H1 exactly when its skill is at least
    ``FROZEN.h1_min_relative_mae_improvement`` and its improvement interval
    excludes zero.

    **Both comparators are computed on reconstruction-geometry ``train``
    rows only** (Fable review item 3, 2026-09-03: a Tier B baseline weaker
    than Tier A's). ``test`` is always reconstruction geometry by
    convention here (this statistic's whole purpose, and every caller --
    ``test_open._run_tier_b_product``'s first-pass computation and
    ``_run_tier_b_h1_product``'s second-look one -- already restrict to it
    before calling this function). Mixing in shifted-geometry ``train`` rows
    would understate both comparators' honest error: shifted geometry's
    ``conservative`` candidate is definitionally near-exact (see
    ``tierb_data.load_tierb_estate``'s own vacuous-row filtering), so a
    baseline computed across both geometries is pulled toward an
    artificially small error that a reconstruction-only baseline would not
    have -- making the H1 bar easier to clear than it should be. ``train``
    and ``validation`` must therefore carry a ``resolution_ratio`` column;
    raises if filtering either to reconstruction geometry (``!= 1.0``)
    leaves nothing. ``validation`` is also refused if it shares a
    ``config_id`` with ``train`` or ``test``.
    """

    if bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    if train.empty:
        raise ValueError("train must be non-empty")
    if test.empty:
        raise ValueError("test must be non-empty")
    if validation.empty:
        raise ValueError("validation must be non-empty")
    for name, frame in (("train", train), ("validation", validation)):
        if "resolution_ratio" not in frame.columns:
            raise ValueError(f"{name} must carry a resolution_ratio column")

    train = train.loc[train["resolution_ratio"] != 1.0]
    validation = validation.loc[validation["resolution_ratio"] != 1.0]
    for name, frame in (("train", train), ("validation", validation)):
        if frame.empty:
            raise ValueError(
                f"{name} has no reconstruction-geometry (resolution_ratio != 1.0) rows -- "
                "the strongest-baseline comparators cannot be computed or selected from "
                "shifted-geometry rows alone (see this function's docstring)"
            )

    for name, frame in (("train", train), ("validation", validation), ("test", test)):
        missing_region = sorted(set(frame["config_id"].astype(str)) - set(region_by_config))
        if missing_region:
            raise ValueError(f"region_by_config is missing {name} entries for {missing_region[:3]}")

    train_region = train["config_id"].astype(str).map(region_by_config)
    training_means = train.groupby("method")[outcome].mean()

    def comparator_absolute_errors(frame: pd.DataFrame) -> dict[str, np.ndarray]:
        unknown_methods = sorted(
            set(frame["method"].astype(str)) - set(training_means.index.astype(str))
        )
        if unknown_methods:
            raise ValueError(f"method(s) with no training rows: {unknown_methods}")
        frame_region = frame["config_id"].astype(str).map(region_by_config)
        measured = frame[outcome].to_numpy(dtype=float)
        per_method_mean = frame["method"].astype(str).map(training_means).to_numpy(dtype=float)
        lookup = _tierb_lookup_baseline(train, train_region, frame, frame_region, outcome)
        return {
            "training_mean": np.abs(per_method_mean - measured),
            "lookup": np.abs(lookup - measured),
        }

    strongest = select_strongest_baseline(
        comparator_absolute_errors,
        training=train,
        validation=validation,
        test=test,
        key="config_id",
    )
    strongest_abs_err = strongest.absolute_error
    training_mean_mae = float(strongest.test_absolute_errors["training_mean"].mean())
    lookup_mae = float(strongest.test_absolute_errors["lookup"].mean())
    strongest_mae = float(strongest_abs_err.mean())
    measured = test[outcome].to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence_level) / 2.0
    config_ids = test["config_id"]

    rungs: dict[str, dict] = {}
    for name, predicted_frame in rung_predictions.items():
        predicted = _aligned_predictions(test, predicted_frame, outcome)
        model_abs_err = np.abs(predicted - measured)
        model_mae = float(model_abs_err.mean())
        interval = _event_block_bootstrap_interval(
            config_ids, strongest_abs_err, model_abs_err, bootstrap_replicates, alpha, rng
        )
        skill = 1.0 - model_mae / strongest_mae if strongest_mae > 0 else None
        excludes_zero = interval[0] > 0.0
        skill_ok = skill is not None and skill >= FROZEN.h1_min_relative_mae_improvement
        rungs[name] = {
            "model_mae": model_mae,
            "improvement_interval_vs_strongest": {
                "lower": interval[0],
                "upper": interval[1],
                "confidence_level": confidence_level,
            },
            "mae_skill_vs_strongest": skill,
            "h1_pass": bool(skill_ok and excludes_zero),
        }

    return {
        "outcome": outcome,
        "n_test_configs": int(test["config_id"].nunique()),
        "n_validation_configs": int(validation["config_id"].nunique()),
        "baseline": (
            "training-only per-method mean, and a (method, region, "
            "resolution_ratio) lookup with fallback to (method, "
            "resolution_ratio) then (method,) -- both computed on "
            "reconstruction-geometry train rows only; region read from "
            "event_index.json's structured field (see _tierb_region_by_config)"
        ),
        "h1_min_relative_mae_improvement": FROZEN.h1_min_relative_mae_improvement,
        "training_mean_baseline_mae": training_mean_mae,
        "lookup_baseline_mae": lookup_mae,
        "validation_mae": strongest.validation_mae,
        "strongest_baseline": strongest.name,
        "strongest_baseline_mae": strongest_mae,
        "config_block_bootstrap": True,
        "bootstrap_unit": "config_id",
        "family_clustered": False,
        "baseline_selection": BASELINE_SELECTION,
        "rungs": rungs,
    }


def _run_tier_b_h1_product(
    product: str,
    export_dir: str | Path,
    *,
    seed: int,
    split_file: str = "split_assignments.csv",
) -> dict:
    """Fit the same rung 2-4 models the first pass fit (train excluding
    validation, calibration; seed 0; deterministic), then hand their test
    predictions to :func:`tier_b_h1_from_predictions`.
    """

    export_dir = Path(export_dir)
    estate = load_tierb_estate(export_dir, include_test=True, split_file=split_file)
    scaled = add_tierb_accuracy_scale(estate, export_dir)

    train = scaled.loc[scaled["split"] == "train"].reset_index(drop=True)
    validation = scaled.loc[scaled["split"] == "validation"].reset_index(drop=True)
    calibration = scaled.loc[scaled["split"] == "calibration"].reset_index(drop=True)
    test = scaled.loc[scaled["split"] == "test"].reset_index(drop=True)
    if train.empty or validation.empty or calibration.empty or test.empty:
        raise ValueError(
            f"{product}: train/validation/calibration/test must all be non-empty "
            "after splitting -- did terraroute-freeze-validation run against this "
            "export before terraroute-test-open?"
        )

    reconstruction_test = test.loc[test["resolution_ratio"] != 1.0].reset_index(drop=True)
    if reconstruction_test.empty:
        raise ValueError(f"{product}: no reconstruction-geometry test configs")

    gam_model = TierBGAModel.fit(train, calibration)
    gb_model = TierBGBModel.fit(train, calibration, random_state=seed)
    cnn_model = TierBCNNModel.fit(train, calibration, export_dir=export_dir, seed=seed)

    region_by_config = _tierb_region_by_config(export_dir)

    rung_predictions = {
        "gam": gam_model.predict(reconstruction_test),
        "gb": gb_model.predict(reconstruction_test),
        "cnn": cnn_model.predict(reconstruction_test, export_dir),
    }

    return tier_b_h1_from_predictions(
        train,
        reconstruction_test,
        region_by_config,
        rung_predictions,
        validation=validation,
        seed=seed,
    )


def _print_second_look_summary(tier_a_h3: dict, tier_b_h1: dict) -> None:
    print("=== Second look: Tier A H3 (whole-family holdout) ===")
    for family, result in tier_a_h3["families"].items():
        cond = result["h3_conditions"]
        verdict = "PASS" if result["h3_pass"] else "FAIL"
        print(
            f"  {family}: {verdict} "
            f"(skill_vs_strongest={cond['skill_vs_strongest']}, "
            f"coverage={cond['coverage']:.3f})"
        )
    print(f"  all_pass: {tier_a_h3['all_pass']}")
    print("=== Second look: Tier B H1 ===")
    for product, result in tier_b_h1.items():
        print(
            f"  {product}: strongest_baseline={result['strongest_baseline']} "
            f"(mae={result['strongest_baseline_mae']:.4f})"
        )
        for rung, rung_result in result["rungs"].items():
            verdict = "PASS" if rung_result["h1_pass"] else "FAIL"
            print(
                f"    {rung}: model_mae={rung_result['model_mae']:.4f} "
                f"skill={rung_result['mae_skill_vs_strongest']} {verdict}"
            )


__all__ = [
    "check_test_open_allowed",
    "run_test_open",
    "tier_a_family_holdout",
    "tier_b_h1_from_predictions",
]
