"""Console entry points for TerraRoute.

Rubric element: Infrastructure.

AI-tool use (course disclosure): Under author direction (Marston Ward and Dennis
Johnson), AI coding assistants (Claude via Claude Code, Gemini, GitHub Copilot,
and Codex) assisted with CLI wiring, test scaffolding, and documentation; the
authors reviewed and verified all entry points and behaviors.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from terraroute.data.contract import SweepExportReader, is_curvilinear_source


def terraroute_mvp_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-mvp``.

    Parses CLI arguments, runs the falsifiable manufactured-field MVP
    end to end, prints the JSON summary, and returns the process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-mvp",
        description="Run the falsifiable TerraRoute manufactured-field MVP",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-events", type=int, default=320)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--probability-threshold", type=float, default=0.80)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--min-rank-reversal-rate", type=float, default=0.10)
    parser.add_argument("--min-oracle-pass-rate-gap", type=float, default=0.03)
    parser.add_argument("--min-relative-accuracy-gain", type=float, default=0.05)
    parser.add_argument("--min-router-common-coverage", type=float, default=0.50)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--accuracy-budget", type=float, default=0.02)
    parser.add_argument("--bias-budget", type=float, default=0.05)
    parser.add_argument("--conservation-budget", type=float, default=0.01)
    parser.add_argument("--spectrum-budget", type=float, default=0.30)
    parser.add_argument("--latency-budget", type=float, default=0.10)
    args = parser.parse_args(argv)

    from terraroute.manufactured import ManufacturedBudgets
    from terraroute.mvp import run_scientific_mvp
    from terraroute.opportunity import DecisionValueConfig

    summary = run_scientific_mvp(
        out_dir=args.out_dir,
        n_events=args.n_events,
        seed=args.seed,
        probability_threshold=args.probability_threshold,
        timing_repeats=args.timing_repeats,
        budgets=ManufacturedBudgets(
            accuracy=args.accuracy_budget,
            bias=args.bias_budget,
            conservation=args.conservation_budget,
            spectrum=args.spectrum_budget,
            latency_s=args.latency_budget,
        ),
        decision_value_config=DecisionValueConfig(
            min_rank_reversal_rate=args.min_rank_reversal_rate,
            min_oracle_pass_rate_gap=args.min_oracle_pass_rate_gap,
            min_mean_relative_accuracy_gain=args.min_relative_accuracy_gain,
            min_router_common_coverage=args.min_router_common_coverage,
            bootstrap_replicates=args.bootstrap_replicates,
            seed=args.seed,
        ),
    )
    print(json.dumps(summary, indent=2))
    return 0


def terraroute_uncertainty_mvp_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-uncertainty-mvp``.

    Parses CLI arguments, runs the controlled source-uncertainty experiment,
    prints the JSON summary, and returns the process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-uncertainty-mvp",
        description="Run the controlled TerraRoute source-uncertainty experiment",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-events", type=int, default=240)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--n-members", type=int, default=32)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    args = parser.parse_args(argv)

    from terraroute.uncertainty import (
        UncertaintyExperimentConfig,
        run_uncertainty_mvp,
    )

    summary = run_uncertainty_mvp(
        out_dir=args.out_dir,
        n_events=args.n_events,
        seed=args.seed,
        config=UncertaintyExperimentConfig(
            n_members=args.n_members,
            bootstrap_replicates=args.bootstrap_replicates,
        ),
    )
    print(json.dumps(summary, indent=2))
    return 0


def terraroute_power_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-power``.

    Parses CLI arguments, derives the pilot effect size from a bootstrap
    confidence interval when needed, runs the simulation-based power
    analysis for the event-block bootstrap, prints the JSON result, and
    returns the process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-power",
        description="Simulation-based power analysis for the event-block bootstrap",
    )
    parser.add_argument("--mean-improvement", type=float, required=True)
    parser.add_argument("--std-improvement", type=float, default=None)
    parser.add_argument("--ci-lower", type=float, default=None)
    parser.add_argument("--ci-upper", type=float, default=None)
    parser.add_argument("--pilot-n-events", type=int, default=None)
    parser.add_argument("--target-power", type=float, default=0.80)
    parser.add_argument("--confidence-level", type=float, default=0.95, choices=(0.90, 0.95, 0.99))
    parser.add_argument("--n-trials", type=int, default=1000)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from terraroute.power import (
        minimum_events_for_power,
        pilot_effect_from_bootstrap_ci,
    )

    if args.std_improvement is not None:
        std_improvement = args.std_improvement
    elif None not in (args.ci_lower, args.ci_upper, args.pilot_n_events):
        std_improvement = pilot_effect_from_bootstrap_ci(
            args.mean_improvement,
            args.ci_lower,
            args.ci_upper,
            args.pilot_n_events,
            args.confidence_level,
        )
    else:
        raise SystemExit(
            "provide either --std-improvement directly, or all of "
            "--ci-lower/--ci-upper/--pilot-n-events to derive it from a pilot result"
        )

    result = minimum_events_for_power(
        args.mean_improvement,
        std_improvement,
        target_power=args.target_power,
        confidence_level=args.confidence_level,
        n_trials=args.n_trials,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    result["std_improvement_used"] = std_improvement
    print(json.dumps(result, indent=2))
    return 0


def terraroute_pilot_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-pilot``.

    Parses CLI arguments, runs the Tier B (IMERG + MRMS) real-data pilot
    against the two pinned wet-confirmed events, prints the JSON summary,
    and returns the process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-pilot",
        description=(
            "Run the Tier B (IMERG + MRMS) real-data pilot against the registered "
            "pinned events (docs/ROADMAP.md M1) and report bytes/wall-time/export "
            "size before any scale-up"
        ),
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="directory to hold mrms/ and imerg/ sweep exports; each must not already exist",
    )
    parser.add_argument(
        "--cache-dir",
        required=True,
        help="persistent download cache, shared across the pilot and any later full-scale run",
    )
    parser.add_argument("--product", choices=("mrms", "imerg", "both"), default="both")
    args = parser.parse_args(argv)

    from pathlib import Path

    from terraroute.data.products.pilot import (
        run_imerg_pilot,
        run_mrms_pilot,
        run_tierb_pilot,
    )

    if args.product == "mrms":
        summary = {"mrms": run_mrms_pilot(Path(args.out_dir) / "mrms", args.cache_dir)}
    elif args.product == "imerg":
        summary = {"imerg": run_imerg_pilot(Path(args.out_dir) / "imerg", args.cache_dir)}
    else:
        summary = run_tierb_pilot(args.out_dir, args.cache_dir)
    print(json.dumps(summary, indent=2))
    return 0


def terraroute_fetch_full_scale_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-fetch-full-scale``.

    Parses CLI arguments, fetches the frozen full-scale Tier B event lists
    into a persistent cache, freezes the family-grouped split for each
    product, prints the JSON summary, and returns the process exit code.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-fetch-full-scale",
        description=(
            "Fetch the frozen full-scale Tier B event lists "
            "(data/products/tierb_full_scale.py: 126 MRMS + 112 IMERG real "
            "events) and freeze the family-grouped train/calibration/"
            "validation/test split for each product, exactly as "
            "docs/ROADMAP.md M2 did by hand. Downloads roughly 3.5 GB one "
            "time unless --cache-dir already holds every event (reuse the "
            "same cache directory across runs -- cache hits cost no network "
            "bytes)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="directory to hold mrms/ and imerg/ sweep exports; must not already exist",
    )
    parser.add_argument(
        "--cache-dir",
        default="runs/tierb-cache",
        help="persistent download cache, shared across the pilot and any earlier full-scale run",
    )
    parser.add_argument("--products", choices=("mrms", "imerg", "both"), default="both")
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help=(
            "refuse before any fetch if any registered event for the selected "
            "products is not already in --cache-dir, listing every miss"
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    args = parser.parse_args(argv)

    from terraroute.data.products.full_scale import run_full_scale_fetch

    summary = run_full_scale_fetch(
        args.out_dir,
        args.cache_dir,
        products=args.products,
        cache_only=args.cache_only,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )

    print(f"out_dir: {summary['out_dir']}")
    print(f"cache_dir: {summary['cache_dir']}  seed: {summary['seed']}")
    for product, report in summary["products"].items():
        print(
            f"{product}: {report['config_count']} configs, {report['label_row_count']} label rows, "
            f"{report['export_bytes']} export bytes, {report['wall_time_s']}s wall time, "
            f"{report['n_network_fetches']}/{report['n_fetches']} network fetches "
            f"({report['network_bytes']} bytes), "
            f"families/bucket={report['family_counts_per_bucket']}"
        )
    print(
        f"total: {summary['total_config_count']} configs, "
        f"{summary['total_network_bytes']} network bytes, "
        f"{summary['total_wall_time_s']}s wall time"
    )
    print(f"summary written to {summary['summary_path']}")
    return 0


def terraroute_course_sample_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-course-sample``.

    Parses CLI arguments, builds the small self-contained course sample
    (regenerated Tier A benchmark plus copied Tier B manifests/labels/splits
    and result reports), prints the JSON summary, and returns the process
    exit code.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-course-sample",
        description=(
            "Build a small, self-contained sample of the real TerraRoute "
            "estate (regenerated Tier A manufactured benchmark, real Tier B "
            "manifests/labels/splits with no pairs/*.nc, and the real M3/M4 "
            "result reports) so a grader can run every notebook and command "
            "without a NASA Earthdata token or the ~3.5 GB Tier B download. "
            "Stays well under 15 MB."
        ),
    )
    parser.add_argument("--out-dir", default="data/course_sample")
    parser.add_argument("--tier-a-events", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--source-runs",
        default="runs",
        help="root of the existing runs/ output directory to copy Tier B and results from",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="remove and rebuild --out-dir if it already exists",
    )
    args = parser.parse_args(argv)

    import sys

    from terraroute.course_sample import build_course_sample

    effective_argv = argv if argv is not None else sys.argv[1:]
    generating_command = "terraroute-course-sample " + " ".join(effective_argv)
    result = build_course_sample(
        args.out_dir,
        tier_a_events=args.tier_a_events,
        seed=args.seed,
        source_runs=args.source_runs,
        force=args.force,
        generating_command=generating_command,
    )
    print(json.dumps(result, indent=2))
    total_mb = result["total_bytes"] / (1024 * 1024)
    print(f"total size: {result['total_bytes']} bytes ({total_mb:.2f} MB)")
    return 0


def terraroute_freeze_validation_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-freeze-validation``.

    Parses CLI arguments, carves a validation partition out of a frozen
    Tier B train split by whole family (backing up the pre-subdivision
    split first), prints the JSON summary, and returns the process exit
    code.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-freeze-validation",
        description=(
            "Carve a validation partition out of a frozen Tier B train split by "
            "whole family (threshold-freeze item 1, business/capstone/notes/"
            "threshold-freeze-decisions-2026-09-02.md). Backs up the "
            "pre-subdivision split_assignments.csv to "
            "split_assignments.frozen-2026-08-28.csv (only if that backup does "
            "not already exist) before overwriting split_assignments.csv."
        ),
    )
    parser.add_argument(
        "--export-dir",
        required=True,
        help="a Tier B sweep export directory holding event_index.json and split_assignments.csv",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    args = parser.parse_args(argv)

    from terraroute.data.family_split import (
        read_event_index,
        read_split_assignments,
        subdivide_train_split,
        validate_split_coverage,
        write_split_assignments,
    )

    export_dir = Path(args.export_dir)
    split_path = export_dir / "split_assignments.csv"
    frozen_backup_path = export_dir / "split_assignments.frozen-2026-08-28.csv"

    assignments = read_split_assignments(split_path)
    if not frozen_backup_path.is_file():
        write_split_assignments(assignments, frozen_backup_path)

    event_index = read_event_index(export_dir)
    subdivided = subdivide_train_split(
        assignments,
        event_index,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
    )
    validate_split_coverage(assignments["config_id"], subdivided)
    write_split_assignments(subdivided, split_path)

    family_counts = (
        subdivided.drop_duplicates("family_key").groupby("split")["family_key"].count().to_dict()
    )
    summary = {
        "export_dir": str(export_dir),
        "backup_path": str(frozen_backup_path),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "family_counts_per_bucket": {str(k): int(v) for k, v in family_counts.items()},
    }
    print(json.dumps(summary, indent=2))
    return 0


def terraroute_select_threshold_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-select-threshold``.

    Parses CLI arguments, selects the H4 automatic-coverage probability
    threshold on the Tier A validation split, prints the full sensitivity
    table and chosen value, and returns the process exit code. Never writes
    ``terraroute/frozen.py``; the owner records the chosen value by hand.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-select-threshold",
        description=(
            "Select the H4 automatic-coverage probability threshold on the Tier "
            "A validation split (threshold-freeze item 5). Prints the full "
            "sensitivity table and the chosen value; never writes "
            "terraroute/frozen.py -- the owner records the chosen value there "
            "by hand after reviewing this output."
        ),
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--n-events", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument(
        "--benchmark-path",
        type=Path,
        default=None,
        help="load the manufactured benchmark from this Arrow file instead of regenerating",
    )
    parser.add_argument(
        "--save-benchmark-path",
        type=Path,
        default=None,
        help="when regenerating, persist the frame here (cold_latency_s is wall-clock)",
    )
    args = parser.parse_args(argv)

    from terraroute.threshold_selection import select_h4_threshold

    report = select_h4_threshold(
        n_events=args.n_events,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        benchmark_path=args.benchmark_path,
        save_benchmark_path=args.save_benchmark_path,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "threshold_sensitivity_validation.json").write_text(json.dumps(report, indent=2))

    print(json.dumps({k: v for k, v in report.items() if k != "table"}, indent=2))
    print(json.dumps({"table": report["table"]}, indent=2))
    print(
        "chosen_probability_threshold:",
        report["chosen_probability_threshold"],
        "(below minimum coverage)" if report["chosen_below_min_coverage"] else "",
    )
    return 0


def terraroute_test_open_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-test-open``.

    Parses CLI arguments, opens the untouched test split exactly once and
    evaluates every H1-H4 gate in a single pass, prints the JSON summary,
    and returns the process exit code. Refuses to run unless the H4
    threshold is frozen, ``--i-am-the-owner`` is passed, and ``--out-dir``
    does not already exist.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-test-open",
        description=(
            "Open the untouched test split exactly once and evaluate every "
            "H1-H4 gate in a single pass (docs/ROADMAP.md M4). Refuses unless "
            "the H4 probability threshold is frozen, --i-am-the-owner is "
            "passed, and --out-dir does not already exist. NEVER run this in "
            "a development session. Pass --second-look for a disclosed "
            "second pass that computes only the Tier A/Tier B statistics "
            "the first pass missed -- see --second-look's own help."
        ),
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--mrms-export-dir", required=True)
    parser.add_argument("--imerg-export-dir", required=True)
    parser.add_argument(
        "--i-am-the-owner",
        action="store_true",
        help="required: the untouched test set opens exactly once, on Marston's explicit go-ahead",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-events", type=int, default=2500)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument(
        "--second-look",
        action="store_true",
        help=(
            "disclosed second pass over the already-opened frozen test rows: "
            "computes only the Tier A whole-family holdout (H3) and Tier B "
            "H1 statistics the first 2026-09-03 pass did not produce, and "
            "nothing else -- no threshold or model is changed. Still "
            "requires --i-am-the-owner, and --out-dir must still not exist "
            "(point it at a fresh directory, never at the first pass's own)."
        ),
    )
    parser.add_argument(
        "--corrected-pass",
        action="store_true",
        help=(
            "owner-authorized corrected evaluation (disclosed third pass): the full "
            "first-pass and second-look computations with the corrected metrics over "
            "the same frozen test rows, one persisted benchmark frame; refuses unless "
            "the sentinel records a first pass; still requires --i-am-the-owner"
        ),
    )
    parser.add_argument(
        "--sentinel-path",
        type=Path,
        default=None,
        help="open-once sentinel JSON (default runs/.test-open-sentinel.json)",
    )
    parser.add_argument(
        "--run-date",
        type=date.fromisoformat,
        default=None,
        help="ISO date recorded in the disclosure and sentinel (default today)",
    )
    parser.add_argument(
        "--benchmark-path",
        type=Path,
        default=None,
        help="reuse a persisted manufactured benchmark instead of regenerating",
    )
    args = parser.parse_args(argv)

    from terraroute.test_open import DEFAULT_SENTINEL_PATH, run_test_open

    report = run_test_open(
        args.out_dir,
        mrms_export_dir=args.mrms_export_dir,
        imerg_export_dir=args.imerg_export_dir,
        i_am_the_owner=args.i_am_the_owner,
        seed=args.seed,
        n_events=args.n_events,
        validation_fraction=args.validation_fraction,
        second_look=args.second_look,
        corrected_pass=args.corrected_pass,
        sentinel_path=args.sentinel_path or DEFAULT_SENTINEL_PATH,
        run_date=args.run_date,
        benchmark_path=args.benchmark_path,
    )
    if args.second_look or args.corrected_pass:
        # run_test_open already printed the one-screen summary; nothing more to add.
        return 0
    print(json.dumps({"frozen": report["frozen"]}, indent=2))
    print("Tier A status: h4_probability_threshold =", report["tier_a"]["h4_probability_threshold"])
    for product, result in report["tier_b"].items():
        print(f"Tier B {product}: {json.dumps(result['budgets_applied'])}")
    return 0


def terraroute_report_figures_main(argv: list[str] | None = None) -> int:
    from terraroute.report_figures import main as report_figures_main

    return report_figures_main(argv)


def terraroute_holdout_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-holdout`` (redesigned study, Phase 0).

    With no option, prints the proposed first held-out manifest and its hash
    for review. ``--freeze DIR`` writes it once (never overwriting); the owner
    signs off by reviewing and committing the two files.
    ``--propose-amendment [DIR]`` prints the Phase 2 Tier A amendment, linked
    to the frozen first manifest in DIR (or to the proposal, without DIR);
    ``--freeze-amendment DIR`` writes it once after the first is frozen.
    ``--verify DIR`` re-checks every frozen manifest's hash and link.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-holdout",
        description="Show, freeze or verify the redesigned study's held-out set.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--freeze", metavar="DIR", help="write the manifest and its hash once")
    group.add_argument("--verify", metavar="DIR", help="check a frozen manifest against its hash")
    group.add_argument("--propose-amendment", nargs="?", const="", metavar="DIR",
                       help="print the Phase 2 Tier A amendment, linked to the frozen first "
                            "manifest in DIR (or to the proposal, without DIR)")
    group.add_argument("--freeze-amendment", metavar="DIR",
                       help="write the Tier A amendment and its hash once, after the first "
                            "manifest is frozen in DIR")
    args = parser.parse_args(argv)

    from terraroute.study.holdout import (
        load_chain,
        proposed_amendment,
        proposed_manifest,
        write_manifest,
    )

    if args.verify:
        for manifest in load_chain(args.verify):
            print(f"verified: manifest {manifest.sequence} sha256 {manifest.sha256()}")
        return 0
    if args.propose_amendment is not None or args.freeze_amendment:
        directory = args.freeze_amendment or args.propose_amendment
        if directory:
            try:
                chain = load_chain(directory)
            except FileNotFoundError:
                print(f"no frozen first manifest in {directory}; freeze it first", file=sys.stderr)
                return 1
            if len(chain) != 1:
                print(f"{directory} already holds amendment {chain[-1].sequence}", file=sys.stderr)
                return 1
            previous = chain[0]
        else:
            previous = proposed_manifest()
        amendment = proposed_amendment(previous)
        if args.freeze_amendment:
            path = write_manifest(amendment, directory)
            print(f"frozen: {path} sha256 {amendment.sha256()}")
            return 0
        print(json.dumps(amendment.model_dump(mode="json"), indent=2, sort_keys=True))
        print(f"sha256 {amendment.sha256()}")
        return 0
    manifest = proposed_manifest()
    if args.freeze:
        path = write_manifest(manifest, args.freeze)
        print(f"frozen: {path} sha256 {manifest.sha256()}")
        return 0
    print(json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True))
    print(f"sha256 {manifest.sha256()}")
    return 0


def terraroute_preregistration_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-preregistration`` (redesigned study, Phase 4).

    ``--propose VALUES`` prints the document a values file proposes and its hash,
    for review. ``--freeze VALUES DIR`` writes it once, never overwriting; the
    owner signs off on the hash before it is frozen. ``--verify DIR`` checks a
    frozen file against its hash. Proposing and freezing refuse a document that
    disagrees with ``--estates``, ``--holdout`` or, when ``--models`` is given, the
    saved models' files. ``--freeze`` requires ``--models``.
    """
    parser = argparse.ArgumentParser(
        prog="terraroute-preregistration",
        description="Propose, freeze or verify the redesigned study's preregistration.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--propose", metavar="VALUES", help="print the document and its hash")
    group.add_argument("--freeze", nargs=2, metavar=("VALUES", "DIR"), help="write it once")
    group.add_argument("--verify", metavar="DIR", help="check a frozen file against its hash")
    parser.add_argument("--estates", default="data/estates", help="the estates' record")
    parser.add_argument("--holdout", default="data/holdout", help="the frozen held-out chain")
    parser.add_argument(
        "--models",
        metavar="DIR",
        help="the saved H1 models; every pinned file must be there and hash to its pin "
        "(required by --freeze, used by --propose when given)",
    )
    args = parser.parse_args(argv)
    if args.freeze and args.models is None:
        parser.error(
            "--freeze requires --models: the saved models' hashes are checked at the freeze"
        )

    from terraroute.study.preregistration import (
        Preregistration,
        cross_check,
        freeze,
        load_frozen,
    )

    try:
        if args.verify is not None:
            print(f"verified: sha256 {load_frozen(args.verify).sha256()}")
            return 0
        values = Path(args.freeze[0] if args.freeze else args.propose).read_text(encoding="utf-8")
        document = Preregistration.model_validate_json(values)
        repository = {
            "estates_dir": args.estates,
            "holdout_dir": args.holdout,
            "models_dir": args.models,
        }
        if args.freeze:
            path = freeze(document, args.freeze[1], **repository)
            print(f"frozen: {path} sha256 {document.sha256()}")
            return 0
        cross_check(document, **repository)
    except (OSError, ValueError, RuntimeError) as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 1
    print(json.dumps(document.model_dump(mode="json"), indent=2, sort_keys=True))
    print(f"sha256 {document.sha256()}")
    return 0


def terraroute_estates_main(argv: list[str] | None = None) -> int:
    """Console entry point for ``terraroute-estates`` (redesigned study, Phase 2).

    Builds the Tier A spectral estate, the MRMS scale-up or the IMERG Harmony
    estate from the frozen held-out chain; see ``study.estates.cli``.
    """
    from terraroute.study.estates.cli import main

    return main(argv)


def validate_sweep_main(argv: list[str] | None = None) -> int:
    """Validate a complete legacy or production Omni Gridder sweep export."""
    parser = argparse.ArgumentParser(
        prog="terraroute-validate-sweep",
        description=(
            "Validate a TerraRoute/Omni Gridder sweep manifest, Arrow labels, "
            "and every NetCDF pair store"
        ),
    )
    parser.add_argument("--sweep-dir", required=True)
    args = parser.parse_args(argv)

    reader = SweepExportReader(args.sweep_dir)
    curvilinear_source_pairs = 0
    pair_count = 0
    crs_values: set[str] = set()
    for _, ds in reader.iter_pairs():
        pair_count += 1
        crs = ds.attrs.get("crs")
        if crs:
            crs_values.add(str(crs))
        if is_curvilinear_source(ds):
            curvilinear_source_pairs += 1

    labels = reader.labels
    summary = {
        "valid": True,
        "schema_version": reader.manifest.schema_version,
        "sweep_id": reader.manifest.sweep_id,
        "config_count": int(labels["config_id"].nunique()),
        "label_row_count": int(len(labels)),
        "pair_count": pair_count,
        "method_count": int(labels["method"].nunique()),
        "methods": sorted(map(str, labels["method"].unique())),
        "source_grid_kinds": sorted(map(str, labels["src_grid_kind"].unique())),
        "destination_grid_kinds": sorted(map(str, labels["dst_grid_kind"].unique())),
        "crs": sorted(crs_values),
        "curvilinear_source_pairs": curvilinear_source_pairs,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0
