"""Phase 4: the one calibration run, made from the frozen preregistration (standing rule 4).

``python -m terraroute.study.calibration.run PREREGISTRATION EXPORTS OUT``
runs these steps in this order and refuses to go on when one fails.

1. Load the frozen preregistration, verified against its hash and against the
   repository. Check every development export's manifest against
   ``data/estates/SHA256SUMS``.
2. ``OUT`` may be any directory. Refuse when a record exists in it, in the
   ``calibration`` directory beside the preregistration's, or in the ledger
   (``LEDGER``, a create-only prefix in the bucket). Refuse when an attempt log
   exists, or ``LOAD-0.json`` exists in the ledger, and no ``--retry-reason`` is
   given, so a technical retry is disclosed. A container's disk is empty at
   every start, so only the ledger holds the history across jobs.
3. Write the attempt to the log.
4. Fit on train rows every model a score reads, with the settings and seed the
   preregistration gives the upper quantile model. Fix each model by the
   SHA-256 of its predictions on the validation rows and write the hashes to
   the log, with the hashes of the files the rows come from. Calibrate once
   on a half of the validation families and discard the result, so a value
   the calibration cannot use is refused here.
5. Only then claim the first free ``LOAD-n.json`` in the ledger (create-only; ``n``
   above 0 needs ``--retry-reason``; no free slot refuses), copy the earlier
   ``LOAD-n.json`` into the log, log the load and load the calibration rows, once.
   Per estate and coverage level, set the calibrated value of each score at
   the event unit and at the family unit. Separately, per tolerance level, set
   the margin of the decision rule by conformal risk control.
6. Create the record in the ledger, with the bytes of the local file, and then
   write the record and its hash once.

``--rehearsal`` runs the same steps with one hashed half of the validation
families in place of step 5's load. It never asks the loader for another
split, it makes no call to the ledger, it stamps its record "rehearsal,
validation rows", and it writes files of another name to any directory, so it
does not use up the one run.

The run fits the models the scores read, which are the upper quantile, rung
3's point model and its spread, all with the settings and seed of the
preregistration's upper quantile model. It fits no other rung and does not
read the envelope. Those belong to the confirmatory analysis.

The scores are calibrated on ``compare.OUTCOME``. The margin reads the upper
quantile of every outcome that has a tolerance. Level ``i`` of the decision
rule takes the ``i``-th tolerance of each outcome together, so an estate's
outcomes need the same number of levels.

Rubric element: Model Optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from terraroute.conformal import grouped_max_radius
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.calibration import risk_control
from terraroute.study.calibration.compare import (
    OUTCOME,
    ScoreModels,
    family_half,
    fit_score_models,
    table_of,
)
from terraroute.study.calibration.cqr import conformity_scores
from terraroute.study.calibration.hierarchical import family_quantile
from terraroute.study.calibration.upper_quantile import UpperQuantile
from terraroute.study.features.frame import LadderFrame, load_ladder_frame
from terraroute.study.preregistration import (
    EstateScore,
    Preregistration,
    cross_check,
    load_frozen,
)

SCHEMA = "terraroute-phase4-record/1"
RECORD_NAME = "phase4-record.json"
LOG_NAME = "phase4-attempts.jsonl"
REHEARSAL_PREFIX = "rehearsal-"
STAMP = "calibration rows"
REHEARSAL_STAMP = "rehearsal, validation rows"
REHEARSAL_HALF = 0
OUT_NAME = "calibration"
LEDGER = "gs://av-terraroute-capstone-data/runs/calibration/"
LOAD_SLOTS = 3
EXPORT_FILES = ("event_index.json", "labels.arrow", "manifest.json")


class RunRefused(RuntimeError):
    """Raised when the calibration run may not start or may not go on."""


def estate_exports(estates_dir: Path, exports_root: Path) -> dict[str, list[Path]]:
    """Each estate's export directories, every manifest checked against ``SHA256SUMS``."""
    found: dict[str, list[Path]] = {}
    for line in (estates_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, recorded = line.split()
        name = Path(recorded).name.removesuffix(".manifest.json")
        estate, _, region = ("tier-a", "", "") if name == "tier-a" else name.partition("-")
        export = exports_root / estate / region if region else exports_root / estate
        manifest = export / "manifest.json"
        if not manifest.is_file():
            raise RunRefused(f"the export {export} is missing")
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
            raise RunRefused(f"{manifest} is not the manifest SHA256SUMS records")
        found.setdefault(estate, []).append(export)
    return found


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _append(log: Path, entry: dict, *, new: bool = False) -> None:
    """Add a line to the log. ``new`` refuses a log another attempt has just started."""
    with log.open("x" if new else "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


def _gcloud(*args: str) -> subprocess.CompletedProcess:
    """Run ``gcloud`` with ``args``; every call to the ledger goes through here."""
    try:
        return subprocess.run(["gcloud", *args], capture_output=True, text=True)
    except OSError as error:
        raise RunRefused(f"gcloud could not be run: {error}") from error


def _exists(name: str) -> bool:
    """Whether the ledger holds ``name``. Anything but found or not found refuses."""
    done = _gcloud("storage", "objects", "describe", LEDGER + name)
    if done.returncode == 0:
        return True
    if "not found" in done.stderr.lower():
        return False
    raise RunRefused(f"the ledger object {name} could not be probed: {done.stderr.strip()}")


def _create(name: str, content: bytes) -> None:
    """Create ``name`` in the ledger, only if it does not exist. Any failure refuses."""
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "object"
        source.write_bytes(content)
        done = _gcloud("storage", "cp", "--if-generation-match=0", str(source), LEDGER + name)
    if done.returncode != 0:
        raise RunRefused(f"the ledger object {name} was not created: {done.stderr.strip()}")


def _read(name: str) -> str:
    done = _gcloud("storage", "cat", LEDGER + name)
    if done.returncode != 0:
        raise RunRefused(f"the ledger object {name} could not be read: {done.stderr.strip()}")
    return done.stdout


def _claim_load(
    document: Preregistration, commit: str, retry_reason: str | None, log: Path
) -> None:
    """Claim the first free ``LOAD-n.json``, before any calibration row is loaded."""
    if _exists(RECORD_NAME):
        raise RunRefused(f"the ledger holds {RECORD_NAME}; the calibration run is made once")
    for n in range(LOAD_SLOTS):
        if _exists(f"LOAD-{n}.json"):
            continue
        if n and not retry_reason:
            raise RunRefused(f"LOAD-{n - 1} exists; a retry needs --retry-reason")
        body = {
            "n": n,
            "commit": commit,
            "job": os.environ.get("CLOUD_ML_JOB_ID"),
            "preregistration_sha256": document.sha256(),
            "retry_reason": retry_reason,
            "time": datetime.now(UTC).isoformat(),
        }
        _create(f"LOAD-{n}.json", (json.dumps(body, sort_keys=True) + "\n").encode("utf-8"))
        for earlier in range(n):
            _append(log, {"earlier_load": earlier, "body": _read(f"LOAD-{earlier}.json").strip()})
        _append(log, {"load_claimed": n})
        return
    raise RunRefused(f"LOAD-0 to LOAD-{LOAD_SLOTS - 1} exist; no load is left")


def _commit() -> str:
    """The commit of the code, else ``GIT_COMMIT``, else ``unknown``."""
    fallback = os.environ.get("GIT_COMMIT") or "unknown"
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
        )
    except OSError:
        return fallback
    if done.returncode != 0:
        return fallback
    return done.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def _hash(values: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(values.to_numpy(dtype=float)).tobytes()).hexdigest()


def _number(value: float) -> float | str:
    """A finite number as it is and an infinite one as text, since JSON has no infinity."""
    if math.isnan(value):
        raise RunRefused("a calibrated value is not a number")
    return float(value) if math.isfinite(value) else str(float(value))


class _Fitted:
    """One estate's train-fitted models and the validation rows that fix them."""

    def __init__(
        self, document: Preregistration, estate: str, pooled: LadderFrame, files: dict
    ) -> None:
        self.files = files
        train, self.validation = pooled.rows("train"), pooled.rows("validation")
        model = document.ladder.upper_quantile
        if estate not in model.estates:
            raise RunRefused(f"the upper quantile model is not declared for {estate}")
        if len(model.seeds) != 1:
            raise RunRefused("the upper quantile model is fitted once and takes one seed")
        settings = {**model.settings, "random_state": model.seeds[0]}
        self.tolerances = [t for t in document.tolerances if t.estate == estate]
        self.models: ScoreModels = fit_score_models(train, alpha=document.alpha, **settings)
        self.quantiles = {OUTCOME: self.models.quantile} | {
            t.outcome: UpperQuantile.fit(train, outcome=t.outcome, alpha=document.alpha, **settings)
            for t in self.tolerances
            if t.outcome != OUTCOME
        }
        self.train_rows = len(train.keys)

    def hashes(self) -> dict[str, str]:
        """The SHA-256 of each model's predictions on the validation rows."""
        fixed = {
            f"upper_quantile:{o}": m.predict(self.validation) for o, m in self.quantiles.items()
        }
        fixed["point"] = self.models.point.predict(self.validation)
        fixed["spread"] = self.models.spread.predict(self.validation)
        return {name: _hash(predictions) for name, predictions in sorted(fixed.items())}


def _calibration_frame(
    exports: list[Path], validation: LadderFrame, *, rehearsal: bool, require_pairs: bool
) -> LadderFrame:
    if rehearsal:
        half = (validation.keys["family"].map(family_half) == REHEARSAL_HALF).to_numpy()
        return LadderFrame(
            validation.keys[half],
            validation.inputs[half],
            validation.outcomes[half],
            validation.splits,
        )
    return pool_frames(
        load_ladder_frame(export, splits=("calibration",), require_pairs=require_pairs)
        for export in exports
    )


def _corrections(document: Preregistration, table: pd.DataFrame, events, families) -> dict:
    residual = (table["error"] - table["prediction"]).abs().to_numpy()
    scores = {
        "cqr": conformity_scores(
            errors=table["error"],
            quantiles=table["quantile"],
            unit_ids=events,
            epsilon=document.metrics[OUTCOME],
        ),
        "locally_weighted": residual / table["spread"].to_numpy(),
        "constant_radius": residual,
    }
    out = {}
    for coverage in document.coverage_levels:
        out[str(coverage)] = {}
        for name, values in scores.items():
            family = family_quantile(
                scores=values, unit_ids=events, family_ids=families, coverage=coverage
            )
            out[str(coverage)][name] = {
                "event": _number(grouped_max_radius(values, events, coverage)),
                "family": _number(family.value),
                "families": family.families,
            }
    return out


def _margins(document: Preregistration, fitted: _Fitted, frame: LadderFrame, events) -> list:
    tolerances = fitted.tolerances
    if not tolerances:
        return []
    outcomes = [t.outcome for t in tolerances]
    quantiles = pd.DataFrame({o: fitted.quantiles[o].predict(frame) for o in outcomes})
    semantics = frame.inputs["semantics"].astype(str)
    applicable = pd.DataFrame(
        {t.outcome: semantics.isin(t.semantics) if t.semantics else True for t in tolerances},
        index=frame.inputs.index,
    ).astype(bool)
    order = {method: rank for rank, method in enumerate(document.decision.cost_order)}
    methods = frame.inputs["method"].astype(str)
    if not set(methods) <= set(order):
        raise RunRefused(f"methods {sorted(set(methods) - set(order))} have no place in the cost")
    out = []
    for level in range(len(tolerances[0].levels)):
        at_level = {t.outcome: t.levels[level] for t in tolerances}
        margin = risk_control.select_margin(
            headroom=risk_control.headroom(
                quantiles=quantiles,
                tolerances=at_level,
                epsilons={o: document.metrics[o] for o in outcomes},
                applicable=applicable,
            ),
            breaks=risk_control.breaks_tolerance(
                errors=frame.outcomes[outcomes], tolerances=at_level, applicable=applicable
            ),
            cost=methods.map(order).to_numpy(),
            event_ids=events,
            margins=np.asarray(document.decision.margin_grid, dtype=float),
            alpha=document.alpha,
        )
        out.append(
            {
                "tolerances": at_level,
                "margin": _number(margin.value),
                "corrected_risk": _number(margin.corrected_risk),
                "events": margin.events,
            }
        )
    return out


def _calibrated(
    document: Preregistration, score: EstateScore, models: _Fitted, frame: LadderFrame
) -> dict:
    """The counts, the calibrated values and the margins of one estate on ``frame``."""
    if frame.keys.empty:
        raise RunRefused(f"{score.estate} has no row to calibrate on")
    events = frame.keys[score.event_unit].to_numpy()
    families = frame.keys[score.family_unit].to_numpy()
    table = table_of(models.models, frame)
    return {
        "calibration_rows": len(frame.keys),
        "calibration_events": int(pd.Series(events).nunique()),
        "calibration_families": int(pd.Series(families).nunique()),
        "corrections": _corrections(document, table, events, families),
        "margins": _margins(document, models, frame, events),
    }


def run(
    preregistration_dir: str | Path,
    exports_root: str | Path,
    out: str | Path,
    *,
    estates_dir: str | Path = "data/estates",
    holdout_dir: str | Path = "data/holdout",
    rehearsal: bool = False,
    retry_reason: str | None = None,
    require_pairs: bool = True,
) -> Path:
    """Make the run, or its rehearsal, and return the path of the record it wrote."""
    started = time.perf_counter()
    document = load_frozen(preregistration_dir)
    cross_check(document, estates_dir=estates_dir, holdout_dir=holdout_dir)
    exports = estate_exports(Path(estates_dir), Path(exports_root))
    chosen = {score.estate: score for score in document.scores.per_estate}
    if not set(chosen) <= set(exports):
        raise RunRefused(f"no export of {sorted(set(chosen) - set(exports))}")

    out, prefix = Path(out), REHEARSAL_PREFIX if rehearsal else ""
    pinned = Path(preregistration_dir).resolve().parent / OUT_NAME
    record_path, log = out / (prefix + RECORD_NAME), out / (prefix + LOG_NAME)
    if record_path.exists() or (not rehearsal and (pinned / RECORD_NAME).exists()):
        raise RunRefused(f"{record_path} exists; the calibration run is made once")
    if not rehearsal:
        if _exists(RECORD_NAME):
            raise RunRefused(f"the ledger holds {RECORD_NAME}; the calibration run is made once")
        if _exists("LOAD-0.json") and not retry_reason:
            raise RunRefused("LOAD-0 exists in the ledger; a retry needs --retry-reason")
    if log.exists() and not rehearsal and not retry_reason:
        raise RunRefused(f"{log} records an attempt; a retry needs --retry-reason")
    out.mkdir(parents=True, exist_ok=True)
    stamp = REHEARSAL_STAMP if rehearsal else STAMP
    commit = _commit()
    header = {"preregistration_sha256": document.sha256(), "commit": commit, "stamp": stamp}
    attempt = {"attempt": datetime.now(UTC).isoformat(), "retry_reason": retry_reason, **header}
    _append(log, attempt, new=not rehearsal and not retry_reason)

    fitted = {}
    for estate in chosen:
        files = {
            str((export / name).relative_to(exports_root)): _file_hash(export / name)
            for export in exports[estate]
            for name in EXPORT_FILES
        }
        _append(log, {"estate": estate, "files": files})
        pooled = pool_frames(
            load_ladder_frame(export, require_pairs=require_pairs) for export in exports[estate]
        )
        models = fitted[estate] = _Fitted(document, estate, pooled, files)
        _append(log, {"estate": estate, "models_fixed": models.hashes()})
        # Every refusal of the calibration has to come before a calibration row is loaded.
        half = _calibration_frame([], models.validation, rehearsal=True, require_pairs=False)
        _calibrated(document, chosen[estate], models, half)

    if not rehearsal:
        _claim_load(document, commit, retry_reason, log)
    estates = {}
    for estate, models in fitted.items():
        if not rehearsal:
            _append(log, {"calibration_load": estate})
        frame = _calibration_frame(
            exports[estate], models.validation, rehearsal=rehearsal, require_pairs=require_pairs
        )
        estates[estate] = {
            "chosen_score": chosen[estate].chosen,
            "files": models.files,
            "train_rows": models.train_rows,
            "models_fixed": models.hashes(),
            **_calibrated(document, chosen[estate], models, frame),
        }

    record = {
        "schema_version": SCHEMA,
        **header,
        "alpha": document.alpha,
        "score_outcome": OUTCOME,
        "estates": estates,
        "wall_time_s": round(time.perf_counter() - started, 1),
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    content = json.dumps(record, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    if not rehearsal:
        _create(RECORD_NAME, content)
    with record_path.open("xb") as handle:
        handle.write(content)
    try:
        with record_path.with_name(record_path.name + ".sha256").open("x") as handle:
            handle.write(f"{hashlib.sha256(content).hexdigest()}  {record_path.name}\n")
    except BaseException:
        record_path.unlink()  # a record without its hash would block every retry
        raise
    _append(log, {"record_sha256": hashlib.sha256(content).hexdigest()})
    return record_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Make the one calibration run of Phase 4 from the frozen preregistration."
    )
    parser.add_argument("preregistration", type=Path, help="directory of the frozen file")
    parser.add_argument("exports", type=Path, help="root of the development exports")
    parser.add_argument("out", type=Path, help="directory the log and the record are written to")
    parser.add_argument("--estates", default="data/estates", help="the estates' record")
    parser.add_argument("--holdout", default="data/holdout", help="the frozen held-out chain")
    parser.add_argument("--rehearsal", action="store_true", help="use validation rows only")
    parser.add_argument("--retry-reason", help="why an attempt that left a log is made again")
    parser.add_argument("--labels-only", action="store_true", help="open copies without pairs")
    args = parser.parse_args(argv)
    try:
        path = run(
            args.preregistration,
            args.exports,
            args.out,
            estates_dir=args.estates,
            holdout_dir=args.holdout,
            rehearsal=args.rehearsal,
            retry_reason=args.retry_reason,
            require_pairs=not args.labels_only,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 1
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
