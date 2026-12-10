"""Phase 5, seam (c): the fixed score models and the inputs of the statistics (issue #154).

Two steps, called by ``confirmatory.py`` in place of its two former stubs.

``fix_score_models`` runs before any marker, in ``--preflight``, in the run and in a rehearsal:

1. It reads ``data/calibration/phase4-record.json`` beside the preregistration's folder and
   refuses unless the file hashes to its ``.sha256`` (the ``sha256sum -c`` form that
   ``calibration/run.py`` writes), its schema is ``terraroute-phase4-record/1``, its stamp is
   ``calibration rows`` (``rehearsal, validation rows`` only in a rehearsal), it names the
   frozen preregistration's hash, and every estate of ``scores.per_estate`` is in it with the
   frozen ``chosen`` score.
2. With ``save=True`` (the preflight, and a rehearsal) it refits, per estate, the score models
   of the development train and validation rows exactly as ``calibration/run.py`` does (J9 (a)),
   through a plain ``HoldoutGuard``, and refuses unless the prediction hashes, the export files
   and the train row count equal the record's ``models_fixed``, ``files`` and ``train_rows``. It
   then writes one file per estate, create-only, and ``pins.json`` with each file's sha256 and its
   validation-prediction hashes, into the models folder. Nothing but these files is written.
3. Always, it loads the files back as ``baselines/saved.py`` loads a model: the file hash first,
   then the hashes of the predictions on the validation rows, then the record's
   ``models_fixed``. The run, which has not saved anything, only does this and never refits.

``prepare_confirmatory_inputs`` makes one :class:`EstateInputs` per estate from the pooled rows
and the loaded models. Routings exist only on the estates of ``confirmatory_tests.h1_rungs``:
``rung:<seed>`` is the saved model of the primary rung (``saved.load_model``, file hash first)
routing the rows, ``expected_error`` is ``expected_error.route`` on each config's pair file, and
``baseline`` is bilinear on every config, as the frozen H1 comparison says (``ladder.baselines``
must be ``fixed_bilinear``). ``select_baseline`` is not called, and the refitted point model is
never used for routing.

Every row this module reads is a development train or validation row; it reads no calibration,
test, held-out or bucket row. The development exports go through ``estate_exports`` (every
manifest checked against ``data/estates/SHA256SUMS``).

Rubric element: Model Optimization.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pandas as pd

from terraroute.data.products.windows import proposed_windows
from terraroute.study.baselines import expected_error, physics_rule, saved
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.calibration import run as phase4
from terraroute.study.calibration.compare import OUTCOME, ScoreModels, table_of
from terraroute.study.calibration.upper_quantile import UpperQuantile
from terraroute.study.confirmatory_statistics import EstateInputs
from terraroute.study.features.frame import LadderFrame, load_ladder_frame
from terraroute.study.holdout import HoldoutGuard
from terraroute.study.preregistration import Preregistration

if TYPE_CHECKING:
    from terraroute.study.confirmatory import EstateRows

RECORD_NAME = phase4.RECORD_NAME
CALIBRATION_FOLDER = phase4.OUT_NAME
MODELS_FOLDER = "fixed-models"
PINS_NAME = "pins.json"
PINS_SCHEMA = "terraroute-score-model-pins/1"
BASELINE_FIXED = "fixed_bilinear"
BASELINE_METHOD = "bilinear"
TRAIN_VALIDATION = ("train", "validation")
_ESTATE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_MODEL_FILE = "score-models-{estate}.bin"
_FITTED_HASHES = phase4._Fitted.hashes  # the one definition of a model's prediction hashes


class InputsRefused(RuntimeError):
    """Raised when the score models or the inputs of the statistics may not be fixed."""


@dataclass(frozen=True)
class ScoreBundle:
    """What one estate's file holds: the three score models and the quantile of each outcome."""

    models: ScoreModels
    quantiles: dict[str, UpperQuantile]


@dataclass(frozen=True)
class FixedEstate:
    """One estate's loaded score models, checked against the Phase 4 record."""

    estate: str
    models: ScoreModels
    quantiles: Mapping[str, UpperQuantile]
    file_sha256: str


@dataclass(frozen=True)
class FixedModels:
    """The score models of every estate and the hash of the Phase 4 record they match."""

    record: Mapping
    record_sha256: str
    estates: Mapping[str, FixedEstate]


# --- the Phase 4 record ------------------------------------------------------------------


def _calibration_folder(preregistration_dir: Path) -> Path:
    return Path(preregistration_dir).resolve().parent / CALIBRATION_FOLDER


def read_phase4_record(
    preregistration_dir: str | Path, document: Preregistration, *, rehearse: bool = False
) -> tuple[dict, str]:
    """The Phase 4 record beside the preregistration's folder and its sha256, or a refusal."""
    path = _calibration_folder(Path(preregistration_dir)) / RECORD_NAME
    sidecar = path.with_name(path.name + ".sha256")
    if not path.is_file():
        raise InputsRefused(f"the Phase 4 record {path} is missing")
    if not sidecar.is_file():
        raise InputsRefused(f"the Phase 4 record's hash file {sidecar} is missing")
    try:
        raw = path.read_bytes()
        listed = sidecar.read_text(encoding="utf-8").split()
    except (OSError, UnicodeDecodeError) as refusal:
        raise InputsRefused(f"{path} or {sidecar} does not read: {refusal}") from refusal
    actual = hashlib.sha256(raw).hexdigest()
    if listed != [actual, RECORD_NAME]:
        raise InputsRefused(
            f"{path} hashes to {actual}, and {sidecar} lists {' '.join(listed) or 'nothing'}"
        )
    try:
        record = json.loads(raw)
    except ValueError as refusal:
        raise InputsRefused(f"{path} is not JSON: {refusal}") from refusal
    if not isinstance(record, dict):
        raise InputsRefused(f"{path} is not a JSON object")
    if record.get("schema_version") != phase4.SCHEMA:
        raise InputsRefused(
            f"{path} has schema {record.get('schema_version')!r}, not {phase4.SCHEMA}"
        )
    stamp = record.get("stamp")
    if stamp != phase4.STAMP and not (rehearse and stamp == phase4.REHEARSAL_STAMP):
        accepted = phase4.STAMP + (f" or {phase4.REHEARSAL_STAMP}" if rehearse else "")
        raise InputsRefused(f"{path} has the stamp {stamp!r}, not {accepted}")
    if record.get("preregistration_sha256") != document.sha256():
        raise InputsRefused(f"{path} names another preregistration than the frozen one")
    estates = record.get("estates")
    if not isinstance(estates, dict):
        raise InputsRefused(f"{path} holds no estates")
    for score in document.scores.per_estate:
        entry = estates.get(score.estate)
        if not isinstance(entry, dict):
            raise InputsRefused(f"{path} does not hold the estate {score.estate!r}")
        if entry.get("chosen_score") != score.chosen:
            raise InputsRefused(
                f"{path}: the chosen score of {score.estate!r} is {entry.get('chosen_score')!r}, "
                f"the frozen one is {score.chosen!r}"
            )
    return record, actual


# --- the refit and the files -------------------------------------------------------------


def _development(estates: Path, exports: Path, guard: HoldoutGuard) -> dict[str, list[Path]]:
    """The development exports by estate; a held-out window is refused by the guard."""
    try:
        development = phase4.estate_exports(Path(estates), Path(exports))
    except (phase4.RunRefused, OSError) as refusal:
        raise InputsRefused(f"the development exports do not verify: {refusal}") from refusal
    registered = proposed_windows()
    for paths in development.values():
        for export in paths:
            if export.name in registered:
                guard.check_window(registered[export.name])
    return development


def _estate_paths(development: Mapping[str, list[Path]], estate: str) -> list[Path]:
    if estate not in development:
        raise InputsRefused(f"no development export of the estate {estate!r}")
    return development[estate]


def _file_hashes(paths: list[Path], exports: Path) -> dict[str, str]:
    return {
        str((export / name).relative_to(exports)): phase4._file_hash(export / name)
        for export in paths
        for name in phase4.EXPORT_FILES
    }


def _check_estate_name(estate: str) -> None:
    if not _ESTATE.fullmatch(estate):
        raise InputsRefused(f"{estate!r} is not a usable estate name")


def _refit(
    document: Preregistration,
    record: Mapping,
    development: Mapping[str, list[Path]],
    exports: Path,
    *,
    require_pairs: bool,
) -> dict[str, phase4._Fitted]:
    """Refit as ``calibration/run.py`` does, on train and validation rows, and check the record."""
    fitted = {}
    for score in document.scores.per_estate:
        estate = score.estate
        paths = _estate_paths(development, estate)
        files = _file_hashes(paths, exports)
        pooled = pool_frames(
            load_ladder_frame(export, splits=TRAIN_VALIDATION, require_pairs=require_pairs)
            for export in paths
        )
        try:
            models = phase4._Fitted(document, estate, pooled, files)
        except phase4.RunRefused as refusal:
            raise InputsRefused(str(refusal)) from refusal
        entry = record["estates"][estate]
        if entry.get("files") != files:
            raise InputsRefused(f"{estate}: the export files differ from the record's files")
        if entry.get("train_rows") != models.train_rows:
            raise InputsRefused(
                f"{estate}: {models.train_rows} train rows, "
                f"the record has {entry.get('train_rows')}"
            )
        _check_hashes(estate, models.hashes(), entry)
        fitted[estate] = models
    return fitted


def _check_hashes(estate: str, found: Mapping[str, str], entry: Mapping) -> None:
    fixed = entry.get("models_fixed")
    if found != fixed:
        names = sorted(
            name for name in {*found, *(fixed or {})} if (fixed or {}).get(name) != found.get(name)
        )
        raise InputsRefused(f"{estate}: the predictions of {names} differ from models_fixed")


def _combined(hashes: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()


def _hashes(bundle: ScoreBundle, validation: LadderFrame) -> dict[str, str]:
    """The prediction hashes of ``_Fitted.hashes``, computed by the same method."""
    view = SimpleNamespace(quantiles=bundle.quantiles, models=bundle.models, validation=validation)
    return _FITTED_HASHES(view)


def _save(
    models_dir: Path, fitted: Mapping[str, phase4._Fitted], document: Preregistration, record_sha256
) -> None:
    """Write one file per estate and ``pins.json``, each created and never overwritten."""
    models_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    try:
        for estate, models in fitted.items():
            _check_estate_name(estate)
            name = _MODEL_FILE.format(estate=estate)
            bundle = ScoreBundle(models.models, dict(models.quantiles))
            digest = saved._save_pickle(bundle, models_dir / name)
            hashes = models.hashes()
            entries.append(
                {
                    "estate": estate,
                    "file": name,
                    "sha256": digest,
                    "validation_predictions": hashes,
                    "validation_predictions_sha256": _combined(hashes),
                }
            )
        pins = {
            "schema_version": PINS_SCHEMA,
            "preregistration_sha256": document.sha256(),
            "phase4_record_sha256": record_sha256,
            "models": entries,
        }
        with (models_dir / PINS_NAME).open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(pins, indent=2, sort_keys=True) + "\n")
    except FileExistsError as refusal:
        raise InputsRefused(
            f"{refusal.filename} exists; the fixed models are written once"
        ) from refusal


def _refuse_written(models_dir: Path) -> None:
    if models_dir.exists() and any(models_dir.iterdir()):
        raise InputsRefused(f"{models_dir} is not empty; the fixed models are written once")


def _read_pins(models_dir: Path, document: Preregistration, record_sha256: str) -> dict[str, dict]:
    path = models_dir / PINS_NAME
    try:
        pins = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as refusal:
        raise InputsRefused(f"the fixed models' pins {path} do not read: {refusal}") from refusal
    if not isinstance(pins, dict) or pins.get("schema_version") != PINS_SCHEMA:
        raise InputsRefused(f"{path} is not a pins file of schema {PINS_SCHEMA}")
    if pins.get("preregistration_sha256") != document.sha256():
        raise InputsRefused(f"{path} names another preregistration than the frozen one")
    if pins.get("phase4_record_sha256") != record_sha256:
        raise InputsRefused(f"{path} names another Phase 4 record than the one read")
    entries = pins.get("models")
    if not isinstance(entries, list):
        raise InputsRefused(f"{path} lists no models")
    by_estate = {entry.get("estate"): entry for entry in entries if isinstance(entry, dict)}
    wanted = [score.estate for score in document.scores.per_estate]
    if len(by_estate) != len(entries) or set(by_estate) != set(wanted):
        raise InputsRefused(f"{path} must pin exactly the estates {wanted}")
    return by_estate


def _load(
    document: Preregistration,
    record: Mapping,
    record_sha256: str,
    models_dir: Path,
    development: Mapping[str, list[Path]],
    *,
    require_pairs: bool,
) -> FixedModels:
    """Load the files: file hash, then the validation-prediction hashes, then the record."""
    pins = _read_pins(models_dir, document, record_sha256)
    loaded = {}
    for score in document.scores.per_estate:
        estate, pin = score.estate, pins[score.estate]
        _check_estate_name(estate)
        name = _MODEL_FILE.format(estate=estate)
        if pin.get("file") != name:
            raise InputsRefused(
                f"{estate}: the pins name the file {pin.get('file')!r}, not {name!r}"
            )
        try:
            bundle = saved._load_pickle(models_dir / name, pin.get("sha256", ""), ScoreBundle)
            validation = pool_frames(
                load_ladder_frame(export, splits=("validation",), require_pairs=require_pairs)
                for export in _estate_paths(development, estate)
            )
            hashes = _hashes(bundle, validation)
        except (saved.SavedModelRefused, OSError) as refusal:
            raise InputsRefused(f"{estate}: {refusal}") from refusal
        if hashes != pin.get("validation_predictions") or (
            _combined(hashes) != pin.get("validation_predictions_sha256")
        ):
            raise InputsRefused(f"{estate}: the validation predictions differ from the pinned ones")
        _check_hashes(estate, hashes, record["estates"][estate])
        loaded[estate] = FixedEstate(estate, bundle.models, bundle.quantiles, pin["sha256"])
    return FixedModels(record, record_sha256, loaded)


def fix_score_models(
    document: Preregistration,
    *,
    exports: str | Path | None,
    estates: str | Path,
    preregistration_dir: str | Path,
    guard: HoldoutGuard,
    models: str | Path,
    save: bool,
    rehearse: bool = False,
    require_pairs: bool = True,
) -> FixedModels:
    """The Phase 4 record and the score models, fixed before any marker (J9 (a), J23).

    ``save=True`` refits, checks and writes the files into ``models`` and loads them back;
    ``save=False`` only loads them from ``models`` and never fits.
    """
    if exports is None:
        raise InputsRefused("the score models need the development exports (--exports)")
    exports, models = Path(exports), Path(models)
    record, record_sha256 = read_phase4_record(preregistration_dir, document, rehearse=rehearse)
    development = _development(Path(estates), exports, guard)
    if save:
        _refuse_written(models)
        fitted = _refit(document, record, development, exports, require_pairs=require_pairs)
        _save(models, fitted, document, record_sha256)
    return _load(document, record, record_sha256, models, development, require_pairs=require_pairs)


# --- the inputs of the statistics --------------------------------------------------------


def _routings(
    document: Preregistration, estate: str, rows: EstateRows, models_dir: Path
) -> dict[str, pd.Series]:
    """The routings of one estate where H1 is declared, else none."""
    declared = document.confirmatory_tests.h1_rungs
    if estate not in declared:
        return {}
    baseline = document.ladder.baselines.get(estate)
    if baseline != BASELINE_FIXED:
        raise InputsRefused(
            f"{estate}: the baseline is {baseline!r}; the frozen H1 comparison is {BASELINE_FIXED}"
        )
    matching = [model for model in document.ladder.rungs if model.name == declared[estate]]
    if len(matching) != 1:
        raise InputsRefused(f"{estate}: the primary rung {declared[estate]!r} is not in the ladder")
    rung = matching[0]
    frame = rows.rows
    try:
        expected = expected_error.route(frame, rows.fields)
    except ValueError as refusal:
        raise InputsRefused(f"{estate}: expected-error routing: {refusal}") from refusal
    routings = {
        "baseline": physics_rule.fixed_method(frame, BASELINE_METHOD),
        "expected_error": expected,
    }
    for seed in rung.seeds:
        pins = [pin for pin in rung.saved if pin.estate == estate and pin.seed == seed]
        if len(pins) != 1:
            raise InputsRefused(f"{estate}: {rung.name} has no single saved model for seed {seed}")
        try:
            model = saved.load_model(
                rung.module, models_dir / pins[0].file, pins[0].sha256, rows.fields
            )
        except (saved.SavedModelRefused, OSError) as refusal:
            raise InputsRefused(f"{estate}: {rung.name} seed {seed}: {refusal}") from refusal
        routings[f"rung:{seed}"] = model.route(frame)
    return routings


def prepare_confirmatory_inputs(
    document: Preregistration,
    rows: Mapping[str, EstateRows],
    fixed: FixedModels,
    *,
    models_dir: str | Path,
) -> dict[str, EstateInputs]:
    """One :class:`EstateInputs` per estate of ``scores.per_estate``, from the fixed models."""
    order = [score.estate for score in document.scores.per_estate]
    if list(rows) != order or set(fixed.estates) != set(order):
        raise InputsRefused(
            f"the rows hold {list(rows)} and the fixed models {sorted(fixed.estates)}; "
            f"scores.per_estate is {order}"
        )
    inputs = {}
    for estate in order:
        given, fixed_estate = rows[estate], fixed.estates[estate]
        frame = given.rows
        outcomes = [t.outcome for t in document.tolerances if t.estate == estate]
        if OUTCOME not in outcomes or not set(outcomes) <= set(fixed_estate.quantiles):
            raise InputsRefused(f"{estate}: the fixed models lack a quantile of {outcomes}")
        table = table_of(fixed_estate.models, frame)
        quantiles = pd.DataFrame(
            {outcome: fixed_estate.quantiles[outcome].predict(frame) for outcome in outcomes},
            index=frame.keys.index,
        )
        inputs[estate] = EstateInputs(
            rows=frame,
            stratum=given.stratum,
            quantiles=quantiles,
            prediction=table["prediction"],
            spread=table["spread"],
            routings=_routings(document, estate, given, Path(models_dir)),
            record=fixed.record["estates"][estate],
        )
    return inputs
