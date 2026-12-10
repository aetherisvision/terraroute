"""Save and load the fitted H1 rungs, pinned by two hashes (preregistration J9 (c)).

The H1 rungs are fitted on train rows before the freeze and saved. The preregistration
pins, per (estate, seed), the sha256 of the model file and the sha256 of the model's
predictions on the validation rows. The confirmatory job loads the saved files and fits
nothing, so what it scores is the model the preregistration pinned.

* Rung 2 (:class:`AdditiveModel`) and rung 3 (:class:`BoostedModel`) are stored as a pickle.
  A pickle runs code when it is read, so the loader hashes the file bytes first, refuses a
  mismatch, and only then deserialises those same bytes (one read, so the file cannot change
  between the check and the use).
* Rung 4 (:class:`CnnModel`) keeps its own ``save`` and ``load`` (tensors and numbers, read
  with ``weights_only=True``). The loader hashes the file first, then calls ``CnnModel.load``.
* The expected-error routing fits nothing across configs and has nothing to save.

Two commands, both reading train and validation rows only (the loaders' default splits;
``calibration`` and ``test`` are never named)::

    python -m terraroute.study.baselines.saved fit --rung 3 --estate mrms \
        --out DIR EXPORT [EXPORT ...]
    python -m terraroute.study.baselines.saved verify --pins DIR/pins.json \
        --models DIR EXPORT [EXPORT ...]

``fit`` writes one file per (estate, seed) and ``DIR/pins.json``. ``verify`` loads each
file, fits nothing, predicts the validation rows and exits 1 on any file or prediction
hash mismatch.

Rubric element: Model Training.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from terraroute.study.baselines.additive import AdditiveModel
from terraroute.study.baselines.gradient_boosting import BoostedModel
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.features.frame import LadderFrame, load_ladder_frame
from terraroute.study.preregistration import resolve_module

PINS_SCHEMA = "terraroute-h1-pins/1"
PINS_NAME = "pins.json"
RUNG_MODULES = {
    2: "terraroute.study.baselines.additive",
    3: "terraroute.study.baselines.gradient_boosting",
    4: "terraroute.study.baselines.cnn",
}
_SUFFIX = {2: ".bin", 3: ".bin", 4: ".pt"}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ESTATE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class SavedModelRefused(ValueError):
    """Raised when a saved model file or its predictions do not match their pins."""


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prediction_sha256(predictions: pd.Series, frame: LadderFrame) -> str:
    """The SHA-256 the preregistration pins for a model's predictions on ``frame``.

    Definition: take each row's prediction, order the rows by (``config_id``, ``method``),
    both ascending as strings (``config_id`` from ``frame.keys``, ``method`` from
    ``frame.inputs``), write the predictions in that order as little-endian IEEE 754
    float64 (numpy ``<f8``) with no header, separator or padding, and hash the bytes with
    SHA-256. ``predictions`` is aligned to ``frame`` by index. A (config, method) pair that
    appears twice, a prediction that is missing or not finite, and a prediction without a
    row (or the reverse) are refused, because the order would not be defined or the hash
    would hide the fault. ``-0.0`` and ``0.0`` hash differently; nothing is rounded.
    """
    index = frame.keys.index
    if len(index) == 0:
        raise ValueError("the frame has no rows; there is nothing to pin")
    if not frame.inputs.index.equals(index):
        raise ValueError("the frame's keys and inputs are not row-aligned")
    if len(predictions) != len(index) or set(predictions.index) != set(index):
        raise ValueError("the predictions are not those of the frame's rows")
    table = pd.DataFrame(
        {
            "config_id": frame.keys["config_id"].astype(str),
            "method": frame.inputs["method"].astype(str),
            "value": predictions.reindex(index).astype(float),
        }
    )
    if table.duplicated(["config_id", "method"]).any():
        raise ValueError("a (config_id, method) pair appears on more than one row")
    if not np.isfinite(table["value"].to_numpy()).all():
        raise ValueError("a prediction is missing or not finite")
    ordered = table.sort_values(["config_id", "method"], kind="mergesort")
    data = ordered["value"].to_numpy(dtype="<f8").tobytes()
    return hashlib.sha256(data).hexdigest()


class _LegacyModuleUnpickler(pickle.Unpickler):
    """Map pre-rename ``terra_downscale`` module paths when loading frozen pickles."""

    def find_class(self, module: str, name: str):
        if module.startswith("terra_downscale.terraroute."):
            module = "terraroute." + module[len("terra_downscale.terraroute.") :]
        elif module == "terra_downscale.terraroute":
            module = "terraroute"
        elif module.startswith("terra_downscale."):
            module = "terraroute." + module[len("terra_downscale.") :]
        elif module == "terra_downscale":
            module = "terraroute"
        return super().find_class(module, name)


def _deserialise(data: bytes):
    """The one place a pickle is read. It is reached only with bytes whose hash matched."""
    return _LegacyModuleUnpickler(io.BytesIO(data)).load()  # noqa: S301, sha256 matched pin


def _verified_bytes(path: str | Path, expected_sha256: str) -> bytes:
    if not _SHA256.fullmatch(str(expected_sha256)):
        raise SavedModelRefused(f"{expected_sha256!r} is not a lower-case sha256")
    data = Path(path).read_bytes()
    found = hashlib.sha256(data).hexdigest()
    if found != expected_sha256:
        raise SavedModelRefused(
            f"{path} has sha256 {found}, not the pinned {expected_sha256}; nothing was loaded"
        )
    return data


def _write_new(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:  # exclusive: a saved model is never overwritten
        handle.write(data)


def _save_pickle(model: object, path: str | Path) -> str:
    data = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    _write_new(Path(path), data)
    return hashlib.sha256(data).hexdigest()


def _load_pickle(path: str | Path, expected_sha256: str, kind: type):
    model = _deserialise(_verified_bytes(path, expected_sha256))
    if not isinstance(model, kind):
        raise SavedModelRefused(f"{path} holds a {type(model).__name__}, not a {kind.__name__}")
    return model


def save_boosted(model: BoostedModel, path: str | Path) -> str:
    """Write rung 3 to ``path`` (which must not exist) and return the file's sha256."""
    return _save_pickle(model, path)


def load_boosted(path: str | Path, expected_sha256: str) -> BoostedModel:
    """Read rung 3. The file's hash is checked first; a mismatch raises before any unpickling."""
    return _load_pickle(path, expected_sha256, BoostedModel)


def save_additive(model: AdditiveModel, path: str | Path) -> str:
    """Write rung 2 to ``path`` (which must not exist) and return the file's sha256."""
    return _save_pickle(model, path)


def load_additive(path: str | Path, expected_sha256: str) -> AdditiveModel:
    """Read rung 2. The file's hash is checked first; a mismatch raises before any unpickling."""
    return _load_pickle(path, expected_sha256, AdditiveModel)


def save_cnn(model, path: str | Path) -> str:
    """Write rung 4 with ``CnnModel.save`` to ``path`` (which must not exist); return its sha256."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; a saved model is never overwritten")
    model.save(path)
    return file_sha256(path)


def load_cnn(path: str | Path, expected_sha256: str, fields: Mapping[str, Path]):
    """Read rung 4 with ``CnnModel.load``, after the file's hash matched.

    ``CnnModel.load`` takes a path and reads it with ``torch.load(weights_only=True)``, which
    does not run code. The hash is checked first; the file is then read once more by the
    loader, so a change between the two reads is not caught here.
    """
    from terraroute.study.baselines.cnn import CnnModel

    _verified_bytes(path, expected_sha256)
    return CnnModel.load(Path(path), fields)


def load_model(
    module: str, path: str | Path, expected_sha256: str, fields: Mapping[str, Path] | None = None
):
    """Load the saved model of the rung whose ``module`` the preregistration names."""
    resolved = resolve_module(module)
    if resolved == RUNG_MODULES[2]:
        return load_additive(path, expected_sha256)
    if resolved == RUNG_MODULES[3]:
        return load_boosted(path, expected_sha256)
    if resolved == RUNG_MODULES[4]:
        if fields is None:
            raise ValueError("rung 4 needs the pair file of every config it will predict")
        return load_cnn(path, expected_sha256, fields)
    raise SavedModelRefused(f"{module} is not a rung with saved models; they are {RUNG_MODULES}")


def load_validation(
    exports: Iterable[Path], *, require_pairs: bool = True
) -> tuple[LadderFrame, dict[str, Path]]:
    """The pooled validation rows of ``exports`` and the pair file of each of their configs.

    Only the ``validation`` split is named, so calibration and test rows are never read.
    """
    frames, fields = [], {}
    for export in exports:
        frame = load_ladder_frame(export, splits=("validation",), require_pairs=require_pairs)
        frames.append(frame)
        for config in frame.keys["config_id"].unique():
            fields[config] = Path(export) / "pairs" / f"{config}.nc"
    if not frames:
        raise ValueError("no export was given")
    pooled = pool_frames(frames)
    if not (pooled.keys["split"] == "validation").all():
        raise ValueError("the frame holds rows of another split than validation")
    return pooled, fields


def check_prediction_pin(model, frame: LadderFrame, expected_sha256: str, label: str) -> None:
    """Predict ``frame`` with a loaded model and refuse a hash other than the pin."""
    found = prediction_sha256(model.predict(frame), frame)
    if found != expected_sha256:
        raise SavedModelRefused(
            f"{label}: the validation predictions hash to {found}, not the pinned {expected_sha256}"
        )


def _model_name(rung: int, estate: str, seed: int) -> str:
    return f"rung-{rung}-{estate}-seed{seed}{_SUFFIX[rung]}"


def _fit_and_save(rung: int, train: LadderFrame, fields, seed: int, path: Path):
    if rung == 2:
        model = AdditiveModel.fit(train)
        return model, save_additive(model, path)
    if rung == 3:
        model = BoostedModel.fit(train, random_state=seed)
        return model, save_boosted(model, path)
    from terraroute.study.baselines.cnn import CnnModel

    model = CnnModel.fit(train, fields, seed=seed)
    return model, save_cnn(model, path)


def fit(
    rung: int,
    estate: str,
    exports: Sequence[Path],
    out: str | Path,
    seeds: Sequence[int],
    *,
    require_pairs: bool = True,
) -> Path:
    """Fit ``rung`` on the train rows of ``exports``, save one file per seed, write the pins.

    ``out`` is refused when it already holds a pins file or a model file, before anything
    is fitted. Predictions are made on the validation rows of the same exports.
    """
    if rung not in RUNG_MODULES:
        raise ValueError(f"rung {rung} has no saved model; the rungs are {sorted(RUNG_MODULES)}")
    if not _ESTATE.fullmatch(estate):
        raise ValueError(f"{estate!r} is not a usable estate name")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("the seeds must be distinct non-negative integers, at least one")
    if rung == 2 and seeds != (0,):
        raise ValueError("rung 2 is fitted without a random number: its one seed is 0")
    out = Path(out)
    if out.exists() and any(
        p.name == PINS_NAME or p.suffix in set(_SUFFIX.values()) for p in out.iterdir()
    ):
        raise FileExistsError(f"{out} already holds a model or a pins file; use a new folder")
    exports = [Path(export) for export in exports]
    if not exports:
        raise ValueError("no export was given")

    frames, fields = [], {}
    for export in exports:
        frame = load_ladder_frame(export, require_pairs=require_pairs)  # train and validation
        frames.append(frame)
        for config in frame.keys["config_id"].unique():
            fields[config] = export / "pairs" / f"{config}.nc"
    pooled = pool_frames(frames)
    train, validation = pooled.rows("train"), pooled.rows("validation")
    if len(validation.keys) == 0:
        raise ValueError("the frame has no rows; there is nothing to pin")

    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for seed in seeds:
        name = _model_name(rung, estate, seed)
        model, digest = _fit_and_save(rung, train, fields, seed, out / name)
        entries.append(
            {
                "estate": estate,
                "seed": seed,
                "file": name,
                "sha256": digest,
                "validation_predictions_sha256": prediction_sha256(
                    model.predict(validation), validation
                ),
            }
        )
        print(f"saved {name} sha256 {digest}", flush=True)
    record = {"schema_version": PINS_SCHEMA, "rung": rung, "models": entries}
    commit = os.environ.get("GIT_COMMIT", "").strip()
    if commit:
        record["git_commit"] = commit
    path = out / PINS_NAME
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def read_pins(path: str | Path) -> dict:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("schema_version") != PINS_SCHEMA or record.get("rung") not in RUNG_MODULES:
        raise ValueError(f"{path} is not a pins file of schema {PINS_SCHEMA}")
    keys = [(entry["estate"], entry["seed"]) for entry in record["models"]]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path} pins one (estate, seed) twice")
    return record


def verify(
    pins: str | Path,
    models: str | Path,
    exports: Sequence[Path],
    *,
    estate: str | None = None,
    require_pairs: bool = True,
) -> int:
    """Load each pinned model, fit nothing, and check both hashes. Returns the mismatch count."""
    record = read_pins(pins)
    module = RUNG_MODULES[record["rung"]]
    entries = [e for e in record["models"] if estate is None or e["estate"] == estate]
    if not entries:
        raise ValueError(f"{pins} pins no model of estate {estate!r}")
    validation, fields = load_validation(exports, require_pairs=require_pairs)
    failures = 0
    for entry in entries:
        label = f"{entry['estate']} seed {entry['seed']} ({entry['file']})"
        try:
            model = load_model(module, Path(models) / entry["file"], entry["sha256"], fields)
            check_prediction_pin(model, validation, entry["validation_predictions_sha256"], label)
        except (SavedModelRefused, OSError) as refusal:
            failures += 1
            print(f"MISMATCH {label}: {refusal}", file=sys.stderr)
        else:
            print(f"ok {label}")
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    fitting = commands.add_parser("fit", help="fit on train rows, save, write pins.json")
    fitting.add_argument("--rung", type=int, required=True, choices=sorted(RUNG_MODULES))
    fitting.add_argument("--estate", required=True)
    fitting.add_argument("--seeds", nargs="+", type=int)
    fitting.add_argument("--out", type=Path, required=True)
    fitting.add_argument("--labels-only", action="store_true", help="exports without pairs")
    fitting.add_argument("exports", nargs="+", type=Path)

    checking = commands.add_parser("verify", help="load each saved model and check both hashes")
    checking.add_argument("--pins", type=Path, required=True)
    checking.add_argument("--models", type=Path, required=True)
    checking.add_argument("--estate", help="check the pins of this estate only")
    checking.add_argument("--labels-only", action="store_true", help="exports without pairs")
    checking.add_argument("exports", nargs="+", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            seeds = args.seeds
            if seeds is None:
                from terraroute.study.baselines.cnn import SEEDS

                seeds = list(SEEDS) if args.rung == 4 else [0]
            path = fit(
                args.rung,
                args.estate,
                args.exports,
                args.out,
                seeds,
                require_pairs=not args.labels_only,
            )
            print(f"written: {path}")
            return 0
        failures = verify(
            args.pins,
            args.models,
            args.exports,
            estate=args.estate,
            require_pairs=not args.labels_only,
        )
    except (OSError, ValueError, RuntimeError, KeyError) as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
