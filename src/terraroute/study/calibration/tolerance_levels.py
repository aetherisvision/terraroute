"""Preregistration tolerances: the ``rmse`` levels of MRMS and IMERG, from train rows.

``python -m terraroute.study.calibration.tolerance_levels EXPORTS OUT``
applies the owner's rule (``RULE``) and writes one record, ``tolerance-levels.json``,
that names its inputs by hash and the commit that made it. The estates writer stores
raw ``rmse`` in product units, so the normalized budgets of the September study do not
carry over to these two estates.

``labels.arrow`` holds every development split; the loader returns train and
validation rows and this command keeps train.

Per estate the command pools the exports, keeps the bilinear train rows (one per
config), and takes three percentiles of their ``rmse``. The record carries the raw
percentiles, the rounded levels, the counts, the SHA-256 of every file read and of
``SHA256SUMS``. Each estate's entry is validated as a ``ToleranceLevels`` before
anything is written, so equal or zero levels are refused with the schema's message.
The record is created, never overwritten.

Rubric element: Model Optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.calibration.run import EXPORT_FILES, RunRefused, estate_exports
from terraroute.study.features.frame import SPLIT_FILE, LadderFrame, load_ladder_frame
from terraroute.study.preregistration import ToleranceLevels

ESTATES = ("mrms", "imerg")
METHOD = "bilinear"
OUTCOME = "rmse"
PERCENTILES = (50, 75, 90)
SCHEMA = "terraroute-tolerance-levels/1"
RECORD_NAME = "tolerance-levels.json"
RULE = (
    "three levels per product at the 50th, 75th and 90th percentiles of always-bilinear's "
    "per-config `rmse` on that estate's development train rows only, rounded to two "
    "significant figures"
)
PERCENTILE_DEFINITION = (
    "numpy.percentile(values, [50, 75, 90], method='linear') over the population of every "
    "train config with a bilinear row; the always-bilinear figures in STUDY.md are on "
    "complete configs only"
)
ROUNDING_DEFINITION = (
    "float(format(x, '.2g')): two significant figures of the exact binary value, a tie "
    "going to the even digit (0.125 gives 0.12)"
)


class Levels(NamedTuple):
    """The three percentiles at full precision and the same three rounded."""

    raw: tuple[float, float, float]
    rounded: tuple[float, float, float]


def bilinear_train_rmse(frame: LadderFrame) -> pd.Series:
    """The ``rmse`` of the bilinear train rows, one per config, indexed by ``config_id``.

    Refuses a config with more than one bilinear row, an empty result and any
    non-finite value. A train config with no bilinear row is not refused here.
    """
    rows = frame.rows("train")
    keep = (rows.inputs["method"] == METHOD).to_numpy()
    values = pd.Series(
        rows.outcomes[OUTCOME].to_numpy(dtype=float)[keep],
        index=pd.Index(rows.keys["config_id"].to_numpy()[keep], name="config_id"),
        name=OUTCOME,
    )
    repeated = values.index[values.index.duplicated()].unique()
    if len(repeated):
        raise ValueError(
            f"{len(repeated)} config(s) have more than one {METHOD} train row, "
            f"the first being {repeated[0]}"
        )
    if values.empty:
        raise ValueError(f"there are no {METHOD} train rows")
    bad = int((~np.isfinite(values.to_numpy())).sum())
    if bad:
        raise ValueError(f"{bad} {METHOD} train row(s) have a non-finite {OUTCOME}")
    return values


def levels(values: pd.Series) -> Levels:
    """The 50th, 75th and 90th percentiles of ``values``, raw and rounded.

    The percentile is ``np.percentile(values, PERCENTILES, method="linear")``: linear
    interpolation between order statistics. The rounding is ``float(format(x, ".2g"))``
    on each percentile: two significant figures of the exact binary value, a tie going
    to the even digit (``0.125`` gives ``0.12``). These two definitions are what the
    preregistration's number means.
    """
    raw = tuple(
        float(x) for x in np.percentile(values.to_numpy(dtype=float), PERCENTILES, method="linear")
    )
    rounded = tuple(float(format(x, ".2g")) for x in raw)
    return Levels(raw, rounded)  # type: ignore[arg-type]


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _estate_entry(estate: str, exports: list[Path], exports_root: Path, require_pairs: bool):
    pooled = pool_frames(
        load_ladder_frame(export, require_pairs=require_pairs) for export in exports
    )
    train = pooled.rows("train")
    values = bilinear_train_rmse(pooled)
    found = levels(values)
    try:
        ToleranceLevels(estate=estate, outcome=OUTCOME, levels=found.rounded)
    except ValueError as refusal:
        raise ValueError(
            f"{estate}: the levels are refused ({refusal}); raw percentiles "
            f"{[repr(x) for x in found.raw]}, rounded {list(found.rounded)}"
        ) from refusal
    configs = train.keys["config_id"]
    methods = train.inputs["method"]
    per_config = methods.groupby(configs.to_numpy()).nunique()
    used = (methods == METHOD).to_numpy()
    files = {}
    for export in exports:
        names = [*EXPORT_FILES, *([SPLIT_FILE] if (export / SPLIT_FILE).is_file() else [])]
        for name in names:
            files[(export / name).relative_to(exports_root).as_posix()] = _file_hash(export / name)
    entry = {
        "exports": len(exports),
        "train_configs": int(configs.nunique()),
        "train_configs_with_bilinear": int(len(values)),
        "train_configs_complete": int((per_config == methods.nunique()).sum()),
        "train_families": int(train.keys["family"][used].nunique()),
        "raw_percentiles": list(found.raw),
        "levels": list(found.rounded),
        "files": dict(sorted(files.items())),
    }
    return entry


def run(
    exports_root: str | Path,
    out: str | Path,
    *,
    estates_dir: str | Path = "data/estates",
    require_pairs: bool = True,
) -> Path:
    """Compute the levels of both estates and write the record into ``out``, create-only."""
    exports_root, out, estates_dir = Path(exports_root), Path(out), Path(estates_dir)
    found = estate_exports(estates_dir, exports_root)
    missing = [estate for estate in ESTATES if not found.get(estate)]
    if missing:
        raise RunRefused(f"no export of {', '.join(missing)} under {exports_root}")
    estates = {
        estate: _estate_entry(estate, found[estate], exports_root, require_pairs)
        for estate in ESTATES
    }
    record = {
        "schema_version": SCHEMA,
        "rule": RULE,
        "method": METHOD,
        "outcome": OUTCOME,
        "percentiles": list(PERCENTILES),
        "percentile_definition": PERCENTILE_DEFINITION,
        "rounding_definition": ROUNDING_DEFINITION,
        "commit": os.environ.get("GIT_COMMIT", "unknown"),
        "require_pairs": require_pairs,
        "sha256sums_sha256": _file_hash(estates_dir / "SHA256SUMS"),
        "estates": estates,
        "tolerances": [
            {"estate": estate, "outcome": OUTCOME, "levels": estates[estate]["levels"]}
            for estate in ESTATES
        ],
    }
    text = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    path = out / RECORD_NAME
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
    except FileExistsError:
        raise RunRefused(f"{path} exists; a record is written once") from None
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute the MRMS and IMERG rmse tolerance levels from always-bilinear's "
        "per-config rmse on the development train rows, and write the record."
    )
    parser.add_argument("exports", type=Path, help="root of the development exports")
    parser.add_argument("out", type=Path, help="directory the record is written to")
    parser.add_argument("--estates", default="data/estates", help="the estates' record")
    parser.add_argument("--labels-only", action="store_true", help="open copies without pairs")
    args = parser.parse_args(argv)
    try:
        path = run(
            args.exports, args.out, estates_dir=args.estates, require_pairs=not args.labels_only
        )
    except (RunRefused, ValueError) as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 1
    record = json.loads(path.read_text(encoding="utf-8"))
    for estate in ESTATES:
        entry = record["estates"][estate]
        shown = " ".join(str(x) for x in entry["levels"])
        print(
            f"{estate} {OUTCOME} levels: {shown} "
            f"({entry['train_configs_with_bilinear']} train configs, "
            f"{entry['train_families']} families)"
        )
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
