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
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from terraroute.data.contract import normalize_quantity_class
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.calibration.run import EXPORT_FILES, RunRefused, estate_exports
from terraroute.study.features.frame import SPLIT_FILE, LadderFrame, load_ladder_frame
from terraroute.study.preregistration import ToleranceLevels, Wave1ToleranceLevels

ESTATES = ("mrms", "imerg")
METHOD = "bilinear"
OUTCOME = "rmse"
PERCENTILES = (50, 75, 90)
SCHEMA = "terraroute-tolerance-levels/1"
WAVE1_SCHEMA = "terraroute-tolerance-levels-wave1/1"
WAVE1_NRMSE_OUTCOME = "nrmse"
WAVE1_CONSERVATION_OUTCOME = "conservation_defect_rel"
WAVE1_VECTOR_OUTCOMES = ("vector_rmse", "vector_curl_rmse", "vector_divergence_rmse")
WAVE1_DEFAULT_CONSERVATION_LEVELS: tuple[float, ...] = (1e-4, 1e-3, 1e-2)
WAVE1_DEFAULT_NORMALIZATION_BASIS = "pre-execution source scale (scale_src)"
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


def train_outcome_values(
    frame: LadderFrame,
    *,
    outcome: str = WAVE1_NRMSE_OUTCOME,
    method: str | None = METHOD,
    semantics: Sequence[str] = (),
    take_abs: bool = False,
) -> pd.Series:
    """Extract train-only outcome values per config for Wave-1 tolerance anchoring.

    Strictly filters to ``train`` rows (never validation/calibration/test),
    optionally filtering to ``method`` and normalized ``QuantityClass`` values,
    and refuses duplicate config rows, empty results, or non-finite values.
    """
    rows = frame.rows("train")
    if outcome not in rows.outcomes.columns:
        raise ValueError(f"outcome {outcome!r} is missing from train.outcomes")

    keep = np.ones(len(rows.keys), dtype=bool)
    if method is not None:
        keep &= (rows.inputs["method"].astype(str) == method).to_numpy()
    if semantics:
        if "semantics" not in rows.inputs.columns:
            raise ValueError("semantics filter requires 'semantics' in frame.inputs")
        allowed = {normalize_quantity_class(s) for s in semantics}
        qclasses = rows.inputs["semantics"].astype(str).map(normalize_quantity_class)
        keep &= qclasses.isin(allowed).to_numpy()

    raw_vals = rows.outcomes[outcome].to_numpy(dtype=float)[keep]
    if take_abs:
        raw_vals = np.abs(raw_vals)
    values = pd.Series(
        raw_vals,
        index=pd.Index(rows.keys["config_id"].to_numpy()[keep], name="config_id"),
        name=outcome,
    )
    repeated = values.index[values.index.duplicated()].unique()
    if len(repeated):
        label = method or "filtered"
        raise ValueError(
            f"{len(repeated)} config(s) have more than one {label} train row for {outcome}, "
            f"the first being {repeated[0]}"
        )
    if values.empty:
        label = method or "filtered"
        raise ValueError(f"there are no {label} train rows for {outcome}")
    bad = int((~np.isfinite(values.to_numpy())).sum())
    if bad:
        label = method or "filtered"
        raise ValueError(f"{bad} {label} train row(s) have a non-finite {outcome}")
    return values


def _percentile_levels(values: pd.Series, percentiles: Sequence[int]) -> Levels:
    raw = tuple(
        float(x) for x in np.percentile(values.to_numpy(dtype=float), percentiles, method="linear")
    )
    rounded = tuple(float(format(x, ".2g")) for x in raw)
    return Levels(raw, rounded)  # type: ignore[arg-type]


def wave1_nrmse_tolerance(
    estate: str,
    frame: LadderFrame,
    *,
    method: str = METHOD,
    percentiles: tuple[int, ...] = PERCENTILES,
    normalization_basis: str = WAVE1_DEFAULT_NORMALIZATION_BASIS,
) -> tuple[Wave1ToleranceLevels, Levels]:
    """Compute validated pre-execution scale-normalized ``nrmse`` tolerance levels from train."""
    values = train_outcome_values(frame, outcome=WAVE1_NRMSE_OUTCOME, method=method)
    found = _percentile_levels(values, percentiles)
    try:
        tol = Wave1ToleranceLevels(
            estate=estate,  # type: ignore[arg-type]
            outcome=WAVE1_NRMSE_OUTCOME,
            scale_normalized=True,
            normalization_basis=normalization_basis,
            levels=found.rounded,
        )
    except ValueError as refusal:
        raise ValueError(
            f"{estate}: the nrmse levels are refused ({refusal}); raw percentiles "
            f"{[repr(x) for x in found.raw]}, rounded {list(found.rounded)}"
        ) from refusal
    return tol, found


def wave1_physical_tolerances(
    estate: str,
    frame: LadderFrame,
    *,
    method: str = METHOD,
    percentiles: tuple[int, ...] = PERCENTILES,
    conservation_levels: tuple[float, ...] = WAVE1_DEFAULT_CONSERVATION_LEVELS,
    include_conservation: bool | None = None,
    include_vector_metrics: bool = False,
    normalization_basis: str = WAVE1_DEFAULT_NORMALIZATION_BASIS,
) -> tuple[Wave1ToleranceLevels, ...]:
    """Build matched-length Wave-1 ``NRMSE`` + physical/conservation tolerance grids for an estate.

    Always includes the scale-normalized ``nrmse`` grid anchored strictly on
    train rows. Adds ``conservation_defect_rel`` tolerances for extensive
    classes (``flux_extensive`` / ``cell_total``) when present (or requested),
    and optional vector physical tolerances when ``include_vector_metrics=True``.
    All returned grids share the same number of levels so they plug directly
    into :class:`~terraroute.study.preregistration.Wave1Preregistration`.
    """
    nrmse_tol, _ = wave1_nrmse_tolerance(
        estate,
        frame,
        method=method,
        percentiles=percentiles,
        normalization_basis=normalization_basis,
    )
    grids: list[Wave1ToleranceLevels] = [nrmse_tol]

    train = frame.rows("train")
    present_classes: set[str] = set()
    if "semantics" in train.inputs.columns and not train.inputs.empty:
        present_classes = set(train.inputs["semantics"].astype(str).map(normalize_quantity_class))

    extensive_present = tuple(sorted(present_classes & {"flux_extensive", "cell_total"}))
    want_conservation = (
        bool(extensive_present) if include_conservation is None else include_conservation
    )
    if want_conservation:
        if len(conservation_levels) != len(nrmse_tol.levels):
            raise ValueError(
                f"conservation_levels length ({len(conservation_levels)}) must match "
                f"nrmse levels length ({len(nrmse_tol.levels)})"
            )
        cons_semantics = extensive_present or ("flux_extensive", "cell_total")
        grids.append(
            Wave1ToleranceLevels(
                estate=estate,  # type: ignore[arg-type]
                outcome=WAVE1_CONSERVATION_OUTCOME,
                scale_normalized=True,
                normalization_basis="relative area-integral flux conservation defect",
                levels=conservation_levels,
                semantics=cons_semantics,
            )
        )

    if include_vector_metrics and "vector" in present_classes:
        for outcome in WAVE1_VECTOR_OUTCOMES:
            if outcome not in train.outcomes.columns:
                continue
            vals = train_outcome_values(
                frame,
                outcome=outcome,
                method=method,
                semantics=("vector",),
            )
            found = _percentile_levels(vals, percentiles)
            grids.append(
                Wave1ToleranceLevels(
                    estate=estate,  # type: ignore[arg-type]
                    outcome=outcome,
                    scale_normalized=False,
                    normalization_basis="train vector physical metric percentiles",
                    levels=found.rounded,
                    semantics=("vector",),
                )
            )

    return tuple(grids)


def build_wave1_tolerance_record(
    estate_frames: Mapping[str, LadderFrame],
    *,
    method: str = METHOD,
    percentiles: tuple[int, ...] = PERCENTILES,
    conservation_levels: tuple[float, ...] = WAVE1_DEFAULT_CONSERVATION_LEVELS,
    include_vector_metrics: bool = False,
    normalization_basis: str = WAVE1_DEFAULT_NORMALIZATION_BASIS,
) -> dict[str, object]:
    """Assemble a JSON-serializable Wave-1 tolerance record across declared estates."""
    if not estate_frames:
        raise ValueError("estate_frames must not be empty")
    estates_out: dict[str, object] = {}
    tolerances_out: list[dict[str, object]] = []
    for estate, frame in estate_frames.items():
        nrmse_tol, found = wave1_nrmse_tolerance(
            estate,
            frame,
            method=method,
            percentiles=percentiles,
            normalization_basis=normalization_basis,
        )
        grids = wave1_physical_tolerances(
            estate,
            frame,
            method=method,
            percentiles=percentiles,
            conservation_levels=conservation_levels,
            include_vector_metrics=include_vector_metrics,
            normalization_basis=normalization_basis,
        )
        train = frame.rows("train")
        estates_out[estate] = {
            "train_configs": int(train.keys["config_id"].nunique()),
            "train_families": int(train.keys["family"].nunique()),
            "nrmse_raw_percentiles": list(found.raw),
            "nrmse_levels": list(nrmse_tol.levels),
            "outcomes": [grid.outcome for grid in grids],
        }
        for grid in grids:
            tolerances_out.append(grid.model_dump(mode="json"))
    return {
        "schema_version": WAVE1_SCHEMA,
        "method": method,
        "percentiles": list(percentiles),
        "normalization_basis": normalization_basis,
        "estates": estates_out,
        "tolerances": tolerances_out,
    }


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
