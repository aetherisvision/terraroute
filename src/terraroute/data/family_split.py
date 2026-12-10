"""Family-grouped, leakage-safe splitting for sweep-export label frames.

M2's exit gate requires Tier B's train/calibration/test split to hold out
whole *families* (product x region x season), not individual configs: two
geometry variants of the same physical observation, or two nearby-season
events from the same product+region, are not independent draws and must
never land on both sides of a split (docs/ROADMAP.md M2, "windows drawn to
enable whole-family holdouts"). ``terraroute/split.py::split_by_event``
already does event-level splitting but has no notion of family grouping,
and does not operate on ``SweepExportReader`` labels at all.

This module is deliberately sweep-export-generic: :func:`freeze_family_split`
takes a ``config_id -> family_key`` mapping supplied by the caller, not
Tier B's own schema, so it also applies to og's curvilinear sweeps once
their own family-key convention exists. :func:`tierb_family_key` is the
Tier-B-specific mapping, built from the ``event_index.json`` sidecar
``TierBSweepWriter`` writes alongside ``manifest.json``/``labels.arrow``.

Rubric element: Model Training.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

_SEASON_BY_MONTH = (
    "DJF",
    "DJF",
    "MAM",
    "MAM",
    "MAM",
    "JJA",
    "JJA",
    "JJA",
    "SON",
    "SON",
    "SON",
    "DJF",
)


def read_event_index(export_dir: str | Path) -> dict[str, dict[str, str]]:
    """Read the ``event_index.json`` sidecar written by ``TierBSweepWriter``."""

    path = Path(export_dir) / "event_index.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"{export_dir} has no event_index.json -- only TierBSweepWriter exports have one"
        )
    return json.loads(path.read_text())


def tierb_family_key(event_index: Mapping[str, Mapping[str, str]]) -> dict[str, str]:
    """Return ``config_id -> "product|region|season"`` for a Tier B event index.

    Season is the meteorological season (DJF/MAM/JJA/SON) of the recorded
    ``event_timestamp``'s month -- a deterministic function of already-stored
    data, not a value that needs its own column to stay in sync.
    """

    keys: dict[str, str] = {}
    for config_id, entry in event_index.items():
        # Fixed-offset slice assumes event_timestamp is ISO-8601
        # (YYYY-MM-DD...), which is how data/products/common.py writes it.
        month = int(entry["event_timestamp"][5:7])
        season = _SEASON_BY_MONTH[month - 1]
        keys[config_id] = f"{entry['product']}|{entry['region']}|{season}"
    return keys


def freeze_family_split(
    config_ids: Sequence[str],
    family_keys: Mapping[str, str],
    *,
    seed: int = 0,
    train_fraction: float = 0.60,
    calibration_fraction: float = 0.20,
) -> pd.DataFrame:
    """Assign every config_id to train/calibration/test by whole family.

    Families, not configs, are the unit being permuted and partitioned:
    every config sharing a family key lands in the same split. Returns a
    frame with columns ``config_id``/``family_key``/``split``, one row per
    config_id, in no particular row order.
    """

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must be between zero and one")
    if train_fraction + calibration_fraction >= 1:
        raise ValueError("train and calibration fractions must leave a test partition")

    config_ids = list(config_ids)
    if not config_ids:
        raise ValueError("config_ids must be non-empty")
    missing = sorted(set(config_ids) - set(family_keys))
    if missing:
        raise ValueError(f"family_keys is missing entries for {missing}")

    families = np.asarray(sorted({family_keys[c] for c in config_ids}))
    if len(families) < 5:
        raise ValueError(
            "need at least five distinct families for train/calibration/test "
            f"splitting, got {len(families)}: {sorted(families)}"
        )
    families = np.random.default_rng(seed).permutation(families)
    train_end = max(1, int(len(families) * train_fraction))
    calibration_end = max(
        train_end + 1, int(len(families) * (train_fraction + calibration_fraction))
    )
    calibration_end = min(calibration_end, len(families) - 1)
    train_families = set(families[:train_end])
    calibration_families = set(families[train_end:calibration_end])
    # The five-family minimum above guarantees train and test are each
    # non-empty (max(1, ...) and min(..., n-1) enforce that directly), but
    # not calibration: e.g. 5 families at train_fraction=0.8 leaves none
    # for it. A frozen split with an empty calibration bucket is a real
    # downstream defect (nothing to run conformal calibration against) that
    # would otherwise surface later and confusingly, not here where the
    # actual cause is visible.
    if not calibration_families:
        raise ValueError(
            f"{len(families)} families at train_fraction={train_fraction}, "
            f"calibration_fraction={calibration_fraction} leaves an empty "
            "calibration bucket -- use more families or different fractions"
        )

    def split_for(family: str) -> str:
        if family in train_families:
            return "train"
        if family in calibration_families:
            return "calibration"
        return "test"

    return pd.DataFrame(
        {
            "config_id": config_ids,
            "family_key": [family_keys[c] for c in config_ids],
            "split": [split_for(family_keys[c]) for c in config_ids],
        }
    )


_VALID_SPLIT_BUCKETS = frozenset({"train", "calibration", "validation", "test"})


def subdivide_train_split(
    assignments: pd.DataFrame,
    event_index: Mapping[str, Mapping[str, str]],
    *,
    seed: int = 0,
    validation_fraction: float = 0.25,
) -> pd.DataFrame:
    """Carve a ``"validation"`` bucket out of an already-frozen ``"train"`` split.

    Threshold-freeze decision item 1 (``business/capstone/notes/threshold-
    freeze-decisions-2026-09-02.md``): the decision-value gate must run on
    data that were not used to select hyperparameters or compute the
    conformal radius, and the existing ``calibration`` bucket already does
    both jobs -- reusing it a third time for the gate would be exactly the
    "triple duty" a reviewer would flag. This reassigns whole *families*
    (:func:`tierb_family_key`, applied fresh to ``event_index`` here rather
    than trusted from ``assignments``' own recorded ``family_key`` column,
    so a stale or hand-edited column cannot silently steer this split)
    currently in ``"train"`` to ``"validation"`` -- never touching
    ``"calibration"`` or ``"test"`` rows, which is what keeps this an
    honest three-way split rather than a fourth bucket carved from data
    already spent.

    Families are permuted with ``np.random.default_rng(seed)`` (the same
    pattern :func:`freeze_family_split` and ``terraroute/split.py::
    split_by_event`` both already use) and moved to ``"validation"`` in
    that permuted order until the validation family count reaches
    ``round(validation_fraction * n_train_families)`` -- "at least" that
    count is satisfied exactly, not approximated, since the move happens
    one whole family at a time. Raises if fewer than two train families
    would remain, mirroring :func:`freeze_family_split`'s own
    non-empty-bucket discipline: a split this small has nothing left to
    call "train" in any meaningful sense.

    Returns a copy of ``assignments`` with only the ``split`` column
    changed for the moved rows -- every other column, and every
    calibration/test row, is untouched.
    """

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")

    train_rows = assignments.loc[assignments["split"] == "train"]
    if train_rows.empty:
        raise ValueError("assignments has no train rows to subdivide")

    family_keys = tierb_family_key(event_index)
    missing = sorted(set(train_rows["config_id"]) - set(family_keys))
    if missing:
        raise ValueError(f"event_index is missing entries for {missing}")

    if "family_key" in train_rows.columns:
        recorded = train_rows.set_index("config_id")["family_key"]
        derived = recorded.index.to_series().map(family_keys)
        disagreeing = sorted(recorded.index[derived.to_numpy() != recorded.to_numpy()])
        if disagreeing:
            raise ValueError(
                "event_index family keys disagree with assignments' own recorded "
                f"family_key for {disagreeing}"
            )

    train_families = np.asarray(sorted({family_keys[c] for c in train_rows["config_id"]}))
    target = round(validation_fraction * len(train_families))
    permuted = np.random.default_rng(seed).permutation(train_families)
    validation_families = set(permuted[:target])
    remaining_train_families = len(train_families) - len(validation_families)
    if remaining_train_families < 2:
        raise ValueError(
            f"subdividing {len(train_families)} train family(ies) at "
            f"validation_fraction={validation_fraction} would leave only "
            f"{remaining_train_families} train family(ies); need at least 2"
        )

    result = assignments.copy()
    config_family = result["config_id"].map(family_keys)
    is_validation = (result["split"] == "train") & config_family.isin(validation_families)
    result.loc[is_validation, "split"] = "validation"
    return result


def write_split_assignments(assignments: pd.DataFrame, path: str | Path) -> None:
    """Write a ``split_assignments.csv`` sidecar (mirrors mvp.py's convention:
    same filename and shape, different columns -- config_id/family_key/split
    here vs. mvp.py's event_id/split)."""

    Path(path).write_text(assignments.to_csv(index=False))


def read_split_assignments(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def validate_split_coverage(config_ids: Sequence[str], assignments: pd.DataFrame) -> None:
    """Raise ``ValueError`` unless ``assignments`` exactly, losslessly, and
    leak-freely covers ``config_ids``.

    Checked against ``assignments``' own recorded ``family_key`` column
    (written by :func:`freeze_family_split`) rather than a family-key
    mapping supplied again at validation time, so a frozen split has one
    source of truth for which family each of its rows belongs to.

    Also rejects any ``split`` value outside :data:`_VALID_SPLIT_BUCKETS`
    (``"train"``/``"calibration"``/``"validation"``/``"test"``) -- added
    when :func:`subdivide_train_split` introduced ``"validation"`` as a
    fourth accepted bucket, so a typo'd or stale split label fails loud
    here instead of silently passing every other coverage/leakage check.
    """

    problems: list[str] = []
    wanted = set(config_ids)
    assigned = set(assignments["config_id"])

    unknown_buckets = sorted(set(assignments["split"].dropna()) - _VALID_SPLIT_BUCKETS)
    if unknown_buckets:
        problems.append(
            f"unknown split bucket(s) {unknown_buckets}; valid buckets are "
            f"{sorted(_VALID_SPLIT_BUCKETS)}"
        )

    missing = sorted(wanted - assigned)
    if missing:
        problems.append(f"{len(missing)} config_id(s) have no split assignment: {missing}")
    orphaned = sorted(assigned - wanted)
    if orphaned:
        problems.append(
            f"{len(orphaned)} split assignment(s) reference unknown config_id(s): {orphaned}"
        )

    duplicated = sorted(set(assignments["config_id"][assignments["config_id"].duplicated()]))
    if duplicated:
        problems.append(
            f"{len(duplicated)} config_id(s) have more than one split assignment: {duplicated}"
        )

    covered = assignments[assignments["config_id"].isin(wanted)]
    splits_per_family = covered.groupby("family_key")["split"].unique()
    leaking = splits_per_family[splits_per_family.map(len) > 1]
    if len(leaking):
        problems.append(
            "family(ies) span more than one split, which leaks a family across "
            f"train/calibration/test: {leaking.map(sorted).to_dict()}"
        )

    if problems:
        raise ValueError("; ".join(problems))


__all__ = [
    "freeze_family_split",
    "read_event_index",
    "read_split_assignments",
    "subdivide_train_split",
    "tierb_family_key",
    "validate_split_coverage",
    "write_split_assignments",
]
