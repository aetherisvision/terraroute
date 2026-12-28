"""The ladder's data contract: one export as keys, inputs and outcomes (Phase 3).

Every rung of the model ladder reads an export through
:func:`load_ladder_frame`. The loader returns three tables with one row per
candidate plan and a shared index, so a rung fits on a table and has no list
of column names to remember.

``keys`` holds ``config_id``, ``family`` and ``split``. The event is the
config, which is one field on one source grid with one target grid and all
its plans (publication plan, Section 4.1). The split is assigned by family, and a
family holds every event cut from one field, so no event has rows in two
splits.

``inputs`` holds what a user knows before any plan runs. These are the cell
sizes and window extents in kilometres on the ground along each axis
(standing rule 5), the resolution ratio, the features of the coarse source
field, and the categorical columns including the candidate ``method``.
Degrees and the window's latitude and longitude bounds are left out, so no
input is a position. The ground distances still carry the cosine of the
window's centre latitude, as rule 5 requires, so a window can be told from
its distances. Families never cross splits, so this does not move rows
between them.

``outcomes`` holds what only running a plan against the reference measures.

Rows flagged ``vacuous-exact-agreement`` are dropped, as in the September
loader (``terraroute.tierb_data``), whose outcome and categorical lists this
contract keeps.

Rubric element: Model Training.
"""

from __future__ import annotations

import hashlib
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from terraroute.data.contract import (
    SweepExportReader,
    filter_discriminating_labels,
    normalize_quantity_class,
)
from terraroute.data.family_split import (
    read_event_index,
    read_split_assignments,
    validate_split_coverage,
)
from terraroute.data.grid_ops import KM_PER_DEG
from terraroute.study.holdout import HeldOutDataError
from terraroute.tierb_data import TIERB_CATEGORICAL_FEATURES, TIERB_OUTCOMES

SPLIT_FILE = "split_assignments.csv"
SPLITS = ("train", "validation", "calibration", "test")
DEFAULT_SPLITS = ("train", "validation")

# An export without a frozen split file is split by this rule. The held-out
# set is the test set of the redesigned study and is in no training export,
# so the rule has no test share. Changing the salt or a fraction moves
# families between splits.
SPLIT_SALT = "terraroute-ladder-split-v1"
SPLIT_FRACTIONS = MappingProxyType({"train": 0.60, "validation": 0.20, "calibration": 0.20})
_SPLIT_NAMES = tuple(SPLIT_FRACTIONS)
_UPPER_EDGES = tuple(accumulate(SPLIT_FRACTIONS.values()))[:-1]

_GROUND_DISTANCES = (
    "src_dy_km",
    "src_dx_km",
    "dst_dy_km",
    "dst_dx_km",
    "extent_ns_km",
    "extent_ew_km",
)
_SOURCE_FIELD = (
    "resolution_ratio",
    "mask_fraction",
    "gradient_p50",
    "gradient_p95",
    "variogram_range_km",
    "zero_fraction",
    "value_discreteness",
)
LADDER_NUMERIC_INPUTS = (*_GROUND_DISTANCES, *_SOURCE_FIELD)
LADDER_CATEGORICAL_INPUTS = tuple(TIERB_CATEGORICAL_FEATURES)
LADDER_OUTCOMES = tuple(TIERB_OUTCOMES)

# Schema 0.8 extends the stationary pre-execution inputs with pre-execution
# source scale (strictly computed from coarse source, never reference) and
# operation/CRS/datum metadata, while keeping all reference-scored metrics
# and telemetry strictly in outcomes.
SCHEMA_08_NUMERIC_INPUTS = (*LADDER_NUMERIC_INPUTS, "scale_src")
SCHEMA_08_CATEGORICAL_INPUTS = (
    *LADDER_CATEGORICAL_INPUTS,
    "operation_direction",
    "src_crs",
    "dst_crs",
    "src_datum",
    "dst_datum",
)
SCHEMA_08_OUTCOMES = (
    *LADDER_OUTCOMES,
    "nrmse",
    "wall_time_ms",
    "peak_rss_mb",
    "vector_rmse",
    "vector_curl_rmse",
    "vector_divergence_rmse",
)


@dataclass(frozen=True)
class LadderFrame:
    """Row-aligned tables of one export, for who a row is, what is known and what was measured."""

    keys: pd.DataFrame
    inputs: pd.DataFrame
    outcomes: pd.DataFrame
    splits: tuple[str, ...]

    def rows(self, split: str) -> LadderFrame:
        """The rows of one loaded split, in all three tables."""
        if split not in self.splits:
            raise ValueError(f"split {split!r} was not loaded; loaded splits are {self.splits}")
        keep = self.keys["split"] == split
        return LadderFrame(self.keys[keep], self.inputs[keep], self.outcomes[keep], (split,))


def assign_split(family: str) -> str:
    """The split of a family, a fixed function of its name, so it needs no file."""
    digest = hashlib.sha256(f"{SPLIT_SALT}:{family}".encode()).digest()
    draw = int.from_bytes(digest[:8], "big") / 2**64
    return _SPLIT_NAMES[bisect_right(_UPPER_EDGES, draw)]


def load_ladder_frame(
    export_dir: str | Path,
    *,
    splits: tuple[str, ...] = DEFAULT_SPLITS,
    require_pairs: bool = True,
    include_schema_08_columns: bool | None = None,
) -> LadderFrame:
    """Read one export as a :class:`LadderFrame` holding the rows of ``splits``.

    Calibration and test rows are returned only when ``splits`` names them.
    A ``split_assignments.csv`` in the export is a frozen record and is kept
    as it is, with its ``family_key`` as the family. An export without one
    takes each config's family from ``event_index.json`` (schema 0.7/0.8) and
    its split from :func:`assign_split`. An export with neither is refused.

    An export whose manifest carries the confirmatory stamp is held-out data.
    It is refused unless ``splits`` names ``"test"``, and every family in it
    has the split ``test`` whatever a split file says.

    ``require_pairs=False`` opens a labels-only copy such as the course
    sample; every other check of ``SweepExportReader`` still runs.

    ``include_schema_08_columns`` defaults to ``None``, which includes the
    Schema 0.8 pre-execution columns and outcomes automatically when reading a
    Schema 0.8 export and preserves the exact 18-input / 10-outcome Study 1
    frame for Schema 0.2–0.7 exports. Passing ``False`` projects a Schema 0.8
    export to the Study 1 ladder columns.
    """
    unknown = sorted(set(splits) - set(SPLITS))
    if unknown:
        raise ValueError(f"unknown split name(s) {unknown}; the splits are {SPLITS}")
    export_dir = Path(export_dir)
    reader = SweepExportReader(export_dir, require_pairs=require_pairs)
    confirmatory = reader.manifest.confirmatory is not None
    if confirmatory and "test" not in splits:
        raise HeldOutDataError(
            f"{export_dir} is a confirmatory export; its rows are the held-out test set and "
            "load only when splits names 'test'"
        )
    membership = _family_and_split(export_dir, reader.labels["config_id"])
    if confirmatory:
        membership = membership.assign(split="test")

    labels = filter_discriminating_labels(reader.labels)
    keys = labels[["config_id"]].join(membership, on="config_id")
    if keys["split"].isna().any():
        unsplit = sorted(keys.loc[keys["split"].isna(), "config_id"].unique())
        raise ValueError(f"{len(unsplit)} config(s) have no split, the first being {unsplit[0]}")
    keep = keys["split"].isin(splits)
    labels = labels[keep].reset_index(drop=True)

    is_08 = reader.manifest.schema_version == "0.8"
    if include_schema_08_columns is True and not is_08:
        raise ValueError(
            f"include_schema_08_columns=True requires a schema 0.8 export, "
            f"got schema {reader.manifest.schema_version!r}"
        )
    use_08 = is_08 if include_schema_08_columns is None else include_schema_08_columns
    outcomes_cols = list(SCHEMA_08_OUTCOMES if use_08 else LADDER_OUTCOMES)
    return LadderFrame(
        keys=keys[keep].reset_index(drop=True),
        inputs=_inputs(labels, schema_08=use_08),
        outcomes=labels[outcomes_cols],
        splits=tuple(splits),
    )


def normalize_frame_semantics(frame: LadderFrame) -> LadderFrame:
    """Return a copy of ``frame`` with ``inputs['semantics']`` mapped to ``QuantityClass``."""
    mapped = frame.inputs["semantics"].map(normalize_quantity_class)
    return LadderFrame(
        frame.keys,
        frame.inputs.assign(semantics=mapped),
        frame.outcomes,
        frame.splits,
    )


def _family_and_split(export_dir: Path, config_ids: pd.Series) -> pd.DataFrame:
    split_file = export_dir / SPLIT_FILE
    if split_file.is_file():
        frozen = read_split_assignments(split_file)
        validate_split_coverage(config_ids, frozen)
        frozen = frozen.rename(columns={"family_key": "family"})
        return frozen.set_index("config_id")[["family", "split"]]

    sidecar = read_event_index(export_dir) if (export_dir / "event_index.json").is_file() else {}
    families = {c: sidecar.get(c, {}).get("family") for c in config_ids.unique()}
    missing = sorted(c for c, family in families.items() if not family)
    if missing:
        raise ValueError(
            f"{export_dir} has no {SPLIT_FILE} and event_index.json names no family for "
            f"{len(missing)} config(s), the first being {missing[0]}"
        )
    family = pd.Series(families, name="family")
    split_of = {name: assign_split(name) for name in family.unique()}
    return pd.DataFrame({"family": family, "split": family.map(split_of)})


def _inputs(labels: pd.DataFrame, *, schema_08: bool = False) -> pd.DataFrame:
    north_south = KM_PER_DEG
    east_west = KM_PER_DEG * np.cos(np.radians((labels["lat_min"] + labels["lat_max"]) / 2.0))
    distances = pd.DataFrame(
        {
            "src_dy_km": labels["src_res_deg"] * north_south,
            "src_dx_km": labels["src_res_deg"] * east_west,
            "dst_dy_km": labels["dst_res_deg"] * north_south,
            "dst_dx_km": labels["dst_res_deg"] * east_west,
            "extent_ns_km": (labels["lat_max"] - labels["lat_min"]) * north_south,
            "extent_ew_km": (labels["lon_max"] - labels["lon_min"]) * east_west,
        }
    )
    if schema_08:
        source_cols = (*_SOURCE_FIELD, "scale_src")
        cat_cols = SCHEMA_08_CATEGORICAL_INPUTS
    else:
        source_cols = _SOURCE_FIELD
        cat_cols = LADDER_CATEGORICAL_INPUTS
    return pd.concat([distances, labels[[*source_cols, *cat_cols]]], axis=1)


__all__ = [
    "DEFAULT_SPLITS",
    "LADDER_CATEGORICAL_INPUTS",
    "LADDER_NUMERIC_INPUTS",
    "LADDER_OUTCOMES",
    "SCHEMA_08_CATEGORICAL_INPUTS",
    "SCHEMA_08_NUMERIC_INPUTS",
    "SCHEMA_08_OUTCOMES",
    "SPLITS",
    "SPLIT_FRACTIONS",
    "SPLIT_SALT",
    "LadderFrame",
    "assign_split",
    "load_ladder_frame",
    "normalize_frame_semantics",
]
