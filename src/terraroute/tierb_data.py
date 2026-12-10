"""Load a real Tier B export as a modeling-ready frame (M3 kickoff).

``TerraRouteModel`` (model.py) and its ``NUMERIC_FEATURES``/
``CATEGORICAL_FEATURES``/``OUTCOMES`` are hardcoded to Tier A's manufactured
benchmark schema (``src_resolution_km``, ``intermittency``,
``accuracy_budget``, ...) -- generative parameters of a synthetic field that
have no Tier B equivalent (a real MRMS/IMERG observation was never
"budgeted" or assigned an "intermittency" parameter). M3's model ladder
needs its own feature/outcome contract for Tier B's real 35-column schema
(``data/contract.py``), and nothing before M3 needed to read
``split_assignments.csv`` back -- M2 only had to freeze it
(``data/family_split.py``).

Feature/outcome split, grounded in how the columns are actually produced
(``data/products/common.py``): ``compute_field_features`` runs on the
*coarse source* field -- the field a user actually holds before any
candidate method is chosen or run (the native product field for shifted
geometry, its block-averaged coarsening for reconstruction geometry) --
so ``mask_fraction``/``gradient_p50``/``gradient_p95``/
``variogram_range_km``/``zero_fraction``/``value_discreteness`` describe
the transformation task as it looks pre-execution and are legitimately
pre-execution features, identical across a config_id's method rows,
exactly like Tier A's own ``gradient_p50``/``gradient_p95`` features.
(An earlier revision computed these from the geometry *reference*/truth
field instead, which for reconstruction geometry silently leaked the fine
field's own texture into a routing feature; fixed 2026-09-02.) ``method``
is the candidate being scored, a categorical feature rather than an
outcome -- this is what makes the routing question ("which method, given
this task's difficulty?") answerable at all. Everything under
``TIERB_OUTCOMES`` is measured only by actually executing the candidate
method.

Rubric element: Model Training.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from terraroute.data.contract import SweepExportReader, filter_discriminating_labels
from terraroute.data.family_split import read_split_assignments, validate_split_coverage

# Pre-execution features: grid/window geometry (always finite by
# data/contract.py's own SweepExportReader.validate(), so not re-checked
# here) plus the coarse source field's shape/structure.
TIERB_NUMERIC_FEATURES = [
    "src_res_deg",
    "dst_res_deg",
    "resolution_ratio",
    "lat_min",
    "lat_max",
    "lon_min",
    "lon_max",
    "mask_fraction",
    "gradient_p50",
    "gradient_p95",
    "variogram_range_km",
    "zero_fraction",
    "value_discreteness",
]

TIERB_CATEGORICAL_FEATURES = [
    "variable",
    "semantics",
    "src_grid_kind",
    "dst_grid_kind",
    "method",
]

# "method" is the candidate being routed among, not a context feature every
# rung's routing-time preprocessing should see the same way "method" is used
# elsewhere (tierb_gb.py pools it as a model input; tierb_gam.py's per-method
# curves exclude it entirely -- see that module's docstring for why). This is
# specifically the "everything except method" categorical list two call
# sites needed identically (tierb_gam.py's own routing features and
# test_open.py's applicability-envelope categorical features): promoted here
# so both import one shared list instead of each deriving it locally.
TIERB_ROUTING_CATEGORICAL_FEATURES = [c for c in TIERB_CATEGORICAL_FEATURES if c != "method"]

# Outcomes: only measurable by actually executing the candidate method.
# conservation_defect_rel is deliberately excluded from any "must be
# finite" assumption downstream: data/contract.py's schema permits it to
# be null (absent from both _REQUIRED_FINITE and _NON_NEGATIVE), so a
# rung that trains on this outcome must handle that possibility itself
# rather than have this loader assume it away.
TIERB_OUTCOMES = [
    "rmse",
    "mae",
    "bias",
    "conservation_defect_rel",
    "variance_ratio",
    "unmapped_target_frac",
    "nan_bleed_count",
    "runtime_s",
    "peak_mem_mb",
    "cost_usd_est",
]


def load_tierb_estate(
    export_dir: str | Path,
    *,
    include_test: bool = False,
    require_pairs: bool = True,
    split_file: str = "split_assignments.csv",
) -> pd.DataFrame:
    """Return a real Tier B export's labels, joined to their frozen split.

    ``split_file`` names the sidecar to join against, relative to
    ``export_dir`` -- defaulting to ``"split_assignments.csv"``, the file
    every existing export already carries. Added so a caller can point at
    a split file mid-migration (e.g. before/after
    ``terraroute-freeze-validation`` has overwritten the default file, or a
    caller comparing the two side by side) without renaming files on disk.
    The returned frame's ``split`` column may then read ``"validation"``
    for rows a validation-subdivided split file reassigned -- this loader
    does not special-case that value; it is just another bucket that is
    not ``"test"``, so it passes through the ``include_test`` filter below
    exactly like ``"train"``/``"calibration"`` already do.

    Drops ``accuracy_discrimination == "vacuous-exact-agreement"`` rows
    (:func:`filter_discriminating_labels`): a conservative candidate that
    exactly reproduces its own reference is not a real accuracy
    comparison, and training or evaluating on it would let a model look
    accurate by discriminating nothing.

    ``include_test`` defaults to ``False``: the frozen ``test`` split is
    excluded unless a caller explicitly asks for it by name. This is a
    Fable ruling (2026-08-29), following a real incident during rung 1's
    build where a throwaway evaluation script computed metrics across all
    three splits before anyone checked -- caught and disclosed before
    anything test-derived was committed (see ``docs/ROADMAP.md``'s rung 1
    entry and ``docs/VERIFICATION_MAP.md`` §7 entry 11), but the ruling
    was that the standing "never touch test before the go-ahead" rule
    should be enforced by the loader's own default, not only by every
    caller remembering to filter. Every rung built so far (1-3) already
    filtered to ``train``/``calibration`` after loading, so this default
    changes nothing for existing callers -- it only removes the ability
    to *accidentally* see ``test`` rows without asking for them by name.

    ``require_pairs=False`` opens a deliberately labels-only copy of an
    export (the course-safe sample under ``data/course_sample/`` omits
    ``pairs/`` for size); every other validation still runs. Default
    ``True`` keeps the reader fail-closed, as the contract requires.

    Split coverage is validated against the *full* label set (before
    discrimination filtering or the ``include_test`` filter, matching how
    ``split_assignments.csv`` was actually frozen -- see
    ``data/family_split.py::freeze_family_split``) via
    :func:`data.family_split.validate_split_coverage`, so a config_id
    missing its split assignment, or a stale split file that no longer
    matches the export, fails loud here rather than silently dropping
    rows or joining nulls into ``split``.
    """

    export_dir = Path(export_dir)
    reader = SweepExportReader(export_dir, require_pairs=require_pairs)
    assignments = read_split_assignments(export_dir / split_file)
    validate_split_coverage(reader.labels["config_id"], assignments)

    estate = filter_discriminating_labels(reader.labels).merge(
        assignments[["config_id", "split"]],
        on="config_id",
        how="left",
        validate="many_to_one",
    )
    if not include_test:
        estate = estate.loc[estate["split"] != "test"].reset_index(drop=True)
    return estate


__all__ = [
    "TIERB_CATEGORICAL_FEATURES",
    "TIERB_NUMERIC_FEATURES",
    "TIERB_OUTCOMES",
    "TIERB_ROUTING_CATEGORICAL_FEATURES",
    "load_tierb_estate",
]
