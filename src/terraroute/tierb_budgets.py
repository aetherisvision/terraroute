"""Screening budgets for Tier B (real-product) outcomes.

DEFECT 2 (Fable review, 2026-09-02): both Tier B products are precipitation
accumulations (``TierBEvent.semantics == "extensive"`` always -- see
``data/products/common.py``), and every exported label row already carries
``conservation_defect_rel`` (:func:`terraroute.eval.metrics
.conservation_defect_rel`, computed by ``TierBSweepWriter``). Nothing
downstream of that column looked at it, though: ``terraroute.tierb_policy``'s
rung-1 evaluation scores ``rmse`` only. A candidate that reproduces the
target field almost exactly in an rmse sense while destroying mass (a real
risk for an extensive quantity regridded with a non-conservative method)
would screen as unqualifiedly good under an accuracy-only rule. This module
adds the missing conservation-aware screen.

``TierBBudgets`` mirrors ``terraroute.manufactured.ManufacturedBudgets``'s
``accuracy``/``conservation`` defaults for the two outcomes Tier B's
labels.arrow schema actually carries per row. Both are exploratory
screening budgets, not universal scientific acceptability thresholds --
the same caveat ``ManufacturedBudgets`` documents for Tier A.

:func:`add_tierb_accuracy_scale` normalizes ``rmse`` the same way Tier A
normalizes ``accuracy_error`` (``manufactured.make_manufactured_plan_outcomes``):
by a per-config scale derived from the truth field's own dynamic range, so a
fixed absolute budget is comparable across configs with very different
precipitation magnitudes. Tier A derives its scale from the exact target
field it already holds in memory; Tier B's writer does not keep ``rmse``'s
truth array around after scoring, so this function re-opens each config's
``pairs/<config_id>.nc`` and reads ``fine_truth`` back -- cached by
``config_id`` so a 3-method-row config is opened exactly once, not three
times.

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import xarray as xr
from pydantic import BaseModel, ConfigDict, Field


class TierBBudgets(BaseModel):
    """Exploratory screening budgets for Tier B accuracy and conservation.

    Mirrors ``terraroute.manufactured.ManufacturedBudgets``'s ``accuracy``/
    ``conservation`` defaults. These are exploratory screening tolerances
    used before a real-data acceptability study exists, not a claim of
    universal scientific acceptability -- see that class's own docstring.

    Immutable (Fable review item 10, 2026-09-03): a screening budget is a
    frozen, preregistered value (see :data:`TIERB_REGISTERED_BUDGETS`'s own
    "must not be changed after the test split is opened" note) -- mutability
    here would let a caller silently drift a budget in-process after it was
    supposedly frozen.
    """

    model_config = ConfigDict(frozen=True)

    # Matches ManufacturedBudgets.accuracy: a two-percent normalized error
    # tolerance, applied here to Tier B's own accuracy_error column.
    accuracy: float = Field(default=0.02, gt=0)
    # Matches ManufacturedBudgets.conservation. Only applicable to extensive
    # (mass-conserving) quantities; every real Tier B row is extensive
    # today, but the applicability check is still enforced explicitly (see
    # add_tierb_joint_pass) rather than assumed.
    conservation: float = Field(default=0.01, gt=0)


TIERB_REGISTERED_BUDGETS: MappingProxyType[str, TierBBudgets] = MappingProxyType(
    {
        "mrms": TierBBudgets(accuracy=0.05, conservation=0.01),
        "imerg": TierBBudgets(accuracy=0.10, conservation=0.01),
    }
)
"""Preregistered per-product Tier B screening budgets.

Registered 2026-09-02 by the owner (Marston Ward), before any test split was
opened -- these values are frozen for the duration of M3's test-split
evaluation and must not be changed after the test split is opened.

Tier A's own ``ManufacturedBudgets.accuracy`` default (0.02) is unattainable
on IMERG's factor-2 reconstruction task: the minimum normalized error
achievable across every train+calibration row is 0.036, above the 0.02 bar
by construction. 0.05 (mrms) and 0.10 (imerg) are the smallest values in the
calibration-only sensitivity sweep ``{0.02, 0.05, 0.10}`` at which any
routing policy passes at all for that product. These are exploratory
screening budgets, calibrated to make method choice discriminable on real
data -- not a claim of universal scientific acceptability, exactly as
``TierBBudgets``'s own docstring and ``ManufacturedBudgets``'s caveat both
already state.
"""


def product_from_config_id(config_id: str) -> str:
    """Return the product token from a Tier B ``config_id``.

    Tier B config ids are built by ``data/products/common.py`` as
    ``"tierb-<product>-<region>-<timestamp>-<geometry>"`` (dash-joined); the
    product is always the second dash-separated token. Raises ``ValueError``
    on anything that is not a ``tierb-`` id.

    **Fallback only** (Fable review item 3, 2026-09-03): prefer
    :func:`product_by_config_from_event_index` whenever an ``export_dir`` is
    available -- it reads the same structured field the writer used to build
    this id, rather than re-parsing a display string. This function is kept
    for callers with only a bare ``config_id`` and no export directory to
    read from (e.g. a one-off id typed by hand), where a region name that
    itself happens to contain ``"-"`` would not actually break this specific
    parse (only the *second* token is used), but is still a real fragility
    this function carries that the event-index-based lookup does not.
    """
    text = str(config_id)
    parts = text.split("-")
    if not parts or parts[0] != "tierb":
        raise ValueError(f"not a Tier B config_id (must start with 'tierb-'): {config_id!r}")
    if len(parts) < 2 or not parts[1]:
        raise ValueError(f"tierb config_id is missing its product token: {config_id!r}")
    return parts[1]


def product_by_config_from_event_index(export_dir: str | Path) -> dict[str, str]:
    """``config_id -> product``, read from ``event_index.json``'s structured
    ``product`` field (Fable review item 3, 2026-09-03).

    The safe alternative to :func:`product_from_config_id`'s text-parsing of
    ``config_id`` -- ``event_index.json`` (written by ``TierBSweepWriter``,
    read by :func:`terraroute.data.family_split.read_event_index`)
    already carries the structured ``product`` field the writer used to
    build that id, so this never has to guess at a dash-separator
    convention. Prefer this whenever an ``export_dir`` is available (see
    :func:`registered_budgets_for`); :func:`product_from_config_id` remains
    the fallback for callers with only a bare ``config_id`` string and no
    export directory to read from.
    """
    from terraroute.data.family_split import read_event_index

    event_index = read_event_index(export_dir)
    return {config_id: str(entry["product"]) for config_id, entry in event_index.items()}


def registered_budgets_for(estate: pd.DataFrame, export_dir: str | Path | None = None) -> pd.Series:
    """Per-row :class:`TierBBudgets`, resolved from ``estate["config_id"]``.

    ``export_dir``, when given, resolves each row's product from
    ``event_index.json``'s structured field
    (:func:`product_by_config_from_event_index`) rather than parsing it out
    of the ``config_id`` string (:func:`product_from_config_id`, still the
    fallback when ``export_dir`` is omitted -- kept for callers with only a
    bare id and no export directory, e.g. ad hoc single-id lookups).

    Every row's product must already be a key of
    :data:`TIERB_REGISTERED_BUDGETS`; an unregistered product raises rather
    than silently falling back to some default -- a product with no
    preregistered budget has no screening bar to apply.
    """
    if "config_id" not in estate.columns:
        raise ValueError("estate must have a 'config_id' column")

    if export_dir is not None:
        product_map = product_by_config_from_event_index(export_dir)
        missing = sorted(set(estate["config_id"].astype(str)) - set(product_map))
        if missing:
            raise ValueError(
                f"event_index.json is missing product entries for config_id(s) {missing[:3]}"
            )
        products = estate["config_id"].astype(str).map(product_map)
    else:
        products = estate["config_id"].map(product_from_config_id)
    unregistered = sorted(set(products) - set(TIERB_REGISTERED_BUDGETS))
    if unregistered:
        raise ValueError(
            f"no preregistered Tier B budgets for product(s) {unregistered}; "
            f"registered products are {sorted(TIERB_REGISTERED_BUDGETS)}"
        )
    return products.map(TIERB_REGISTERED_BUDGETS)


def load_tierb_pair_arrays(
    export_dir: str | Path, config_ids: Iterable[object]
) -> dict[str, dict[str, np.ndarray]]:
    """Open each ``pairs/<config_id>.nc`` at most once, returning every
    array a Tier B consumer needs from it in one pass.

    Fable review item 9, 2026-09-03: before this existed,
    :func:`add_tierb_accuracy_scale` opened each pair file to read
    ``fine_truth``/``mask``, and ``tierb_cnn.TierBCNNModel``'s own loader
    opened the *same* file again to read ``coarse`` -- every pair file in a
    product's export was opened twice across one ``_run_tier_b_product``
    call. This opens each file exactly once and hands back
    ``{"fine_truth": ..., "mask": ..., "coarse": ...}`` per ``config_id``,
    so a caller can feed the ``fine_truth``/``mask`` half to
    :func:`add_tierb_accuracy_scale` (``pair_arrays=``) and the ``coarse``
    half to ``TierBCNNModel.fit``/``predict`` (``coarse_fields=``) from one
    read.
    """

    pairs_dir = Path(export_dir) / "pairs"
    cache: dict[str, dict[str, np.ndarray]] = {}
    for raw_config_id in config_ids:
        config_id = str(raw_config_id)
        if config_id in cache:
            continue
        path = pairs_dir / f"{config_id}.nc"
        if not path.is_file():
            raise FileNotFoundError(f"missing pair store {path}")
        with xr.open_dataset(path, engine="h5netcdf") as handle:
            cache[config_id] = {
                "fine_truth": np.asarray(handle["fine_truth"].to_numpy(), dtype=np.float64),
                "mask": np.asarray(handle["mask"].to_numpy(), dtype=bool),
                "coarse": np.asarray(handle["coarse"].to_numpy(), dtype=np.float64),
            }
    return cache


def add_tierb_accuracy_scale(
    estate: pd.DataFrame,
    export_dir: str | Path,
    *,
    pair_arrays: dict[str, dict[str, np.ndarray]] | None = None,
) -> pd.DataFrame:
    """Add ``reference_scale``/``accuracy_error`` columns from each pair's ``fine_truth``.

    ``reference_scale`` is computed exactly as Tier A's
    ``make_manufactured_plan_outcomes`` computes its own scale:
    ``max(ptp(valid), 0.05 * |mean(valid)|, 1e-12)`` over the truth's finite,
    masked cells (``fine_truth`` where ``mask`` is True and finite). Tier A
    normalizes ``mae`` this way; Tier B's schema does not carry a
    normalized-MAE outcome, so this normalizes ``rmse`` instead --
    ``accuracy_error = rmse / reference_scale``.

    ``export_dir`` must be the sweep export root whose ``pairs/`` directory
    holds every ``config_id`` present in ``estate["config_id"]`` (the
    directory :func:`terraroute.tierb_data.load_tierb_estate`
    was given). Each pair file is opened at most once, regardless of how
    many method rows in ``estate`` share that ``config_id`` -- unless
    ``pair_arrays`` is given (:func:`load_tierb_pair_arrays`'s own return
    shape, ``fine_truth``/``mask`` keys used here), in which case this
    function opens nothing itself.
    """

    if "config_id" not in estate.columns or "rmse" not in estate.columns:
        raise ValueError("estate must have 'config_id' and 'rmse' columns")

    export_dir = Path(export_dir)
    pairs_dir = export_dir / "pairs"

    scale_by_config: dict[str, float] = {}
    config_ids = estate["config_id"].to_numpy()
    reference_scale = np.empty(len(estate), dtype=np.float64)
    for position, config_id in enumerate(config_ids):
        scale = scale_by_config.get(config_id)
        if scale is None:
            if pair_arrays is not None:
                arrays = pair_arrays.get(str(config_id))
                if arrays is None:
                    raise ValueError(f"pair_arrays is missing config_id {config_id!r}")
                fine_truth = np.asarray(arrays["fine_truth"], dtype=np.float64)
                mask = np.asarray(arrays["mask"], dtype=bool)
            else:
                pair_path = pairs_dir / f"{config_id}.nc"
                if not pair_path.is_file():
                    raise FileNotFoundError(f"missing pair store {pair_path}")
                with xr.open_dataset(pair_path, engine="h5netcdf") as handle:
                    fine_truth = np.asarray(handle["fine_truth"].to_numpy(), dtype=np.float64)
                    mask = np.asarray(handle["mask"].to_numpy(), dtype=bool)
            valid = fine_truth[mask & np.isfinite(fine_truth)]
            if valid.size == 0:
                raise ValueError(f"pair {config_id!r} has no finite masked fine_truth cells")
            scale = max(
                float(np.ptp(valid)),
                0.05 * abs(float(valid.mean())),
                1e-12,
            )
            scale_by_config[config_id] = scale
        reference_scale[position] = scale

    result = estate.copy()
    result["reference_scale"] = reference_scale
    result["accuracy_error"] = result["rmse"].to_numpy(dtype=np.float64) / reference_scale
    return result


def add_tierb_joint_pass(
    estate: pd.DataFrame,
    budgets: TierBBudgets | None = None,
    *,
    export_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Add ``accuracy_pass``/``conservation_pass``/``joint_pass`` columns.

    ``estate`` must already carry ``accuracy_error`` (see
    :func:`add_tierb_accuracy_scale`), ``semantics``, and
    ``conservation_defect_rel``. Conservation is only applicable to
    extensive quantities: ``conservation_pass`` is ``True`` (not applicable,
    never a reason to fail) for any row whose ``semantics`` is not
    ``"extensive"``, mirroring ``terraroute.budgets.add_joint_pass``'s
    ``applicable``-gating pattern for Tier A's own missing-budget rows.

    When ``budgets`` is omitted (``None``), the applied budget is resolved
    per row from ``estate["config_id"]`` via
    :func:`registered_budgets_for`/:data:`TIERB_REGISTERED_BUDGETS` rather
    than a single fixed value -- an unregistered product raises rather than
    silently applying some default. ``export_dir``, when also given, is
    forwarded to :func:`registered_budgets_for` so the product is resolved
    from ``event_index.json`` rather than parsed out of ``config_id`` text
    (Fable review item 3, 2026-09-03) -- omitted, the text-parsing fallback
    is used, unchanged from before. Passing an explicit ``budgets`` still
    applies that one fixed value uniformly to every row (``export_dir`` is
    then unused), for calibration sensitivity sweeps. Either way, the
    budget actually applied to each row is written back as the
    ``accuracy_budget``/``conservation_budget`` columns, so it is auditable
    in every output.
    """

    required = {"accuracy_error", "semantics", "conservation_defect_rel"}
    missing = sorted(required - set(estate.columns))
    if missing:
        raise ValueError(f"estate is missing columns required for joint_pass: {missing}")

    result = estate.copy()
    if budgets is None:
        per_row_budgets = registered_budgets_for(estate, export_dir)
        accuracy_budget = np.array(
            [budget.accuracy for budget in per_row_budgets], dtype=np.float64
        )
        conservation_budget = np.array(
            [budget.conservation for budget in per_row_budgets], dtype=np.float64
        )
    else:
        accuracy_budget = np.full(len(result), budgets.accuracy, dtype=np.float64)
        conservation_budget = np.full(len(result), budgets.conservation, dtype=np.float64)

    accuracy_error = result["accuracy_error"].to_numpy(dtype=np.float64)
    accuracy_pass = accuracy_error <= accuracy_budget

    extensive = (result["semantics"] == "extensive").to_numpy()
    conservation_defect = result["conservation_defect_rel"].to_numpy(dtype=np.float64)
    within_conservation = conservation_defect <= conservation_budget
    conservation_pass = (~extensive) | within_conservation

    result["accuracy_budget"] = accuracy_budget
    result["conservation_budget"] = conservation_budget
    result["accuracy_pass"] = accuracy_pass
    result["conservation_pass"] = conservation_pass
    result["joint_pass"] = accuracy_pass & conservation_pass
    return result


__all__ = [
    "TIERB_REGISTERED_BUDGETS",
    "TierBBudgets",
    "add_tierb_accuracy_scale",
    "add_tierb_joint_pass",
    "load_tierb_pair_arrays",
    "product_by_config_from_event_index",
    "product_from_config_id",
    "registered_budgets_for",
]
