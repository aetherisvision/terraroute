"""Full-scale Tier B fetch driver (docs/ROADMAP.md M2).

M2's full estate (``runs/tierb-full-2026-08-28/``, later reproduced from the
warm cache as ``runs/tierb-full-2026-09-02/``) was produced by an ad hoc
script, not a packaged console command -- ``README.md``'s reproduction
section flags this as a real gap: "a ``terraroute-fetch-full-scale`` console
entry point does not exist and should be added before this step is asked of
anyone else." This module is that command's logic.

It reruns the two registered full-scale event lists
(``tierb_full_scale.MRMS_EVENTS``/``IMERG_EVENTS``) through
``pilot.run_mrms_pilot``/``run_imerg_pilot`` -- the same product-agnostic
sweep-write path M1 and M2 both used, just at the frozen full-scale event
count instead of the two-event pilot sample -- and then freezes the
family-grouped train/calibration/test split exactly as M2 did by hand:
``family_split.freeze_family_split`` (seed 0, whole ``product|region|season``
families, 60/20/20) followed by ``subdivide_train_split`` (seed 0) to carve
a validation partition out of train, per product, matching
``terraroute-freeze-validation``'s own two-step split convention.

``--cache-only`` refuses before touching the network at all if any
registered event's payload is not already in ``cache_dir`` -- computed the
same way :func:`data.products.mrms.cache_path_for_url` /
:func:`data.products.imerg.cache_path_for_url` do it internally, so this
check never drifts from what ``fetch_mrms``/``fetch_imerg`` actually treat
as a cache hit.

Rubric element: Data Cleaning.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Literal

from terraroute.data.family_split import (
    freeze_family_split,
    read_event_index,
    subdivide_train_split,
    tierb_family_key,
    validate_split_coverage,
    write_split_assignments,
)
from terraroute.data.products.imerg import EARTHDATA_TOKEN_ENV, EarthdataAuthRequired
from terraroute.data.products.imerg import cache_path_for_url as _imerg_cache_path_for_url
from terraroute.data.products.mrms import build_mrms_url
from terraroute.data.products.mrms import cache_path_for_url as _mrms_cache_path_for_url
from terraroute.data.products.pilot import (
    ImergOpener,
    MrmsOpener,
    run_imerg_pilot,
    run_mrms_pilot,
)
from terraroute.data.products.tierb_full_scale import IMERG_EVENTS, MRMS_EVENTS

Product = Literal["mrms", "imerg", "both"]

_TRAIN_FRACTION = 0.60
_CALIBRATION_FRACTION = 0.20


def _frozen_backup_name(run_date: date) -> str:
    """Return the pre-validation-carve backup filename for a given run date.

    The 2026-08-28 estate's backup is named
    ``split_assignments.frozen-2026-08-28.csv`` and stays exactly that on
    disk -- this function only decides the name for *new* runs, keyed by
    the date the run happened rather than a value frozen at import time.
    ``terraroute-course-sample`` copies whatever file matching
    ``split_assignments.frozen-*.csv`` it finds (glob), so it does not need
    to agree with this function on an exact date. Not hoisted into
    ``family_split.py``: that module is outside this change's editable-file
    scope.
    """

    return f"split_assignments.frozen-{run_date.isoformat()}.csv"


class CacheMissError(RuntimeError):
    """``--cache-only`` refused because one or more events are not cached."""


def _selected_products(products: Product) -> tuple[str, ...]:
    if products == "both":
        return ("mrms", "imerg")
    if products in ("mrms", "imerg"):
        return (products,)
    raise ValueError(f"products must be 'mrms', 'imerg', or 'both', got {products!r}")


def _mrms_misses(events: Sequence[tuple], cache_dir: str | Path) -> list[str]:
    return [
        build_mrms_url(timestamp)
        for _, timestamp in events
        if not _mrms_cache_path_for_url(build_mrms_url(timestamp), cache_dir).is_file()
    ]


def _imerg_misses(events: Sequence[tuple], cache_dir: str | Path) -> list[str]:
    return [url for _, _, url in events if not _imerg_cache_path_for_url(url, cache_dir).is_file()]


def check_cache_coverage(
    *,
    cache_dir: str | Path,
    products: Product = "both",
    mrms_events: Sequence[tuple] = MRMS_EVENTS,
    imerg_events: Sequence[tuple] = IMERG_EVENTS,
) -> dict[str, list[str]]:
    """Return ``{product: [missing fetch identities]}`` for the selected products.

    Never touches the network -- only checks ``cache_dir`` for the file each
    event's fetch identity would hash to, the same lookup ``fetch_mrms``/
    ``fetch_imerg`` perform on a cache hit.
    """

    selected = _selected_products(products)
    misses: dict[str, list[str]] = {}
    if "mrms" in selected:
        misses["mrms"] = _mrms_misses(mrms_events, cache_dir)
    if "imerg" in selected:
        misses["imerg"] = _imerg_misses(imerg_events, cache_dir)
    return misses


def _freeze_split(
    export_dir: Path,
    config_ids: Sequence[str],
    *,
    seed: int,
    validation_fraction: float,
    run_date: date,
) -> dict:
    """Freeze the family-grouped split for one product export, M2-style.

    Mirrors ``terraroute-freeze-validation``'s two-step convention
    (``freeze_family_split`` then ``subdivide_train_split``) rather than
    calling that CLI's module a second time, since here the split is being
    created for the first time, not carved out of an already-frozen
    ``split_assignments.csv`` read back from disk. ``config_ids`` is taken
    from the caller (the fetch pass already has them from
    ``labels.groupby("config_id")`` inside ``pilot._summarize``) rather than
    reopening ``labels.arrow`` here via a second ``SweepExportReader`` --
    this module never needs a labels row for anything but a config_id/count,
    both already in hand.

    Also writes the pre-validation-carve 3-way split to
    :func:`_frozen_backup_name` (keyed by ``run_date``), exactly like
    ``terraroute-freeze-validation`` does before it overwrites
    ``split_assignments.csv`` -- so a Tier B export this command produces
    can later feed ``terraroute-course-sample``, which copies whatever
    ``split_assignments.frozen-*.csv`` file it finds.
    """

    event_index = read_event_index(export_dir)
    family_keys = tierb_family_key(event_index)

    assignments = freeze_family_split(
        config_ids,
        family_keys,
        seed=seed,
        train_fraction=_TRAIN_FRACTION,
        calibration_fraction=_CALIBRATION_FRACTION,
    )
    write_split_assignments(assignments, export_dir / _frozen_backup_name(run_date))

    subdivided = subdivide_train_split(
        assignments,
        event_index,
        seed=seed,
        validation_fraction=validation_fraction,
    )
    validate_split_coverage(config_ids, subdivided)
    write_split_assignments(subdivided, export_dir / "split_assignments.csv")

    family_counts = (
        subdivided.drop_duplicates("family_key").groupby("split")["family_key"].count().to_dict()
    )
    return {
        "config_count": len(config_ids),
        "family_counts_per_bucket": {str(k): int(v) for k, v in family_counts.items()},
    }


def _fetch_summary(fetches: Sequence[dict]) -> dict:
    network_bytes = sum(0 if f["cache_hit"] else f["payload_bytes"] for f in fetches)
    cache_hit_bytes = sum(f["payload_bytes"] if f["cache_hit"] else 0 for f in fetches)
    return {
        "n_fetches": len(fetches),
        "n_cache_hits": sum(1 for f in fetches if f["cache_hit"]),
        "n_network_fetches": sum(1 for f in fetches if not f["cache_hit"]),
        "network_bytes": int(network_bytes),
        "cache_hit_bytes": int(cache_hit_bytes),
    }


def run_full_scale_fetch(
    out_dir: str | Path,
    cache_dir: str | Path = "runs/tierb-cache",
    *,
    products: Product = "both",
    cache_only: bool = False,
    seed: int = 0,
    validation_fraction: float = 0.25,
    mrms_events: Sequence[tuple] = MRMS_EVENTS,
    imerg_events: Sequence[tuple] = IMERG_EVENTS,
    mrms_opener: MrmsOpener | None = None,
    imerg_opener: ImergOpener | None = None,
    run_date: date | None = None,
) -> dict:
    """Fetch the full-scale Tier B estate and freeze its train/cal/val/test split.

    ``out_dir`` must not already exist (it becomes the parent of ``mrms/``
    and/or ``imerg/``, exactly like ``terraroute-pilot``). ``--cache-only``
    (``cache_only=True``) refuses before any fetch if any registered event
    for the selected products would miss the cache, raising
    :class:`CacheMissError` listing every miss.

    ``run_date`` names the pre-validation-carve backup file written beside
    ``split_assignments.csv`` (``split_assignments.frozen-<run_date>.csv``,
    see :func:`_frozen_backup_name`). Defaults to today so repeated real
    runs never silently overwrite an earlier run's backup; tests that need
    a fixed name pass ``run_date`` explicitly.
    """

    out_path = Path(out_dir)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite an existing directory at {out_path}")

    effective_run_date = run_date if run_date is not None else date.today()
    selected = _selected_products(products)

    if cache_only:
        misses = check_cache_coverage(
            cache_dir=cache_dir,
            products=products,
            mrms_events=mrms_events,
            imerg_events=imerg_events,
        )
        flat_misses = [
            identity for product_misses in misses.values() for identity in product_misses
        ]
        if flat_misses:
            raise CacheMissError(
                f"--cache-only refused: {len(flat_misses)} registered event(s) would "
                f"miss the cache at {cache_dir}: {flat_misses[:5]}"
                + (" ..." if len(flat_misses) > 5 else "")
            )
    elif (
        "imerg" in selected
        and imerg_opener is None
        and not os.environ.get(EARTHDATA_TOKEN_ENV, "").strip()
    ):
        # fetch_imerg only checks the token on a cache miss (imerg.py), so
        # without this pre-flight an untokened, cold-cache "both" run would
        # burn the entire MRMS leg (~73 MB, ~250 configs of timed operator
        # work) before failing on IMERG -- and leave out_dir/mrms/ behind,
        # so the rerun then also refuses at the out-dir-exists check above.
        # Skipped when an opener is injected (offline tests: no real
        # Earthdata auth path is exercised) or the token is present. The
        # ``.strip()`` matches fetch_imerg's own check so a whitespace-only
        # token is refused here too, before the MRMS leg runs.
        imerg_misses = _imerg_misses(imerg_events, cache_dir)
        if imerg_misses:
            raise EarthdataAuthRequired(
                EARTHDATA_TOKEN_ENV,
                message=(
                    f"{EARTHDATA_TOKEN_ENV} is not set and {len(imerg_misses)} registered "
                    "IMERG event(s) would miss the cache -- refusing before running the "
                    "MRMS leg. Set the token, warm the cache, or pass --products mrms."
                ),
            )

    summary: dict = {
        "out_dir": str(out_path),
        "cache_dir": str(cache_dir),
        "seed": seed,
        "run_date": effective_run_date.isoformat(),
    }
    products_summary: dict[str, dict] = {}

    if "mrms" in selected:
        t0 = time.perf_counter()
        fetch_report = run_mrms_pilot(
            out_path / "mrms", cache_dir, events=mrms_events, opener=mrms_opener
        )
        wall_s = time.perf_counter() - t0
        config_ids = sorted(fetch_report["realized_field_stats"])
        split_report = _freeze_split(
            out_path / "mrms",
            config_ids,
            seed=seed,
            validation_fraction=validation_fraction,
            run_date=effective_run_date,
        )
        products_summary["mrms"] = {
            "export_dir": fetch_report["export_dir"],
            "wall_time_s": round(wall_s, 3),
            "export_bytes": fetch_report["export_bytes"],
            "label_row_count": fetch_report["label_row_count"],
            **_fetch_summary(fetch_report["fetches"]),
            **split_report,
        }

    if "imerg" in selected:
        t0 = time.perf_counter()
        fetch_report = run_imerg_pilot(
            out_path / "imerg", cache_dir, events=imerg_events, opener=imerg_opener
        )
        wall_s = time.perf_counter() - t0
        config_ids = sorted(fetch_report["realized_field_stats"])
        split_report = _freeze_split(
            out_path / "imerg",
            config_ids,
            seed=seed,
            validation_fraction=validation_fraction,
            run_date=effective_run_date,
        )
        products_summary["imerg"] = {
            "export_dir": fetch_report["export_dir"],
            "wall_time_s": round(wall_s, 3),
            "export_bytes": fetch_report["export_bytes"],
            "label_row_count": fetch_report["label_row_count"],
            **_fetch_summary(fetch_report["fetches"]),
            **split_report,
        }

    summary["products"] = products_summary
    summary["total_wall_time_s"] = round(
        sum(p["wall_time_s"] for p in products_summary.values()), 3
    )
    summary["total_network_bytes"] = sum(p["network_bytes"] for p in products_summary.values())
    summary["total_config_count"] = sum(p["config_count"] for p in products_summary.values())

    summary_path = out_path / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    summary["summary_path"] = str(summary_path)
    return summary


__all__ = [
    "CacheMissError",
    "check_cache_coverage",
    "run_full_scale_fetch",
]
