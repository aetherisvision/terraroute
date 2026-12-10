"""Cleaning checks and exploratory tables on the redesigned estates (Phase 2).

An estate is one table with a row per case and method, built by :func:`estate_rows` from the
``LadderFrame`` of each export. It accepts train and validation rows only, so no table can hold
a calibration row. Each entry of ``TABLES`` is a function of one estate whose docstring is the
question the table answers. ``python -m terraroute.study.eda --exports <root>`` reads the
exports that ``data/estates/SHA256SUMS`` records and writes every table to one dated file.

Rubric elements: Data Cleaning, Exploratory Data Analysis.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pandas as pd

from terraroute import data_summary as ds
from terraroute.data.family_split import read_event_index
from terraroute.study.features import frame as fr

ESTATES = ("tier-a", "mrms", "imerg")
EXPORTS_ENV = "TERRAROUTE_ESTATE_EXPORTS"
NUMERIC = fr.LADDER_NUMERIC_INPUTS
KNOB_RANGES = ("spectral_slope_beta", "anisotropy", "wet_fraction")
KNOBS = ("semantics", "refinement", *KNOB_RANGES)
Estates = Mapping[str, pd.DataFrame]

# A shifted target names the case, else the source kind does. Event indexes disagree on names.
_GEOMETRY = {
    "rectilinear-shifted": "shifted",
    "rectilinear-overlap-average": "unnested",
    "rectilinear-block-average": "reconstruction-f{:g}",
    "rectilinear-lonlat-analytic": "downscale-r{:g}",
}
_positive = partial(ds.RangeRule, low=0.0, strict_low=True)
_DISTANCE = "frame._inputs, positive degrees times KM_PER_DEG, east-west also times a cosine"
_FIELD = "compute_field_features, "
RANGE_RULES: tuple[tuple[ds.RangeRule, str], ...] = (
    *((_positive(column), _DISTANCE) for column in NUMERIC[:6]),
    (_positive("resolution_ratio"), "estates writer, source cell size over target cell size"),
    (ds.RangeRule("mask_fraction", 0.0, 1.0), _FIELD + "share of invalid source cells"),
    (ds.RangeRule("gradient_p50", low=0.0), _FIELD + "percentile of a gradient magnitude"),
    (ds.RangeRule("gradient_p95", low=0.0), _FIELD + "percentile of a gradient magnitude"),
    (_positive("variogram_range_km"), "correlation_range_km, one cell or more, 0 on a flat field"),
    (ds.RangeRule("zero_fraction", 0.0, 1.0), _FIELD + "share of valid cells equal to 0"),
    (ds.RangeRule("value_discreteness", 0.0, 1.0), _FIELD + "1 less the share of distinct values"),
)


def estate_rows(frames: Mapping[str, fr.LadderFrame]) -> pd.DataFrame:
    """One estate from the frames of its exports, keyed by export name."""
    parts = []
    for export, frame in frames.items():
        if set(frame.splits) - set(fr.DEFAULT_SPLITS):
            raise ValueError(f"export {export} holds {frame.splits}, and no table may read them")
        columns = pd.concat([frame.keys, frame.inputs, frame.outcomes], axis=1)
        parts.append(columns.assign(export=export))
    rows = pd.concat(parts, ignore_index=True)
    source, target = rows["src_grid_kind"], rows["dst_grid_kind"]
    kinds = zip(target.where(target.isin(_GEOMETRY), source), rows["resolution_ratio"], strict=True)
    rows["geometry"] = [_GEOMETRY[kind].format(ratio) for kind, ratio in kinds]
    return rows


def load_estate(export_dirs: Sequence[Path]) -> pd.DataFrame:
    """The train and validation rows of the exports, with Tier A's generator settings."""
    rows = estate_rows({d.name: fr.load_ladder_frame(d, require_pairs=False) for d in export_dirs})
    index = {key: entry for d in export_dirs for key, entry in read_event_index(d).items()}
    for knob in KNOBS:
        values = rows["config_id"].map(lambda config_id, knob=knob: index[config_id].get(knob))
        if values.notna().all():
            rows[f"knob_{knob}"] = values
    return rows


def recorded_exports(root: Path, sums: Path) -> dict[str, list[Path]]:
    """The export directories under ``root`` that ``sums`` records, by estate."""
    found: dict[str, list[Path]] = {}
    for line in Path(sums).read_text().splitlines():
        digest, recorded = line.split()
        name = Path(recorded).name.removesuffix(".manifest.json")
        estate = next(e for e in ESTATES if name == e or name.startswith(f"{e}-"))
        export = Path(root) / estate / name.removeprefix(estate).lstrip("-")
        if hashlib.sha256((export / "manifest.json").read_bytes()).hexdigest() != digest:
            raise ValueError(f"the manifest of {name} under {root} differs from its recorded hash")
        found.setdefault(estate, []).append(export)
    return found


def load_recorded_estates(root: Path, sums: Path) -> dict[str, pd.DataFrame]:
    """Every recorded estate under ``root``, in the order of the record."""
    return {estate: load_estate(dirs) for estate, dirs in recorded_exports(root, sums).items()}


@dataclass(frozen=True)
class Table:
    """One table of the summary, with the question it answers as its caption."""

    key: str
    title: str
    question: str
    build: Callable[[Estates], pd.DataFrame]


def _stacked(per_estate: Callable, estates: Estates) -> pd.DataFrame:
    parts = {name: per_estate(frame) for name, frame in estates.items()}
    return pd.concat(parts, names=["estate"]).reset_index(level="estate").reset_index(drop=True)


def _side_by_side(per_estate: Callable, estates: Estates) -> pd.DataFrame:
    return pd.DataFrame({name: per_estate(frame) for name, frame in estates.items()}).reset_index()


def _cases(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop_duplicates("config_id")


def _rows(frame):
    """Which rows does every later table use, and how many cases, families and exports stand
    behind them?"""
    count = {"rows": ("method", "size"), "cases": ("config_id", "nunique")}
    count |= {"families": ("family", "nunique"), "exports": ("export", "nunique")}
    return frame.groupby("split").agg(**count).reset_index()


def _geometry(frame):
    """Which transformations does each estate hold, and how many candidate methods does a case
    have?"""
    by_case = frame.groupby(["geometry", "config_id"])["method"]
    per_case = by_case.agg(methods_per_case="nunique", rows="size").reset_index()
    by = per_case.groupby(["geometry", "methods_per_case"])["rows"]
    return by.agg(cases="size", rows="sum").reset_index()


def _ranges(frame):
    """Does every input sit in its physical range, and where does each rule come from?"""
    found = ds.range_check(_cases(frame), [rule for rule, _ in RANGE_RULES])
    found["source"] = [source for _, source in RANGE_RULES]
    return found.set_index(["rule", "source"])["n_violations"]


def _checks(frame):
    """What did each check of notebook 01 find on the estates, as a count?"""
    cases = _cases(frame)
    measured = [*NUMERIC, *fr.LADDER_CATEGORICAL_INPUTS, *fr.LADDER_OUTCOMES]
    cells = ds.missing_summary(frame, measured)[["n_missing", "n_nonfinite"]]
    repeats = ds.duplicate_key_report(frame, ["config_id", "method"])
    outliers = ds.iqr_outlier_summary(frame, "rmse")["n_high_outliers"]
    methods = frame.groupby("config_id")["method"].nunique()
    found = {
        "1 missing or infinite cells in inputs and outcomes, per row": cells.to_numpy().sum(),
        "2 duplicate (config_id, method) rows": repeats["n_duplicate_rows"],
        "3 constant numeric inputs": ", ".join(ds.constant_columns(cases, NUMERIC)) or "none",
        "4 range rule violations, cases summed over rules": _ranges(frame).sum(),
        "5 all-dry cases": (cases["zero_fraction"] == 1).sum(),
        "6 high RMSE outliers by the 1.5 IQR rule within method": outliers.sum(),
        "6 rows with variance_ratio above 1e6": (frame["variance_ratio"] > 1e6).sum(),
        "7 handled upstream, cases with two methods": (methods == 2).sum(),
    }
    return pd.Series(found, dtype=object).rename_axis("check")


def _inputs(frame):
    """What values does each numeric input take in each estate (five quantiles, one row per
    case)?"""
    wide = _cases(frame)[list(NUMERIC)].quantile([0, 0.25, 0.5, 0.75, 1]).T
    return wide.set_axis(["min", "q25", "median", "q75", "max"], axis=1).reset_index(names="input")


def _outcomes(frame):
    """How large is the error each method adds, by geometry, and how many rows are high
    outliers (above the 1.5 IQR fence of their method over all geometries)?"""
    fence = ds.iqr_outlier_summary(frame, "rmse").set_index("method")["upper_fence"]
    high = frame.assign(high_outliers=frame["rmse"] > frame["method"].map(fence))
    by = high.groupby(["geometry", "method"])
    spread = by["rmse"].agg(rows="size", median="median", q75=lambda v: v.quantile(0.75), max="max")
    return spread.assign(high_outliers=by["high_outliers"].sum()).reset_index()


def _wins(frame: pd.DataFrame) -> dict:
    wet = frame[frame["zero_fraction"] < 1]  # every method scores 0 on an all-dry case
    rmse = wet.pivot_table("rmse", "config_id", "method", "min").reindex(columns=ds.METHOD_ORDER)
    best = rmse.eq(rmse.min(axis=1), axis=0)
    alone = best["bilinear"] & (best.sum(axis=1) == 1)
    cases = frame["config_id"].nunique()
    counts = {"cases": cases, "all_dry_cases": cases - len(rmse)}
    counts |= {f"{method}_wins": best[method].sum() for method in rmse}
    counts |= {"bilinear_alone": alone.sum(), "bilinear_alone_share": alone.mean()}
    return counts | {"conservative_equals_nearest": (rmse["conservative"] == rmse["nearest"]).sum()}


def _winners(frame):
    """Within each geometry and leaving out all-dry cases, how often is each method the best,
    how often does conservative equal nearest, and how good is always choosing bilinear?"""
    return pd.DataFrame([{"geometry": g} | _wins(part) for g, part in frame.groupby("geometry")])


def _pairs(frame):
    """Which inputs carry the same information (Spearman, absolute value at least 0.8, one row
    per case)?"""
    pairs = ds.strong_pairs(ds.spearman_matrix(_cases(frame), NUMERIC))
    return pairs.rename(columns={"feature_a": "input_a", "feature_b": "input_b"})


def _feature_outcome(frame):
    """Which inputs move with the error, per estate and method? Inputs are on the row side and
    the outcome is ``rmse``."""
    rho = ds.feature_outcome_spearman(frame, NUMERIC, "rmse", by="method")
    wide = rho.pivot(index="feature", columns="group", values="rho").reindex(NUMERIC)
    return wide.dropna(how="all").rename_axis(index="input", columns=None).reset_index()


def _knobs(frame):
    """How are the Tier A cases spread over the generator's settings?"""
    cases, rows = _cases(frame), []
    for knob in (k for k in KNOBS if f"knob_{k}" in frame):
        values = cases[f"knob_{knob}"]
        counts = (pd.cut(values, 4) if knob in KNOB_RANGES else values).value_counts().sort_index()
        rows += [{"setting": knob, "value": str(v), "cases": n} for v, n in counts.items()]
    return pd.DataFrame(rows, columns=["setting", "value", "cases"])


def _entry(key: str, title: str, per_estate: Callable, layout: Callable = _stacked) -> Table:
    question = " ".join(per_estate.__doc__.split())  # the docstring is the caption
    return Table(key, title, question, partial(layout, per_estate))


TABLES: tuple[Table, ...] = (
    _entry("rows", "Rows per estate and split", _rows),
    _entry("geometry", "Geometry mix and methods per case", _geometry),
    _entry("checks", "The seven cleaning checks", _checks, _side_by_side),
    _entry("ranges", "Range rules for the 13 numeric inputs", _ranges, _side_by_side),
    _entry("inputs", "Input distributions", _inputs),
    _entry("outcomes", "RMSE per method and geometry", _outcomes),
    _entry("winners", "Which method has the lowest RMSE per case", _winners),
    _entry("pairs", "Strongly correlated input pairs", _pairs),
    _entry("feature_outcome", "Input against RMSE", _feature_outcome),
    _entry("knobs", "Tier A generator settings", _knobs),
)


def table(key: str, estates: Estates) -> pd.DataFrame:
    """The table registered under ``key``, for these estates."""
    return {entry.key: entry for entry in TABLES}[key].build(estates)


def _markdown(frame: pd.DataFrame) -> str:
    lines = [frame.columns, ["---"] * frame.shape[1], *frame.itertuples(index=False)]
    cells = ([f"{v:.4g}" if isinstance(v, float) else str(v) for v in line] for line in lines)
    return "\n".join("| " + " | ".join(line) + " |" for line in cells)


def _totals(estates: Estates) -> tuple[int, int]:
    return sum(map(len, estates.values())), sum(f["export"].nunique() for f in estates.values())


def summary_markdown(estates: Estates, *, date: str) -> str:
    """Every table under its title and its question, as one markdown document."""
    rows, exports = _totals(estates)
    lines = [
        f"# Data summary of the redesigned estates, {date}",
        "",
        "Written by `python -m terraroute.study.eda`. Rows are train and validation only. "
        f"The tables read {rows:,} rows from {exports} exports. Inputs are counted once per case "
        "and outcomes once per row.",
    ]
    for entry in TABLES:
        lines += ["", f"## {entry.title}", "", entry.question, "", _markdown(entry.build(estates))]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    repo = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exports", type=Path, default=os.environ.get(EXPORTS_ENV) or None)
    parser.add_argument("--sums", type=Path, default=repo / "data/estates/SHA256SUMS")
    parser.add_argument("--out-dir", type=Path, default=repo / "report/tables")
    parser.add_argument("--date", default=datetime.date.today().isoformat())
    args = parser.parse_args(argv)
    if args.exports is None:
        parser.error(f"give --exports or set {EXPORTS_ENV}")
    estates = load_recorded_estates(args.exports, args.sums)
    out = args.out_dir / f"data-summary-estates-{args.date}.md"
    out.write_text(summary_markdown(estates, date=args.date), encoding="utf-8")
    shown = out.relative_to(repo) if out.is_relative_to(repo) else out
    print("wrote {} ({} rows from {} exports)".format(shown, *_totals(estates)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
