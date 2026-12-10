"""Tables and figures of the confirmatory results, from the run's record alone.

Reads the JSON record that ``terraroute.study.confirmatory`` writes (``SCHEMA``) and
writes ``tables/confirmatory-results.md`` and three PDF figures under ``figures/``: H1 skill by
estate and rung, H2 coverage against the band, and H3 risk against the bound by level.

It reads the record and nothing else: no row, no export, no bucket and no ``runs/`` folder.

A record whose stamp is not the real run's stamp is refused unless ``--rehearsal`` is given, and
``--rehearsal`` takes only a rehearsal record. Every output of a rehearsal is marked
"REHEARSAL, not a result", and a rehearsal never overwrites an output that is not marked so.

The record holds a bound and a one-sided bootstrap p-value for each component, not an interval,
so the tables show no interval; the interval column says so.

AI-tool use (course disclosure): Under author direction (Marston Ward and Dennis
Johnson), AI coding assistants (Claude via Claude Code, Gemini, GitHub Copilot,
and Codex) assisted with table/figure rendering code and unit tests; the authors
reviewed and verified all numerical outputs against the confirmatory record.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from terraroute.study.confirmatory import REHEARSAL_STAMP, SCHEMA, STAMP  # noqa: E402

HERE = Path(__file__).resolve().parent
TABLE = HERE / "tables" / "confirmatory-results.md"
FIGURES = HERE / "figures"
FIGURE_NAMES = (
    "fig_confirmatory_h1_skill.pdf",
    "fig_confirmatory_h2_coverage.pdf",
    "fig_confirmatory_h3_risk.pdf",
)
MARK = "REHEARSAL, not a result"
NO_INTERVAL = "not in the record"


class RecordRefused(RuntimeError):
    """Raised when the record may not be turned into results."""


def load_record(path: Path, *, rehearsal: bool = False) -> dict:
    """Read the record and refuse one that is not the right kind of run's."""
    try:
        record = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise RecordRefused(f"{path} is not a readable JSON record: {error}") from error
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA:
        raise RecordRefused(f"{path} is not a {SCHEMA} record")
    stamp = record.get("stamp")
    if rehearsal:
        if stamp != REHEARSAL_STAMP:
            raise RecordRefused(
                f"--rehearsal takes a record stamped {REHEARSAL_STAMP!r}, not {stamp!r}"
            )
    elif stamp != STAMP:
        raise RecordRefused(
            f"the record is stamped {stamp!r}, not {STAMP!r}; "
            "pass --rehearsal to render a rehearsal, which is not a result"
        )
    statistics = record.get("statistics")
    if not isinstance(statistics, dict) or not all(h in statistics for h in ("H1", "H2", "H3")):
        raise RecordRefused(f"{path} holds no statistics for H1 to H3")
    return record


# --- formatting ----------------------------------------------------------------------------


def _num(value, places: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, str):
        return value
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.{places}f}"


def _p(value) -> str:
    return "n/a" if value is None else f"{value:.4g}"


def _row(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(header, rows) -> list[str]:
    return [_row(header), _row("---" for _ in header), *(_row(r) for r in rows)]


def _tested(statistics: Mapping) -> list[tuple[str, str, str, dict]]:
    """Every component as (hypothesis, estate, stratum label, component)."""
    out = []
    for hypothesis in ("H1", "H2", "H3"):
        for c in statistics[hypothesis]["components"]:
            if hypothesis == "H1":
                label = f"vs {c['comparator']} ({c['rung']})"
            elif hypothesis == "H2":
                label = f"score {c['score']}, {c['reading']}"
            else:
                label = f"level {c['level']}"
            out.append((hypothesis, c["estate"], label, c))
    return out


def render_table(record: Mapping, *, rehearsal: bool) -> str:
    """The Markdown of the results table."""
    statistics = record["statistics"]
    lines = ["# Confirmatory results", ""]
    if rehearsal:
        lines += [f"**{MARK}**", ""]
    lines += [
        f"Stamp: {record['stamp']}. Commit: {record.get('commit', 'unknown')}. "
        f"Holm family: H1 to H3, alpha {_num(statistics['holm']['familywise_alpha'], 3)}.",
        "",
        "## H1 to H3 by estate",
        "",
        "Interval: "
        f"{NO_INTERVAL}; the record holds a bound and a one-sided bootstrap p-value. "
        "The p-value is the component's; the Holm-adjusted p-value and the verdict are the "
        "hypothesis's.",
        "",
    ]
    rows = []
    for hypothesis, estate, label, c in _tested(statistics):
        h = statistics[hypothesis]
        vacuous = " (vacuous)" if c.get("vacuous") else ""
        rows.append(
            (
                hypothesis,
                estate,
                label + vacuous,
                _num(c.get("estimate")),
                _num(c.get("bound")),
                NO_INTERVAL,
                _p(c.get("p")),
                _p(h["adjusted_p"]),
                h["label"],
            )
        )
    lines += _table(
        (
            "Hypothesis",
            "Estate",
            "Component",
            "Estimate",
            "Bound",
            "Interval",
            "p",
            "Holm p",
            "Verdict",
        ),
        rows,
    )
    notes = [
        f"- {h}: p is one because {reason}"
        for h in ("H1", "H2", "H3")
        for reason in statistics[h].get("p_is_one_because", [])
    ]
    if notes:
        lines += ["", *notes]

    lines += ["", "## Strata", "", "Point estimates only; no p-values.", ""]
    strata = statistics.get("descriptive", {}).get("strata", {})
    rows = []
    for estate, by_stratum in strata.items():
        for stratum, entry in by_stratum.items():
            gaps = entry.get("H1_gaps") or {}
            rows.append(
                (
                    estate,
                    stratum,
                    entry.get("configs"),
                    _num(gaps.get("baseline")) if gaps else "n/a",
                    _num(gaps.get("expected_error")) if gaps else "n/a",
                    _num(entry.get("H2_coverage")),
                    ", ".join(f"{k}: {_num(v)}" for k, v in entry.get("H3_rates", {}).items()),
                )
            )
    lines += _table(
        (
            "Estate",
            "Stratum",
            "Configs",
            "H1 gap vs baseline",
            "H1 gap vs expected error",
            "H2 coverage",
            "H3 risk by level",
        ),
        rows,
    )
    h4 = statistics.get("H4", {})
    lines += ["", f"H4 is recorded and not tested (statistic: {h4.get('statistic', 'n/a')}).", ""]
    return "\n".join(lines)


# --- figures -------------------------------------------------------------------------------


def _finish(fig, ax, path: Path, title: str, rehearsal: bool) -> None:
    ax.set_title(title)
    if rehearsal:
        fig.text(
            0.5,
            0.5,
            MARK,
            ha="center",
            va="center",
            fontsize=24,
            color="red",
            alpha=0.35,
            rotation=20,
        )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", metadata={"Title": f"{title} ({MARK})" if rehearsal else title})
    plt.close(fig)


def _grouped(ax, groups: dict[str, list[tuple[str, float | None]]], ylabel: str) -> None:
    keys = sorted({k for values in groups.values() for k, _ in values})
    width = 0.8 / max(len(keys), 1)
    for j, key in enumerate(keys):
        xs, ys = [], []
        for i, values in enumerate(groups.values()):
            for k, v in values:
                if k == key and v is not None and not math.isinf(v):
                    xs.append(i + j * width)
                    ys.append(v)
        ax.bar(xs, ys, width=width, label=key)
    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(groups))], list(groups))
    ax.set_ylabel(ylabel)
    if keys:
        ax.legend(fontsize=8)


def figure_h1(statistics: Mapping, path: Path, rehearsal: bool) -> None:
    groups: dict[str, list] = {}
    for c in statistics["H1"]["components"]:
        groups.setdefault(f"{c['estate']}\n{c['rung']}", []).append(
            (c["comparator"], c["estimate"])
        )
    fig, ax = plt.subplots(figsize=(6, 4))
    _grouped(ax, groups, "RMSE gain over the comparator")
    bound = statistics["bounds"]["H1"]
    ax.axhline(bound, color="black", linestyle="--", linewidth=1, label=f"bound {bound:g}")
    ax.legend(fontsize=8)
    _finish(fig, ax, path, "H1: skill by estate and rung", rehearsal)


def figure_h2(statistics: Mapping, path: Path, rehearsal: bool) -> None:
    components = statistics["H2"]["components"]
    fig, ax = plt.subplots(figsize=(6, 4))
    estates = [c["estate"] for c in components]
    ax.bar(estates, [c["estimate"] for c in components])
    bound = statistics["bounds"]["H2"]
    ax.axhline(bound, color="black", linestyle="--", linewidth=1, label=f"bound {bound:g}")
    ax.set_ylim(0, 1)
    ax.set_ylabel("coverage")
    ax.legend(fontsize=8)
    _finish(fig, ax, path, "H2: coverage against the band", rehearsal)


def figure_h3(statistics: Mapping, path: Path, rehearsal: bool) -> None:
    groups: dict[str, list] = {}
    for c in statistics["H3"]["components"]:
        groups.setdefault(c["estate"], []).append((f"level {c['level']}", c.get("estimate")))
    fig, ax = plt.subplots(figsize=(6, 4))
    _grouped(ax, groups, "risk")
    bound = statistics["bounds"]["H3"]
    ax.axhline(bound, color="black", linestyle="--", linewidth=1, label=f"bound {bound:g}")
    ax.legend(fontsize=8)
    _finish(fig, ax, path, "H3: risk against the bound by level", rehearsal)


# --- writing -------------------------------------------------------------------------------


def _refuse_overwriting_a_result(paths, *, rehearsal: bool) -> None:
    if not rehearsal:
        return
    for path in paths:
        if not path.exists():
            continue
        if path.suffix == ".md":
            marked = MARK in path.read_text()
        else:
            marked = MARK.encode() in path.read_bytes()
        if not marked:
            raise RecordRefused(
                f"{path} is not marked as a rehearsal; a rehearsal will not replace it"
            )


def write_results(
    record_path: Path,
    *,
    rehearsal: bool = False,
    table: Path = TABLE,
    figures: Path = FIGURES,
) -> list[Path]:
    """Write the table and the three figures; return their paths."""
    record = load_record(record_path, rehearsal=rehearsal)
    statistics = record["statistics"]
    figure_paths = [figures / name for name in FIGURE_NAMES]
    _refuse_overwriting_a_result([table, *figure_paths], rehearsal=rehearsal)
    text = render_table(record, rehearsal=rehearsal)
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text(text)
    for draw, path in zip((figure_h1, figure_h2, figure_h3), figure_paths, strict=True):
        draw(statistics, path, rehearsal)
    return [table, *figure_paths]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("record", type=Path, help="the confirmatory record JSON")
    parser.add_argument("--rehearsal", action="store_true", help="render a rehearsal record")
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--figures", type=Path, default=FIGURES)
    args = parser.parse_args(argv)
    try:
        written = write_results(
            args.record, rehearsal=args.rehearsal, table=args.table, figures=args.figures
        )
    except RecordRefused as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 2
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
