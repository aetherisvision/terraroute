"""Notebooks 01 and 02 as committed show what the estates module computes.

The notebooks are read as JSON and never executed here, so the checks run
without Jupyter. A table stored in a notebook is compared with a fresh call
to ``eda.table`` on the same course sample, so an export left stale by a
later module change fails. The estate numbers a notebook shows are compared
with the committed dated table and the committed figures.
"""

from __future__ import annotations

import ast
import base64
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from terraroute.study import eda

TERRAROUTE = Path(__file__).resolve().parents[1]
NOTEBOOKS = TERRAROUTE / "notebooks"
COURSE_SAMPLE = TERRAROUTE / "data" / "course_sample" / "tier_b"
REPORT = TERRAROUTE / "report"
DATED_TABLE = REPORT / "tables" / "data-summary-estates-2026-11-17.md"
CLEANING, EXPLORING = "01_data_cleaning", "02_exploratory_data_analysis"
NAMES = (CLEANING, EXPLORING)
SAMPLE_TABLES = {
    CLEANING: ("checks", "ranges"),
    EXPLORING: ("geometry", "outcomes", "winners", "pairs", "feature_outcome"),
}
# The source of each range rule is too wide for a PDF page, so notebook 01 leaves that column out.
NOT_PRINTED = {"ranges": ["source"]}
# The whole dated table does not fit a PDF page, so notebook 02 shows these sections of it.
ESTATE_SECTIONS = ("rows", "geometry", "checks", "winners", "knobs")
ESTATE_FIGURES = tuple(f"fig_ds{number}-estates.png" for number in range(1, 6))
SPLIT_COUNTS = re.compile(r"(\{'train': \d+, 'validation': \d+[^}]*\})")
OTHER_SPLITS = re.compile(r"calibration|\btest\b", re.IGNORECASE)


def _cells(name: str) -> list[dict]:
    return json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]


def _source(cell: dict) -> str:
    return "".join(cell["source"])


def _estates_cells(name: str) -> list[dict]:
    """The cells from the redesigned estates' heading up to the summary."""
    cells = _cells(name)
    headings = [_source(cell).lstrip() if cell["cell_type"] == "markdown" else "" for cell in cells]
    starts = [i for i, text in enumerate(headings) if text.startswith("## The redesigned estates")]
    assert len(starts) == 1, f"{name} has {len(starts)} sections on the redesigned estates"
    ends = [i for i, text in enumerate(headings) if text.startswith("## Summary")]
    assert len(ends) == 1 and starts[0] < ends[0], f"{name} has no summary after the section"
    return cells[starts[0] : ends[0]]


def _outputs(cells: list[dict]) -> list[dict]:
    return [output for cell in cells if cell["cell_type"] == "code" for output in cell["outputs"]]


def _printed(cells: list[dict]) -> str:
    streams = [o for o in _outputs(cells) if o["output_type"] == "stream"]
    return "".join("".join(output["text"]) for output in streams)


def _shown(cells: list[dict], kind: str) -> list[str]:
    """Every displayed value of one MIME type, in the order the cells show them."""
    return ["".join(o["data"][kind]) for o in _outputs(cells) if kind in o.get("data", {})]


@pytest.fixture(scope="module")
def sample():
    return {product: eda.load_estate([COURSE_SAMPLE / product]) for product in ("mrms", "imerg")}


@pytest.mark.parametrize("name", NAMES)
def test_notebook_was_executed_top_to_bottom_without_an_error(name):
    code = [cell for cell in _cells(name) if cell["cell_type"] == "code"]

    assert [cell["execution_count"] for cell in code] == list(range(1, len(code) + 1))
    assert not [o for o in _outputs(code) if o["output_type"] == "error"]


@pytest.mark.parametrize("name", NAMES)
def test_estates_section_is_named_where_the_notebook_opens_and_closes(name):
    cells = _cells(name)

    assert _estates_cells(name)
    assert "redesigned estates" in _source(cells[0])
    assert _source(cells[-1]).lstrip().startswith("## Summary")
    assert "redesigned estates" in _source(cells[-1])


@pytest.mark.parametrize("name", NAMES)
def test_estates_section_stores_the_tables_the_module_computes(name, sample):
    printed = _printed(_estates_cells(name))

    for key in SAMPLE_TABLES[name]:
        fresh = (
            eda.table(key, sample).drop(columns=NOT_PRINTED.get(key, [])).to_string(line_width=80)
        )
        assert fresh in printed, f"the {key} table stored in {name} is stale"


@pytest.mark.parametrize("name", NAMES)
def test_estates_section_stores_the_train_and_validation_row_counts_only(name):
    cells = _estates_cells(name)

    stored = [ast.literal_eval(found) for found in SPLIT_COUNTS.findall(_printed(cells))]

    assert stored == [{"train": 280, "validation": 90}, {"train": 270, "validation": 75}]
    texts = [_source(cell) for cell in cells] + [_printed(cells)]
    texts += _shown(cells, "text/markdown") + _shown(cells, "text/plain")
    named = [line for text in texts for line in text.splitlines() if OTHER_SPLITS.search(line)]
    assert not named, f"{name} names another split in {named}"


@pytest.mark.parametrize("name", NAMES)
def test_estates_section_says_which_numbers_are_the_course_samples(name):
    prose = " ".join(_source(c) for c in _estates_cells(name) if c["cell_type"] == "markdown")

    assert "course sample" in prose
    assert f"report/tables/{DATED_TABLE.name}" in prose


def _dated_sections() -> dict[str, str]:
    """The committed dated table cut at its second-level headings, as title and body."""
    parts = DATED_TABLE.read_text(encoding="utf-8").split("\n## ")[1:]
    return {title: body.strip() for title, body in (part.split("\n", 1) for part in parts)}


def _as_frame(section: str) -> str:
    """A section's question, then its table as the columns of a frame, 80 characters wide."""
    question, *rows = [line.strip("| ").split(" | ") for line in section.splitlines() if line]
    return f"{question[0]}\n{pd.DataFrame(rows[2:], columns=rows[0]).to_string(line_width=80)}"


def test_notebook_02_stores_the_sections_of_the_committed_dated_table():
    cells = _estates_cells(EXPLORING)
    titles = [entry.title for entry in eda.TABLES if entry.key in ESTATE_SECTIONS]
    sections = _dated_sections()
    # The winners rows are too wide for a rendered PDF table, so that section is printed as a frame.
    winners = titles.pop(3)

    stored = _shown(cells, "text/markdown")

    assert list(sections) == [entry.title for entry in eda.TABLES]
    assert stored == [f"**{title}.** {sections[title]}" for title in titles]
    assert f"{winners}. {_as_frame(sections[winners])}\n" in _printed(cells)
    assert "bilinear_alone_share" in sections[winners] and "0.5307" in _printed(cells)
    assert winners == "Which method has the lowest RMSE per case"
    assert "| tier-a | train | 35994 | 11998 | 11998 | 1 |" in stored[0]


def test_notebook_02_stores_the_committed_estate_figures_after_two_of_its_own():
    stored = [base64.b64decode(png) for png in _shown(_estates_cells(EXPLORING), "image/png")]

    committed = [(REPORT / "figures" / name).read_bytes() for name in ESTATE_FIGURES]

    assert len(stored) == 7
    assert all(png.startswith(b"\x89PNG") for png in stored[:2])
    assert stored[2:] == committed
    assert not set(stored[:2]) & set(committed)


@pytest.mark.parametrize("name", NAMES)
def test_notebook_has_a_pdf_export(name):
    pdf = NOTEBOOKS / "pdf" / f"{name}.pdf"

    assert pdf.is_file()
    assert pdf.read_bytes().startswith(b"%PDF")
