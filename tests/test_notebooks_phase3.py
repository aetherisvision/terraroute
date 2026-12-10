"""Notebooks 03 and 04 as committed show what the Phase 3 modules compute.

The notebooks are read as JSON and never executed here, so the checks run
without Jupyter. A number stored in a notebook is compared with a fresh call
to the module that printed it, on the same course sample, so an export left
stale by a later module change fails.

Notebook 03's estimation variance is that of a conservative plan from a
source of 8 by 8 cells over one degree onto 3 by 3 cells of twice the size,
shifted by half a source cell. The shift matters. A nested target is the
exact mean of its source cells, and its estimation variance is almost zero.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pytest

from terraroute.study.baselines import additive, gradient_boosting
from terraroute.study.baselines.estimation_variance import (
    COVARIANCES,
    CovarianceModel,
    PlanWeights,
    estimation_variance,
)
from terraroute.study.baselines.physics_rule import RULE_NAME, select_baseline
from terraroute.study.estates.cases import axis_overlap_weights
from terraroute.study.features.frame import load_ladder_frame
from terraroute.study.operators.geographic import GeoGrid

TERRAROUTE = Path(__file__).resolve().parents[1]
NOTEBOOKS = TERRAROUTE / "notebooks"
COURSE_SAMPLE = TERRAROUTE / "data" / "course_sample" / "tier_b"
NAMES = ("03_pipeline_design", "04_model_training")
PRODUCTS = ("mrms", "imerg")
RANGES_KM = (5.0, 25.0, 100.0)

LADDER_ROW = re.compile(
    r"^\s*(mrms|imerg)\s+(baseline|rung [123])\s+(\S+)\s+(\d+\.\d+)\b", re.MULTILINE
)
SPLIT_COUNTS = re.compile(r"(\{'train': \d+, 'validation': \d+[^}]*\})")
VARIANCE_ROW = re.compile(
    r"^\s*(exponential|gaussian)\s+(\d+\.\d+)\s+(\d\.\d+e[-+]\d+)\s*$", re.MULTILINE
)


def _cells(name: str) -> list[dict]:
    return json.loads((NOTEBOOKS / f"{name}.ipynb").read_text(encoding="utf-8"))["cells"]


def _phase3_cells(name: str) -> list[dict]:
    """The cells from the redesigned study's heading up to the summary."""
    cells = _cells(name)
    headings = [
        "".join(cell["source"]).lstrip() if cell["cell_type"] == "markdown" else ""
        for cell in cells
    ]
    starts = [i for i, text in enumerate(headings) if text.startswith("## The redesigned")]
    assert len(starts) == 1, f"{name} has {len(starts)} sections on the redesigned study"
    ends = [i for i, text in enumerate(headings) if text.startswith("## Summary")]
    assert len(ends) == 1 and starts[0] < ends[0], f"{name} has no summary after the section"
    return cells[starts[0] : ends[0]]


def _printed(cells: list[dict]) -> str:
    return "".join(
        "".join(output.get("text", ""))
        for cell in cells
        if cell["cell_type"] == "code"
        for output in cell["outputs"]
        if output["output_type"] == "stream"
    )


@pytest.mark.parametrize("name", NAMES)
def test_notebook_was_executed_top_to_bottom_without_an_error(name):
    code = [cell for cell in _cells(name) if cell["cell_type"] == "code"]

    assert [cell["execution_count"] for cell in code] == list(range(1, len(code) + 1))
    assert not [
        output for cell in code for output in cell["outputs"] if output["output_type"] == "error"
    ]


def _ladder_scores(product: str) -> dict[tuple[str, str], float]:
    frame = load_ladder_frame(COURSE_SAMPLE / product, require_pairs=False)
    train, validation = frame.rows("train"), frame.rows("validation")
    baseline = select_baseline(validation)
    rungs = {
        ("rung 2", additive.RUNG_NAME): additive.AdditiveModel.fit(train),
        ("rung 3", gradient_boosting.RUNG_NAME): gradient_boosting.BoostedModel.fit(train),
    }
    scores = {
        ("baseline", baseline.name): baseline.scores[baseline.name]["mean_regret"],
        ("rung 1", RULE_NAME): baseline.scores[RULE_NAME]["mean_regret"],
    }
    for key, model in rungs.items():
        comparison = additive.compare_with_baseline(model, validation)
        scores[key] = comparison.model_score["mean_regret"]
    return scores


@pytest.mark.parametrize("product", PRODUCTS)
def test_notebook_04_stores_the_validation_regret_the_ladder_computes(product):
    stored = {
        (rung, routing): float(value)
        for found, rung, routing, value in LADDER_ROW.findall(
            _printed(_phase3_cells("04_model_training"))
        )
        if found == product
    }

    expected = _ladder_scores(product)

    assert stored.keys() == expected.keys()
    assert stored == pytest.approx(expected, abs=1e-6)


def _shifted_plan() -> PlanWeights:
    source_edges = np.linspace(0.0, 1.0, 9)
    target_edges = 0.0625 + 0.25 * np.arange(4)
    source = GeoGrid(lon_edges=-100.0 + source_edges, lat_edges=35.0 + source_edges)
    target = GeoGrid(lon_edges=-100.0 + target_edges, lat_edges=35.0 + target_edges)
    dense = np.kron(
        axis_overlap_weights(source.lat_edges, target.lat_edges, sine=True),
        axis_overlap_weights(source.lon_edges, target.lon_edges, sine=False),
    )
    rows, cols = np.nonzero(dense)
    mapped = np.ones(target.shape, dtype=bool)
    return PlanWeights("conservative", source, target, rows, cols, dense[rows, cols], mapped)


def test_notebook_03_stores_the_estimation_variance_the_baseline_computes():
    stored = {
        (family, float(range_km)): float(rmse)
        for family, range_km, rmse in VARIANCE_ROW.findall(
            _printed(_phase3_cells("03_pipeline_design"))
        )
    }

    plan = _shifted_plan()
    expected = {
        (family, range_km): float(
            np.sqrt(estimation_variance(plan, CovarianceModel(g, 1.0, range_km)).mean())
        )
        for family, g in COVARIANCES.items()
        for range_km in RANGES_KM
    }

    assert stored.keys() == expected.keys()
    assert stored == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(("name", "products"), [(NAMES[0], PRODUCTS[:1]), (NAMES[1], PRODUCTS)])
def test_phase_3_cells_store_the_train_and_validation_row_counts_only(name, products):
    stored = [
        ast.literal_eval(found) for found in SPLIT_COUNTS.findall(_printed(_phase3_cells(name)))
    ]

    expected = [
        load_ladder_frame(COURSE_SAMPLE / product, require_pairs=False)
        .keys["split"]
        .value_counts()
        .to_dict()
        for product in products
    ]

    assert stored == expected
    assert all(set(counts) == {"train", "validation"} for counts in stored)


@pytest.mark.parametrize("name", NAMES)
def test_notebook_has_a_pdf_export(name):
    pdf = NOTEBOOKS / "pdf" / f"{name}.pdf"

    assert pdf.is_file()
    assert pdf.read_bytes().startswith(b"%PDF")
