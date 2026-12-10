"""No module of the calibration package reads a calibration or test row before the freeze.

The scan reads the source of every module under ``study/calibration``. A call
of the loader has to leave ``splits`` at its default, which returns train and
validation rows, no call of ``rows`` may name another split, and no string in
the code may be the name of another split. Docstrings are not code. A module
that runs after the freeze is added to ``AFTER_THE_FREEZE`` by name.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from terraroute.study import calibration
from terraroute.study.features.frame import DEFAULT_SPLITS, SPLITS

MODULES = sorted(Path(calibration.__file__).parent.glob("*.py"))
AFTER_THE_FREEZE: frozenset[str] = frozenset({"run.py"})
LOADER = "load_ladder_frame"
OTHER_SPLITS = frozenset(SPLITS) - frozenset(DEFAULT_SPLITS)


def _called_name(call: ast.Call) -> str:
    function = call.func
    return function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")


def _reads_outside_the_default(source: str) -> list[str]:
    found = []
    tree = ast.parse(source)
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
        and ast.get_docstring(node, clean=False) is not None
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and id(node) not in docstrings:
            if node.value in OTHER_SPLITS:
                found.append(f"line {node.lineno}: the split {node.value!r} is named")
        if not isinstance(node, ast.Call):
            continue
        name = _called_name(node)
        if name == LOADER and (
            len(node.args) > 1 or any(k.arg in ("splits", None) for k in node.keywords)
        ):
            found.append(f"line {node.lineno}: the loader is called with splits")
        if name == "rows":
            named = [a.value for a in node.args if isinstance(a, ast.Constant)]
            if len(named) != len(node.args) or set(named) - set(DEFAULT_SPLITS) or node.keywords:
                found.append(f"line {node.lineno}: rows of a split outside {DEFAULT_SPLITS}")
    return found


def test_the_default_splits_are_train_and_validation():
    assert DEFAULT_SPLITS == ("train", "validation")


def test_the_scan_covers_the_score_modules():
    assert {"cqr.py", "hierarchical.py", "upper_quantile.py"} <= {p.name for p in MODULES}


@pytest.mark.parametrize("module", MODULES, ids=lambda path: path.name)
def test_no_module_reads_a_split_outside_the_default(module):
    if module.name in AFTER_THE_FREEZE:
        pytest.skip("runs after the freeze")
    assert _reads_outside_the_default(module.read_text()) == []


@pytest.mark.parametrize(
    "source",
    [
        'load_ladder_frame(export, splits=("calibration",))',
        'load_ladder_frame(export, ("train", "test"))',
        "frame.load_ladder_frame(export, **options)",
        'pooled.rows("calibration")',
        'pooled.rows("test")',
        "pooled.rows(split)",
        'load(export, splits=("calibration",))',
        'keys["split"] == "calibration"',
        'keys["split"].isin(["test"])',
        'def f():\n    """Doc."""\n    return "test"',
    ],
)
def test_the_scan_finds_a_read_outside_the_default(source):
    assert _reads_outside_the_default(source)


@pytest.mark.parametrize(
    "source",
    [
        "load_ladder_frame(export, require_pairs=False)",
        'pooled.rows("train")',
        'pooled.rows("validation")',
        'def f():\n    """Nothing is fitted on the calibration events, or on test."""',
    ],
)
def test_the_scan_passes_a_read_of_the_default_splits(source):
    assert _reads_outside_the_default(source) == []
