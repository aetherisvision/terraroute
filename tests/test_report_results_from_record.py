"""Tests of ``report/results_from_record.py`` on a planted record.

The record is built from the confirmatory module's own constants and its own statistics seam
(``compute_confirmatory_statistics``) over the planted estates of the statistics tests, with the
header ``run()`` writes. No bucket is read, no Vertex job runs and no held-out, test-split,
calibration or confirmatory row, and nothing under ``runs/``, is touched.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from test_study_confirmatory_statistics import DOCUMENT, world

from terraroute.study import confirmatory

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "results_from_record.py"
spec = importlib.util.spec_from_file_location("results_from_record", SCRIPT)
results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(results)


@pytest.fixture(scope="module")
def statistics() -> dict:
    return confirmatory.compute_confirmatory_statistics(DOCUMENT, world())


def _record(statistics: dict, stamp: str) -> dict:
    return {
        "schema_version": confirmatory.SCHEMA,
        "stamp": stamp,
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "analysis_order": [h.id for h in DOCUMENT.hypotheses],
        "statistics": statistics,
    }


def _write(tmp_path: Path, statistics: dict, stamp: str, **changes) -> Path:
    path = tmp_path / "record.json"
    path.write_text(json.dumps({**_record(statistics, stamp), **changes}))
    return path


def _out(tmp_path: Path) -> dict:
    return {"table": tmp_path / "t" / "confirmatory-results.md", "figures": tmp_path / "f"}


def test_a_real_record_gives_the_table_and_three_pdf_figures(tmp_path, statistics):
    record = _write(tmp_path, statistics, confirmatory.STAMP)

    written = results.write_results(record, **_out(tmp_path))

    assert [p.name for p in written[1:]] == list(results.FIGURE_NAMES)
    for path in written[1:]:
        assert path.read_bytes().startswith(b"%PDF")
    text = written[0].read_text()
    assert "REHEARSAL" not in text
    for hypothesis in ("H1", "H2", "H3"):
        assert f"| {hypothesis} |" in text
    for estate in statistics["bootstrap"]["estates"]:
        assert estate["estate"] in text
    label = statistics["H2"]["label"]
    adjusted = f"{statistics['H2']['adjusted_p']:.4g}"
    assert label in text and adjusted in text
    assert "## Strata" in text


def test_the_table_carries_estimate_bound_p_holm_p_and_verdict(tmp_path, statistics):
    record = _write(tmp_path, statistics, confirmatory.STAMP)
    results.write_results(record, **_out(tmp_path))
    rows = [
        line
        for line in _out(tmp_path)["table"].read_text().splitlines()
        if line.startswith("| H3 |")
    ]
    components = statistics["H3"]["components"]

    assert len(rows) == len(components)
    cells = [c.strip() for c in rows[0].strip("|").split("|")]
    first = components[0]
    assert cells[1] == first["estate"]
    assert cells[3] == results._num(first["estimate"])
    assert cells[4] == results._num(first["bound"])
    assert cells[6] == results._p(first["p"])
    assert cells[7] == results._p(statistics["H3"]["adjusted_p"])
    assert cells[8] == statistics["H3"]["label"]


def test_a_rehearsal_stamp_is_refused_without_the_flag_and_writes_nothing(tmp_path, statistics):
    record = _write(tmp_path, statistics, confirmatory.REHEARSAL_STAMP)

    with pytest.raises(results.RecordRefused, match="--rehearsal"):
        results.write_results(record, **_out(tmp_path))

    assert not (tmp_path / "t").exists() and not (tmp_path / "f").exists()


def test_any_other_stamp_is_refused(tmp_path, statistics):
    record = _write(tmp_path, statistics, "something else")

    with pytest.raises(results.RecordRefused, match="stamped"):
        results.write_results(record, **_out(tmp_path))
    with pytest.raises(results.RecordRefused, match="--rehearsal takes"):
        results.write_results(record, rehearsal=True, **_out(tmp_path))


def test_the_flag_does_not_relabel_a_real_record(tmp_path, statistics):
    record = _write(tmp_path, statistics, confirmatory.STAMP)

    with pytest.raises(results.RecordRefused, match="--rehearsal takes"):
        results.write_results(record, rehearsal=True, **_out(tmp_path))


def test_a_wrong_schema_or_an_unreadable_record_is_refused(tmp_path, statistics):
    wrong = _write(tmp_path, statistics, confirmatory.STAMP, schema_version="other/1")
    with pytest.raises(results.RecordRefused, match="record"):
        results.write_results(wrong, **_out(tmp_path))
    broken = tmp_path / "broken.json"
    broken.write_text("{")
    with pytest.raises(results.RecordRefused, match="readable"):
        results.write_results(broken, **_out(tmp_path))


def test_a_rehearsal_marks_every_output(tmp_path, statistics):
    record = _write(tmp_path, statistics, confirmatory.REHEARSAL_STAMP)

    written = results.write_results(record, rehearsal=True, **_out(tmp_path))

    assert results.MARK in written[0].read_text()
    for path in written[1:]:
        assert results.MARK.encode() in path.read_bytes()


def test_a_rehearsal_does_not_replace_a_real_output_but_replaces_its_own(tmp_path, statistics):
    out = _out(tmp_path)
    results.write_results(_write(tmp_path, statistics, confirmatory.STAMP), **out)
    before = out["table"].read_bytes()
    rehearsal = _write(tmp_path, statistics, confirmatory.REHEARSAL_STAMP)

    with pytest.raises(results.RecordRefused, match="not marked"):
        results.write_results(rehearsal, rehearsal=True, **out)
    assert out["table"].read_bytes() == before

    other = _out(tmp_path / "other")
    results.write_results(rehearsal, rehearsal=True, **other)
    results.write_results(rehearsal, rehearsal=True, **other)


def test_the_cli_exits_two_on_a_refusal_and_zero_on_success(tmp_path, statistics, capsys):
    out = _out(tmp_path)
    flags = ["--table", str(out["table"]), "--figures", str(out["figures"])]
    refused = _write(tmp_path, statistics, confirmatory.REHEARSAL_STAMP)

    assert results.main([str(refused), *flags]) == 2
    assert "refused" in capsys.readouterr().err
    assert results.main([str(refused), "--rehearsal", *flags]) == 0


def test_a_vacuous_or_infinite_component_renders(tmp_path, statistics):
    changed = json.loads(json.dumps(statistics))
    component = changed["H3"]["components"][0]
    component.update(estimate=None, p=None, vacuous=True, favourable=False)
    changed["H1"]["components"][0]["estimate"] = None
    record = _write(tmp_path, changed, confirmatory.STAMP)

    written = results.write_results(record, **_out(tmp_path))

    assert "(vacuous)" in written[0].read_text()
