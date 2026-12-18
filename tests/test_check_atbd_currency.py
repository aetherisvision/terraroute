"""Unit tests for TerraRoute path-triggered ATBD currency and citation audit."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "check_atbd_currency.py"
_SPEC = importlib.util.spec_from_file_location("check_atbd_currency", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
currency = importlib.util.module_from_spec(_SPEC)
sys.modules["check_atbd_currency"] = currency
_SPEC.loader.exec_module(currency)


class CheckAtbdCurrencyTests(unittest.TestCase):
    """Verify citation auditing and path-triggered currency rules."""

    def test_live_repository_audit_passes(self) -> None:
        """The committed docs/atbd/README.md cites only real paths and symbols."""
        report = currency.audit_repository(_REPO_ROOT)
        self.assertTrue(report.ok, f"paths={report.missing_paths}, syms={report.missing_symbols}")
        self.assertIn("docs/atbd/README.md", report.markdown_files)
        self.assertGreater(len(report.checked_paths), 35)
        self.assertGreater(len(report.checked_symbols), 30)
        self.assertEqual(currency.main(["--repo-root", str(_REPO_ROOT), "--audit"]), 0)

    def test_audit_flags_missing_paths_and_missing_symbols(self) -> None:
        """Audit fails closed when a cited file path or Python AST symbol is absent."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs" / "atbd" / "sub").mkdir(parents=True)
            (root / "src" / "terraroute").mkdir(parents=True)
            mod = root / "src" / "terraroute" / "sample.py"
            mod.write_text(
                "CONSTANT = 1.0\n\n"
                "class Box:\n"
                "    def area(self) -> float:\n"
                "        return CONSTANT\n",
                encoding="utf-8",
            )
            doc = root / "docs" / "atbd" / "README.md"
            doc.write_text(
                "# Test ATBD\n"
                "- Valid: `src/terraroute/sample.py::CONSTANT`, "
                "`src/terraroute/sample.py::Box.area`.\n"
                "- Missing symbol: `src/terraroute/sample.py::Box.volume`.\n",
                encoding="utf-8",
            )
            nested_doc = root / "docs" / "atbd" / "sub" / "nested.md"
            nested_doc.write_text(
                "# Nested ATBD\n- Missing path: `data/missing-manifest.json`.\n",
                encoding="utf-8",
            )
            report = currency.audit_repository(root)
            self.assertFalse(report.ok)
            self.assertEqual(
                report.markdown_files,
                ("docs/atbd/README.md", "docs/atbd/sub/nested.md"),
            )
            self.assertEqual(
                report.missing_paths,
                ("docs/atbd/sub/nested.md: data/missing-manifest.json",),
            )
            self.assertEqual(
                report.missing_symbols,
                ("docs/atbd/README.md: src/terraroute/sample.py::Box.volume",),
            )
            self.assertEqual(currency.main(["--repo-root", str(root), "--audit"]), 1)

    def test_governed_algorithm_path_classifier(self) -> None:
        """Package Python modules under src/terraroute/ (including test_open.py) are governed."""
        self.assertTrue(
            currency.is_governed_algorithm_path(
                "src/terraroute/study/operators/geographic.py"
            )
        )
        self.assertTrue(currency.is_governed_algorithm_path("src/terraroute/policy.py"))
        self.assertTrue(currency.is_governed_algorithm_path("src/terraroute/test_open.py"))
        self.assertFalse(
            currency.is_governed_algorithm_path("tests/test_study_operators.py")
        )
        self.assertFalse(currency.is_governed_algorithm_path("tests/conftest.py"))
        self.assertFalse(currency.is_governed_algorithm_path("scripts/check_atbd_currency.py"))
        self.assertFalse(currency.is_governed_algorithm_path("pixi.lock"))
        self.assertFalse(currency.is_governed_algorithm_path("docs/STUDY.md"))

    def test_atbd_doc_path_matches_audit_discovery(self) -> None:
        """is_atbd_doc_path and audit_repository agree on direct and nested docs/atbd/*.md."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "docs" / "atbd" / "appendices").mkdir(parents=True)
            candidates = {
                "docs/atbd/README.md": True,
                "docs/atbd/appendices/operators.md": True,
                "docs/atbd/notes.txt": False,
                "docs/ATBD.md": False,
            }
            for rel_path, expected in candidates.items():
                disk = root / rel_path
                disk.parent.mkdir(parents=True, exist_ok=True)
                disk.write_text("# Doc\n", encoding="utf-8")
                self.assertEqual(currency.is_atbd_doc_path(rel_path), expected, rel_path)
            report = currency.audit_repository(root)
            self.assertEqual(
                set(report.markdown_files),
                {rel for rel, ok in candidates.items() if ok},
            )

    def test_evaluate_changed_paths_triggers_only_on_relevant_changes(self) -> None:
        """Governed package edits require docs/atbd/**/*.md; tests and general docs do not."""
        existing = {
            "src/terraroute/study/calibration/cqr.py",
            "src/terraroute/test_open.py",
            "tests/test_study_calibration_cqr.py",
            "docs/STUDY.md",
            "docs/atbd/README.md",
        }
        exists_fn = existing.__contains__

        unpaired = currency.evaluate_changed_paths(
            ["src/terraroute/study/calibration/cqr.py"],
            exists=exists_fn,
        )
        self.assertFalse(unpaired.ok)
        self.assertEqual(
            unpaired.governed_triggers,
            ("src/terraroute/study/calibration/cqr.py",),
        )

        test_open_unpaired = currency.evaluate_changed_paths(
            ["src/terraroute/test_open.py"],
            exists=exists_fn,
        )
        self.assertFalse(test_open_unpaired.ok)
        self.assertEqual(
            test_open_unpaired.governed_triggers,
            ("src/terraroute/test_open.py",),
        )

        paired = currency.evaluate_changed_paths(
            [
                "src/terraroute/study/calibration/cqr.py",
                "docs/atbd/README.md",
            ],
            exists=exists_fn,
        )
        self.assertTrue(paired.ok)
        self.assertEqual(paired.atbd_updates, ("docs/atbd/README.md",))

        deleted_atbd = currency.evaluate_changed_paths(
            [
                "src/terraroute/study/calibration/cqr.py",
                "docs/atbd/deleted.md",
            ],
            exists=exists_fn,
        )
        self.assertFalse(deleted_atbd.ok)

        non_governed = currency.evaluate_changed_paths(
            [
                "tests/test_study_calibration_cqr.py",
                "docs/STUDY.md",
            ],
            exists=exists_fn,
        )
        self.assertTrue(non_governed.ok)
        self.assertEqual(non_governed.governed_triggers, ())

    def test_unsafe_paths_fail_closed(self) -> None:
        """Non-canonical or escaping paths raise CurrencyError."""
        for bad in ("", "/abs/path.py", "./src/terraroute/a.py", "../outside.py", "a\\b.py"):
            with self.assertRaises(currency.CurrencyError):
                currency.normalize_rel_path(bad)

    def test_audit_rejects_inline_escaping_and_non_canonical_citations(self) -> None:
        """Inline-code citations cannot escape repo_root via '..' or external symlinks."""
        with tempfile.TemporaryDirectory() as outer:
            outer_path = Path(outer)
            outside_file = outer_path / "outside.py"
            outside_file.write_text("SECRET = 1\n", encoding="utf-8")

            root = outer_path / "repo"
            (root / "docs" / "atbd").mkdir(parents=True)
            (root / "src").mkdir(parents=True)
            (root / "src" / "escape_link.py").symlink_to(outside_file)
            (root / "docs" / "atbd" / "README.md").write_text(
                "# Escaping citations\n"
                "- Dotdot escape: `src/../../outside.py`\n"
                "- Non-canonical: `src/./inside.py`\n"
                "- Symlink escape: `src/escape_link.py::SECRET`\n",
                encoding="utf-8",
            )

            report = currency.audit_repository(root)
            self.assertFalse(report.ok)
            self.assertEqual(
                report.missing_paths,
                (
                    "docs/atbd/README.md: non-canonical or escaping path (src/../../outside.py)",
                    "docs/atbd/README.md: non-canonical or escaping path (src/./inside.py)",
                    "docs/atbd/README.md: citation escapes repo (src/escape_link.py)",
                ),
            )
            self.assertEqual(currency.main(["--repo-root", str(root), "--audit"]), 1)

    def test_leading_dash_git_revisions_fail_closed(self) -> None:
        """Leading-dash base or head revisions raise CurrencyError before git invocation."""
        with self.assertRaisesRegex(currency.CurrencyError, "must not start with '-'"):
            currency.changed_paths_from_git(_REPO_ROOT, "--output=/tmp/x", "HEAD")
        with self.assertRaisesRegex(currency.CurrencyError, "must not start with '-'"):
            currency.changed_paths_from_git(_REPO_ROOT, "HEAD", "-n")
        self.assertEqual(
            currency.main(["--repo-root", str(_REPO_ROOT), "--base=--bad-flag"]),
            2,
        )
        self.assertEqual(
            currency.main(["--repo-root", str(_REPO_ROOT), "--base", "HEAD", "--head=-bad"]),
            2,
        )

    def test_git_base_mode_end_to_end(self) -> None:
        """--base compares git commits and enforces the path-triggered rule."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"], cwd=root, check=True
            )
            subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=root, check=True)

            (root / "docs" / "atbd").mkdir(parents=True)
            (root / "src" / "terraroute").mkdir(parents=True)
            (root / "tests").mkdir(parents=True)
            (root / "docs" / "atbd" / "README.md").write_text("# Base ATBD\n", encoding="utf-8")
            algo = root / "src" / "terraroute" / "algo.py"
            algo.write_text("def score() -> float:\n    return 0.0\n", encoding="utf-8")
            tst = root / "tests" / "test_algo.py"
            tst.write_text("def test_score() -> None:\n    assert True\n", encoding="utf-8")

            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=root, check=True)
            base_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()

            tst.write_text("def test_score() -> None:\n    assert 1 == 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "test-only"], cwd=root, check=True)
            self.assertEqual(
                currency.main(["--repo-root", str(root), "--base", base_sha]),
                0,
            )

            algo.write_text("def score() -> float:\n    return 1.0\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "algo-without-atbd"], cwd=root, check=True)
            self.assertEqual(
                currency.main(["--repo-root", str(root), "--base", base_sha]),
                1,
            )

            (root / "docs" / "atbd" / "README.md").write_text(
                "# Updated ATBD\nSee `src/terraroute/algo.py::score`.\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "algo-with-atbd"], cwd=root, check=True)
            self.assertEqual(
                currency.main(["--repo-root", str(root), "--audit", "--base", base_sha]),
                0,
            )


if __name__ == "__main__":
    unittest.main()
