"""Path-triggered ATBD currency and citation audit for TerraRoute.

Modes:
1. ``--audit`` (default when neither ``--base`` nor ``--paths-file`` is supplied):
   Verifies that every repository path (``src/...``, ``tests/...``, ``docs/...``,
   ``data/...``, ``scripts/...``, ``notes/...``, ``experiments/...``,
   ``notebooks/...``, ``pixi.toml``, ``pyproject.toml``, ``README.md``,
   ``AGENTS.md``) and every ``<path>.py::<Symbol>`` Python symbol cited in
   ``docs/atbd/**/*.md`` exists on disk in the repository. Uses ``ast`` parsing
   rather than runtime imports so optional compiled engines are never required.
2. ``--base <git-ref>`` (optional ``--head <git-ref>``) or ``--paths-file <file>``:
   Requires a ``docs/atbd/**/*.md`` update only when governed package Python
   files under ``src/terraroute/**/*.py`` (including ``src/terraroute/test_open.py``)
   change in the diff. Non-package edits (``tests/**``, ``scripts/**``,
   notebooks, lockfiles, and general docs) pass without forcing ATBD churn.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ATBD_DIR = "docs/atbd"
GOVERNED_PREFIXES = ("src/terraroute/",)
EXCLUDED_GOVERNED_PREFIXES = (
    "tests/",
    "notebooks/",
)
CITED_ROOTS = (
    "src/",
    "tests/",
    "docs/",
    "data/",
    "scripts/",
    "notes/",
    "experiments/",
    "notebooks/",
)
CITED_TOP_FILES = (
    "pixi.toml",
    "pyproject.toml",
    "README.md",
    "AGENTS.md",
)

_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)\s]+)\)")
_TRAILING_PUNCT = ".,;:)"


class CurrencyError(RuntimeError):
    """Raised when the currency check cannot trust its input."""


@dataclass(frozen=True)
class AuditReport:
    markdown_files: tuple[str, ...]
    checked_paths: tuple[str, ...]
    checked_symbols: tuple[str, ...]
    missing_paths: tuple[str, ...]
    missing_symbols: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return bool(self.markdown_files) and not self.missing_paths and not self.missing_symbols


@dataclass(frozen=True)
class CurrencyVerdict:
    changed_paths: tuple[str, ...]
    governed_triggers: tuple[str, ...]
    atbd_updates: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.governed_triggers or bool(self.atbd_updates)


def normalize_rel_path(raw_path: str) -> str:
    """Validate and return a canonical repository-relative POSIX path."""
    if not raw_path:
        raise CurrencyError("empty path in input")
    if any(ch in raw_path for ch in ("\x00", "\n", "\r", "\\")):
        raise CurrencyError(f"unsafe or non-POSIX path: {raw_path!r}")
    stripped = raw_path.rstrip("/")
    if not stripped:
        raise CurrencyError(f"invalid root path: {raw_path!r}")
    path = PurePosixPath(stripped)
    if path.is_absolute() or raw_path.startswith("./"):
        raise CurrencyError(f"path is not repository-relative: {raw_path!r}")
    if any(part in ("", ".", "..") for part in path.parts) or str(path) != stripped:
        raise CurrencyError(f"non-canonical repository path: {raw_path!r}")
    return stripped


def is_governed_algorithm_path(path: str) -> bool:
    """Return True only for governed TerraRoute Python package modules."""
    canonical = normalize_rel_path(path)
    if not canonical.endswith(".py"):
        return False
    if not canonical.startswith(GOVERNED_PREFIXES):
        return False
    if canonical.startswith(EXCLUDED_GOVERNED_PREFIXES):
        return False
    parts = PurePosixPath(canonical).parts
    return "tests" not in parts


def is_atbd_doc_path(path: str, *, atbd_dir: str = ATBD_DIR) -> bool:
    """Return True when ``path`` is a Markdown document under ``docs/atbd/``."""
    canonical = normalize_rel_path(path)
    base_dir = PurePosixPath(normalize_rel_path(atbd_dir))
    posix = PurePosixPath(canonical)
    return posix.suffix == ".md" and base_dir in posix.parents


def evaluate_changed_paths(
    changed_paths: Sequence[str],
    *,
    exists: Callable[[str], bool],
    atbd_dir: str = ATBD_DIR,
) -> CurrencyVerdict:
    """Evaluate whether governed algorithm edits are paired with an ATBD edit."""
    normalized = tuple(dict.fromkeys(normalize_rel_path(p) for p in changed_paths))
    triggers = tuple(p for p in normalized if is_governed_algorithm_path(p))
    updates = tuple(p for p in normalized if is_atbd_doc_path(p, atbd_dir=atbd_dir) and exists(p))
    return CurrencyVerdict(
        changed_paths=normalized,
        governed_triggers=triggers,
        atbd_updates=updates,
    )


def _collect_top_level_names(nodes: Sequence[ast.stmt]) -> dict[str, ast.AST]:
    found: dict[str, ast.AST] = {}
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found[target.id] = node
                elif isinstance(target, ast.Tuple):
                    for elt in target.elts:
                        if isinstance(elt, ast.Name):
                            found[elt.id] = node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found[node.target.id] = node
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound = alias.asname or alias.name
                if bound != "*":
                    found[bound] = node
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                found[bound] = node
    return found


def python_symbol_exists(py_file: Path, symbol_expr: str) -> bool:
    """Verify via AST that ``symbol_expr`` (``Name`` or ``Class.member``) exists."""
    if not py_file.is_file():
        return False
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    top = _collect_top_level_names(tree.body)
    parts = symbol_expr.split(".")
    if not parts or any(not part.isidentifier() for part in parts):
        return False
    first = top.get(parts[0])
    if first is None:
        return False
    if len(parts) == 1:
        return True
    if len(parts) == 2 and isinstance(first, ast.ClassDef):
        members = _collect_top_level_names(first.body)
        return parts[1] in members
    return False


def _extract_token_citations(token: str) -> tuple[str | None, str | None]:
    cleaned = token.strip().rstrip(_TRAILING_PUNCT)
    if not cleaned or " " in cleaned or "*" in cleaned or "<" in cleaned or ">" in cleaned:
        return None, None
    symbol: str | None = None
    path_part = cleaned
    if "::" in cleaned:
        path_part, symbol = cleaned.split("::", 1)
        symbol = symbol.rstrip("()")
    elif ":" in cleaned:
        candidate, suffix = cleaned.split(":", 1)
        if suffix.replace("-", "").isdigit():
            path_part = candidate
    if not (path_part.startswith(CITED_ROOTS) or path_part in CITED_TOP_FILES):
        return None, None
    normalized = path_part.rstrip("/")
    return normalized, symbol


def audit_repository(repo_root: Path, *, atbd_dir: str = ATBD_DIR) -> AuditReport:
    """Audit all ``docs/atbd/**/*.md`` files for broken paths or missing Python symbols."""
    root = repo_root.resolve()
    doc_dir = root / normalize_rel_path(atbd_dir)
    md_files = (
        sorted(p for p in doc_dir.rglob("*.md") if p.is_file()) if doc_dir.is_dir() else []
    )
    rel_md = tuple(str(p.relative_to(root).as_posix()) for p in md_files)

    checked_paths: list[str] = []
    checked_symbols: list[str] = []
    missing_paths: list[str] = []
    missing_symbols: list[str] = []

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        md_rel = md_path.relative_to(root).as_posix()

        for raw_target in _MD_LINK_RE.findall(text):
            target = raw_target.split("#", 1)[0].strip()
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (md_path.parent / target).resolve()
            try:
                rel_target = resolved.relative_to(root).as_posix()
            except ValueError:
                missing_paths.append(f"{md_rel}: link escapes repo ({target})")
                continue
            if rel_target not in checked_paths:
                checked_paths.append(rel_target)
            if not resolved.exists():
                missing_paths.append(f"{md_rel}: {rel_target}")

        for code_span in _INLINE_CODE_RE.findall(text):
            cited_path, symbol = _extract_token_citations(code_span)
            if cited_path is None:
                continue
            try:
                canonical_cited = normalize_rel_path(cited_path)
            except CurrencyError:
                missing_paths.append(f"{md_rel}: non-canonical or escaping path ({cited_path})")
                continue
            disk_path = (root / canonical_cited).resolve()
            try:
                disk_path.relative_to(root)
            except ValueError:
                missing_paths.append(f"{md_rel}: citation escapes repo ({canonical_cited})")
                continue
            if canonical_cited not in checked_paths:
                checked_paths.append(canonical_cited)
            if not disk_path.exists():
                missing_paths.append(f"{md_rel}: {canonical_cited}")
                continue
            if symbol is not None:
                citation_key = f"{canonical_cited}::{symbol}"
                if citation_key not in checked_symbols:
                    checked_symbols.append(citation_key)
                if not canonical_cited.endswith(".py") or not python_symbol_exists(
                    disk_path, symbol
                ):
                    missing_symbols.append(f"{md_rel}: {citation_key}")

    return AuditReport(
        markdown_files=rel_md,
        checked_paths=tuple(checked_paths),
        checked_symbols=tuple(checked_symbols),
        missing_paths=tuple(dict.fromkeys(missing_paths)),
        missing_symbols=tuple(dict.fromkeys(missing_symbols)),
    )


def changed_paths_from_git(repo_root: Path, base: str, head: str) -> tuple[str, ...]:
    """Return changed repository-relative paths between ``base`` and ``head``."""
    for label, rev in (("base", base), ("head", head)):
        if not rev:
            raise CurrencyError(f"git {label} revision is empty")
        if rev.startswith("-"):
            raise CurrencyError(f"git {label} revision must not start with '-': {rev!r}")
        probe = subprocess.run(
            ["git", "cat-file", "-e", "--end-of-options", f"{rev}^{{commit}}"],
            cwd=repo_root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            detail = probe.stderr.strip() or "unknown revision"
            raise CurrencyError(f"cannot resolve {label} {rev!r}: {detail}")

    diff = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "--no-renames",
            "--diff-filter=ACDMRTUXB",
            "-z",
            "--end-of-options",
            base,
            head,
            "--",
        ],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if diff.returncode != 0:
        detail = os.fsdecode(diff.stderr).strip() or "git diff failed"
        raise CurrencyError(f"cannot read git diff: {detail}")
    entries = [os.fsdecode(item) for item in diff.stdout.split(b"\x00") if item]
    return tuple(normalize_rel_path(item) for item in entries)


def _read_paths_file(paths_file: Path) -> tuple[str, ...]:
    lines = paths_file.read_text(encoding="utf-8").splitlines()
    return tuple(normalize_rel_path(line.strip()) for line in lines if line.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Audit cited paths and Python symbols in docs/atbd/**/*.md (default mode).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base", help="Base Git revision for path-triggered currency check.")
    mode.add_argument(
        "--paths-file",
        type=Path,
        help="Newline-delimited changed-paths fixture file.",
    )
    parser.add_argument("--head", default="HEAD", help="Head Git revision when --base is set.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    run_audit = args.audit or (args.base is None and args.paths_file is None)

    try:
        if run_audit:
            report = audit_repository(repo_root)
            if not report.markdown_files:
                print(f"ATBD audit: FAIL (no markdown files under {ATBD_DIR}/)", file=sys.stderr)
                return 1
            if not report.ok:
                print("ATBD audit: FAIL", file=sys.stderr)
                for item in report.missing_paths:
                    print(f"  missing path: {item}", file=sys.stderr)
                for item in report.missing_symbols:
                    print(f"  missing symbol: {item}", file=sys.stderr)
                return 1
            print(
                f"ATBD audit: PASS ({len(report.markdown_files)} doc(s), "
                f"{len(report.checked_paths)} path(s), "
                f"{len(report.checked_symbols)} symbol(s) verified)"
            )

        if args.base is not None or args.paths_file is not None:
            changed = (
                changed_paths_from_git(repo_root, args.base, args.head)
                if args.base is not None
                else _read_paths_file(args.paths_file)
            )
            verdict = evaluate_changed_paths(
                changed,
                exists=lambda rel: (repo_root / rel).is_file(),
            )
            if not verdict.ok:
                print(
                    "ATBD currency: FAIL "
                    "(governed algorithm paths changed without docs/atbd/**/*.md)",
                    file=sys.stderr,
                )
                for trigger in verdict.governed_triggers:
                    print(f"  triggered by: {trigger}", file=sys.stderr)
                return 1
            if verdict.governed_triggers:
                print(
                    "ATBD currency: PASS "
                    f"(triggered by {len(verdict.governed_triggers)} path(s); "
                    f"satisfied by {', '.join(verdict.atbd_updates)})"
                )
            else:
                print("ATBD currency: PASS (no governed TerraRoute algorithm files changed)")
    except CurrencyError as err:
        print(f"ATBD currency error: {err}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
