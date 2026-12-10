"""Sweep-export data contract: the schema TerraRoute reads and writes.

Re-exports the small public surface of :mod:`terraroute.data.contract`
(the reader, writer, and error type) that the rest of the package and its
CLI entry points use to load and validate a sweep export.

Rubric element: Infrastructure.

AI-tool use (course disclosure): Under author direction (Marston Ward and Dennis
Johnson), AI coding assistants (Claude via Claude Code, Gemini, GitHub Copilot,
and Codex) assisted with contract scaffolding and validation tests; the authors
reviewed and verified all schemas and invariants.
"""

from terraroute.data.contract import (
    ContractError,
    SweepExportReader,
    SweepManifest,
)

__all__ = [
    "ContractError",
    "SweepExportReader",
    "SweepManifest",
]
