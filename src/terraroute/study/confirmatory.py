"""Phase 5: the one confirmatory run's frame (standing rules 1 to 4).

``python -m terraroute.study.confirmatory PREREGISTRATION OUT --confirmatory SHA --rows ROOT
--rows-from gs://.../estates`` runs these steps in this order and refuses to go on when one fails.
The run takes no single window: it covers every export of the preregistration's
``held_out_draw``.

1. Verify the dated clarification notes of Nov 23, 2026 and Nov 29, 2026 against
   ``CLARIFICATIONS_SHA256`` and ``AVAILABILITY_SHA256``; the Nov 29 note names the one export
   the run leaves out (:func:`available_exports`: 45 exports, 180 sums).
   Load the frozen preregistration, verified against its hash and against the
   repository (``preregistration.load_frozen`` and ``cross_check``), and the held-out
   chain (``holdout.load_frozen``). Refuse a ``--confirmatory`` hash other than the frozen
   document's.
2. Refuse an ``OUT`` other than ``$OUT_DIR/confirmatory`` (``OUT_DIR`` set) or the
   ``confirmatory`` directory beside the preregistration's (it is not). Refuse anything in
   the directory beside the preregistration other than ``_KEPT``, and anything in ``OUT``.
   Refuse a commit that is unknown or dirty, since the record names it. Refuse unless
   ``--sums`` holds exactly the keys of :func:`sums_lines` in its format, and unless the
   staging target ``--rows`` is acceptable (:func:`check_rows_target`).
3. ``fix_score_models`` (seam c, ``confirmatory_inputs``): read and pin the Phase 4 record
   beside the preregistration's folder, and load the score models the preflight fitted and
   saved into ``$OUT_DIR/fixed-models/``, checking their file hashes, their validation
   predictions and the record's ``models_fixed``. The run never refits. Every model fit and
   every hash check happens before the marker. Then write the run-once marker with a
   create-only precondition. Nothing held-out has been read yet, so a second run exits
   non-zero from here on.
4. ``stage_confirmatory_rows``: ``gcloud storage cp -r`` of ``--rows-from`` into ``--rows``,
   only after the marker (a failed copy is a refusal after the marker: the run is spent).
   Its bytes and wall seconds are measured and recorded as ``staging``; nothing is decided
   from them.
5. For each of the registered windows the draw admits, and once for Tier A (``window=None``),
   bind a :class:`ConfirmatoryGuard` (``for_window``, Tier A unbound) and call
   ``load_confirmatory_rows`` (draft 2.3, steps 1 to 8). Every read goes through that guard.
   Pool per estate in ``scores.per_estate`` order, with a per-row stratum label
   (``<product>/<span>`` or ``tier-a/design-<d>``). Refuse a ``(config_id, method)`` pair
   repeated across an estate's exports and an estate with no rows (clarification C:17).
6. ``prepare_confirmatory_inputs`` (seam c), ``compute_confirmatory_statistics`` (seam a),
   then the record, written once with its hash. The record's ``inputs`` hold the Phase 4
   record's sha256 as ``phase4_record_sha256``.

``--print-sums PREREGISTRATION --rows ROOT`` is the writer of ``SHA256SUMS``: it verifies the
preregistration, hashes bytes only (:func:`export_digests`, the helper the loader uses),
parses no row, refuses a missing or extra export, prints the sums to stdout and writes
nothing.

``--preflight`` runs the refusals of steps 1 and 2 that read no held-out row, including the
check of the clarification note's hash and of ``--sums`` before any marker, and checks the
saved H1 models (J9 (c)): every pinned file hashes to its pin, and each model predicts the
development validation rows to its pinned prediction hash. It then runs ``fix_score_models``
with ``save=True`` (J9 (a)): it reads the Phase 4 record, refits the score models on the
development train rows, checks them against the record, and writes them, with ``pins.json``,
into ``fixed-models/`` beside ``OUT`` (``$OUT_DIR/fixed-models/``), each file created once.
Those files are all the preflight writes. ``vertex/run_job.sh`` runs it before the marker
object is created, so a failed check leaves no marker. It accepts ``--rows`` and
``--rows-from`` and opens neither, calls no ``gcloud``, builds no :class:`ConfirmatoryGuard`,
never calls ``load_confirmatory_rows``, and reads no calibration or test row.

``--rehearse --window NAME`` runs one development window's validation rows, through a plain
``HoldoutGuard`` that refuses held-out windows. It fits and saves the score models into
``fixed-models/`` of its own rehearsal directory, and accepts a rehearsal Phase 4 record. It
writes under a ``rehearsal`` directory of another name, never writes the marker, never stages
and never counts as the run.

Three seams are named in the plan, and all three are built:

* (a) ``compute_confirmatory_statistics`` (H1 to H3, Holm, H4 recorded and not tested): built,
  in ``confirmatory_statistics``, from the frozen preregistration and the dated clarification
  note of Nov 23, 2026. It reads one :class:`EstateInputs` per estate.
* (b) ``load_confirmatory_rows``: built (issue #136), with the staging and the sums above.
  The layout and the sums format are recorded in ``notes/clarifications-2026-11-25.md``.
* (c) ``fix_score_models`` and ``prepare_confirmatory_inputs``, built in
  ``confirmatory_inputs`` (issue #154): the first reads and pins the Phase 4 record and fixes the
  score models before any marker; the second makes the routing, quantiles, predictions and
  spreads of the rows from them.

While a seam is unbuilt (a name remains in ``UNBUILT_SEAMS``, now empty), ``--preflight`` and
the real run refuse first, before anything is read and before any marker is written. They also
refuse, before any marker, when the clarification note or its ``.sha256`` is missing or does
not match ``CLARIFICATIONS_SHA256``. So ``vertex/run_job.sh`` exits non-zero before it creates
the bucket marker and the study's one run is not spent with no result. The marker a run
writes stays, which is what it is for.

Rubric element: Model Optimization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from terraroute.data.contract import SweepManifest
from terraroute.data.products.windows import proposed_windows
from terraroute.study import confirmatory_inputs, confirmatory_statistics
from terraroute.study.baselines import saved
from terraroute.study.baselines.physics_rule import pool_frames
from terraroute.study.calibration.run import estate_exports
from terraroute.study.confirmatory_inputs import FixedModels, InputsRefused
from terraroute.study.confirmatory_statistics import EstateInputs
from terraroute.study.features.frame import LadderFrame, load_ladder_frame
from terraroute.study.holdout import (
    ConfirmatoryGuard,
    HeldOutDataError,
    HoldoutGuard,
    HoldoutManifest,
)
from terraroute.study.holdout import load_frozen as load_frozen_holdout
from terraroute.study.preregistration import Preregistration, cross_check, load_frozen

SCHEMA = "terraroute-confirmatory-record/1"
RECORD_NAME = "confirmatory-record.json"
MARKER_NAME = "RUN-STARTED.json"
REHEARSAL_PREFIX = "rehearsal-"
STAMP = "confirmatory run, held-out rows"
REHEARSAL_STAMP = "rehearsal, validation rows"
OUT_NAME = "confirmatory"
REHEARSAL_OUT_NAME = "confirmatory-rehearsal"
CENTRAL = ZoneInfo("America/Chicago")
# A seam that is not built is named here, and while any name remains the confirmatory run
# refuses before its marker. Every seam is built.
UNBUILT_SEAMS: tuple[str, ...] = ()
# The dated clarification note (PR #144) binds the computation of H1 to H3.
CLARIFICATIONS_NAME = "clarifications-2026-11-23.md"
CLARIFICATIONS_SHA256 = "c916f5b92c5714099220eb2e0701e15802a4415fb710cb1d59fdf62cdb3880bd"
# The dated availability note (Nov 29, 2026, #177) names the one held-out export that is empty.
AVAILABILITY_NAME = "clarifications-2026-11-29.md"
AVAILABILITY_SHA256 = "a7dad37767025fcdd66d1619bf2f7fb06ad51aa883ecfb0fdb5249205dc1a692"
_UNAVAILABLE_LINE = re.compile(r"^Unavailable export: `(.+)`$", re.MULTILINE)
# What the folder beside the preregistration may hold before the run (ruling 3 of #136).
_KEPT = ("README.md", "SHA256SUMS", "manifests")
SUMS_NAME = "SHA256SUMS"
DEFAULT_SUMS = Path("data/confirmatory") / SUMS_NAME
STAGING_ROOT = Path("/tmp")  # the job's scratch disk; held-out rows are staged under it only
_EXPORT_FILES = ("manifest.json", "event_index.json", "labels.arrow")
_EXPORT_ENTRIES = (*_EXPORT_FILES, "pairs")
_SUMS_LINE = re.compile(r"([0-9a-f]{64})  (\S.*)")


class RunRefused(RuntimeError):
    """Raised when the confirmatory run, or its rehearsal, may not start or go on."""


def compute_confirmatory_statistics(
    preregistration: Preregistration, rows: Mapping[str, EstateInputs]
) -> dict:
    """Seam (a): the statistics of H1 to H3, Holm over them, and H4 recorded and not tested.

    ``rows`` is the per-estate input ``prepare_confirmatory_inputs`` returns. The computation is
    ``confirmatory_statistics.statistics``. It reads the frozen fields ``alpha``,
    ``analysis.bootstrap_resamples``, ``analysis.bootstrap_seed``, ``analysis.bootstrap_unit``,
    ``analysis.order``, ``confirmatory_tests``, ``coverage_levels``, ``decision.cost_order``,
    ``hypotheses[0..2].comparison``, ``ladder.baselines``, ``metrics``, ``scores.per_estate`` and
    ``tolerances``, and it is bound by the dated clarification note of Nov 23, 2026
    (``clarifications-2026-11-23.md``): one bootstrap generator for all estates, the signed
    reading of the locally weighted score for H2 on MRMS, and H1 on complete configs only.
    """
    return confirmatory_statistics.statistics(preregistration, rows)


def fix_score_models(
    preregistration: Preregistration,
    *,
    exports,
    estates,
    preregistration_dir,
    guard: HoldoutGuard,
    models,
    save: bool,
    rehearse: bool = False,
    require_pairs: bool = True,
) -> FixedModels:
    """Seam (c), first half: the Phase 4 record and the score models, fixed before the marker.

    ``exports`` is the development exports root and ``estates`` the ``data/estates`` folder. The
    Phase 4 record is read from ``data/calibration/`` beside ``preregistration_dir``. With
    ``save`` the score models are refitted, checked against the record and written into
    ``models``; without it they are only loaded from ``models`` and checked, and nothing is
    fitted. See :mod:`terraroute.study.confirmatory_inputs`.
    """
    try:
        return confirmatory_inputs.fix_score_models(
            preregistration,
            exports=exports,
            estates=estates,
            preregistration_dir=preregistration_dir,
            guard=guard,
            models=models,
            save=save,
            rehearse=rehearse,
            require_pairs=require_pairs,
        )
    except InputsRefused as refusal:
        raise RunRefused(f"{refusal}; no marker was written") from refusal


def prepare_confirmatory_inputs(
    preregistration: Preregistration,
    rows: Mapping[str, EstateRows],
    fixed: FixedModels,
    *,
    models_dir: str | Path = "data/models",
) -> Mapping[str, EstateInputs]:
    """Seam (c), second half: the per-estate statistics input, from the fixed models.

    Routing (the saved H1 models, expected error, the bilinear baseline), quantiles,
    predictions and spreads of ``rows``, one :class:`EstateInputs` per estate of the
    preregistration. See :mod:`terraroute.study.confirmatory_inputs`.
    """
    try:
        return confirmatory_inputs.prepare_confirmatory_inputs(
            preregistration, rows, fixed, models_dir=models_dir
        )
    except InputsRefused as refusal:
        raise RunRefused(str(refusal)) from refusal


# --- the layout, the sums and the loader (seam b) ----------------------------------------


@dataclass(frozen=True)
class Export:
    """One export the draw requires: where it lies under ROOT and what it holds."""

    estate: str  # "mrms", "imerg" or "tier-a"
    rel: str  # "mrms/<start>_<end>/<window>", "imerg/<start>_<end>/<window>", "tier-a/design-<d>"
    window: str | None = None
    span: tuple[date, date] | None = None
    design: int | None = None

    @property
    def stratum(self) -> str:
        """The descriptive label of its rows: ``<product>/<span>`` or ``tier-a/design-<d>``."""
        return self.rel if self.window is None else self.rel.rsplit("/", 1)[0]

    def keys(self) -> list[str]:
        return [f"{self.rel}/{name}" for name in (*_EXPORT_FILES, "pairs/")]


def _span_folder(start: date, end: date) -> str:
    return f"{start.isoformat()}_{end.isoformat()}"


def expected_exports(document: Preregistration, manifest: HoldoutManifest) -> list[Export]:
    """The exports the document's ``held_out_draw`` requires, never read from the disk."""
    draw = document.held_out_draw
    registered = list(proposed_windows())
    held_out = {region.region for region in manifest.regions}
    exports: list[Export] = []
    for span in draw.mrms_spans:
        names = registered if span.regions == "all" else [n for n in registered if n in held_out]
        folder = f"mrms/{_span_folder(span.start, span.end)}"
        exports += [
            Export("mrms", f"{folder}/{name}", name, (span.start, span.end)) for name in names
        ]
    folder = f"imerg/{_span_folder(draw.imerg_span.start, draw.imerg_span.end)}"
    exports += [
        Export("imerg", f"{folder}/{name}", name, (draw.imerg_span.start, draw.imerg_span.end))
        for name in registered
        if name in held_out
    ]
    exports += [
        Export("tier-a", f"tier-a/design-{d}", design=d)
        for d in range(len(draw.tier_a_parameter_designs))
    ]
    return exports


def _verified_note(preregistration_dir: Path, name: str, pin: str) -> str:
    """The text of a dated note after its hash file and its bytes match ``pin``."""
    note = preregistration_dir / name
    sidecar = note.with_name(note.name + ".sha256")
    if not note.is_file():
        raise HeldOutDataError(f"the clarification note {note} is missing")
    if not sidecar.is_file():
        raise HeldOutDataError(f"the clarification note's hash file {sidecar} is missing")
    try:
        listed = sidecar.read_text(encoding="utf-8").split()
        content = note.read_bytes()
        text = content.decode("utf-8")
    except (OSError, UnicodeDecodeError) as refusal:
        raise HeldOutDataError(f"{note} or {sidecar} does not read: {refusal}") from refusal
    if listed != [pin, name]:
        raise HeldOutDataError(f"{sidecar} does not name {pin}")
    if hashlib.sha256(content).hexdigest() != pin:
        raise HeldOutDataError(f"{note} does not hash to {pin}")
    return text


def unavailable_exports(preregistration_dir: str | Path) -> frozenset[str]:
    """The export the Nov 29 note leaves out: exactly one ``Unavailable export: `...``` line."""
    text = _verified_note(Path(preregistration_dir), AVAILABILITY_NAME, AVAILABILITY_SHA256)
    lines = _UNAVAILABLE_LINE.findall(text)
    if len(lines) != 1:
        raise HeldOutDataError(
            f"{AVAILABILITY_NAME} must name exactly one unavailable export, not {len(lines)}"
        )
    return frozenset(lines)


def available_exports(
    document: Preregistration, manifest: HoldoutManifest, preregistration_dir: str | Path
) -> list[Export]:
    """The exports the run reads: the draw's, less the one the Nov 29 note names."""
    exports = expected_exports(document, manifest)
    (left_out,) = unavailable_exports(preregistration_dir)
    if left_out not in {e.rel for e in exports}:
        raise HeldOutDataError(f"{left_out} is not an export of the draw, so it cannot be left out")
    return [e for e in exports if e.rel != left_out]


def _check_layout(root: Path, exports: Sequence[Export]) -> None:
    """Exactly the expected folders under ``root``, and in each export exactly its four entries."""
    if not root.is_dir():
        raise HeldOutDataError(f"the rows folder {root} is not a directory")
    children: dict[str, set[str]] = {}
    for export in exports:
        parts = export.rel.split("/")
        for i in range(len(parts)):
            children.setdefault("/".join(parts[:i]), set()).add(parts[i])
    for parent, names in sorted(children.items()):
        directory = root / parent if parent else root
        if not directory.is_dir():
            raise HeldOutDataError(f"the folder {parent or '.'} is missing from {root}")
        found = {entry.name for entry in directory.iterdir()}
        if found != names:
            raise HeldOutDataError(
                f"the folder {parent or '.'} of {root} must hold exactly {sorted(names)}: "
                f"missing {sorted(names - found)}, extra {sorted(found - names)}"
            )
    for export in exports:
        directory = root / export.rel
        found = {entry.name for entry in directory.iterdir()}
        if found != set(_EXPORT_ENTRIES):
            raise HeldOutDataError(
                f"the export {export.rel} must hold exactly {sorted(_EXPORT_ENTRIES)}: "
                f"missing {sorted(set(_EXPORT_ENTRIES) - found)}, "
                f"extra {sorted(found - set(_EXPORT_ENTRIES))}"
            )


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def export_digests(export: Path) -> dict[str, str]:
    """The four digests of one export, by key: ``manifest.json``, ``event_index.json``,
    ``labels.arrow`` and ``pairs/``. Bytes only; no row is parsed.

    The ``pairs/`` digest is the sha256 of the lines ``<sha256>  <name>\\n`` over every file of
    ``pairs/``, names sorted bytewise. An entry of ``pairs/`` that is not a ``.nc`` file is
    refused. The writer (``--print-sums``) and the loader both use this helper.
    """
    digests = {name: _digest(export / name) for name in _EXPORT_FILES}
    pairs = export / "pairs"
    if not pairs.is_dir():
        raise HeldOutDataError(f"{export} has no pairs/ folder")
    lines = []
    for name in sorted(entry.name for entry in pairs.iterdir()):
        if not name.endswith(".nc") or not (pairs / name).is_file():
            raise HeldOutDataError(f"pairs/{name} in {export} is not a .nc file")
        lines.append(f"{_digest(pairs / name)}  {name}\n")
    digests["pairs/"] = hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()
    return digests


def sums_lines(root: Path, exports: Sequence[Export]) -> list[str]:
    """The lines of ``SHA256SUMS``, sorted bytewise by key: four per export."""
    _check_layout(root, exports)
    found: dict[str, str] = {}
    for export in exports:
        for name, digest in export_digests(root / export.rel).items():
            found[f"{export.rel}/{name}"] = digest
    return [f"{found[key]}  {key}" for key in sorted(found)]


def read_sums(path: Path, exports: Sequence[Export]) -> dict[str, str]:
    """The sums file as ``{key: digest}``, refused unless it holds exactly the keys of
    ``exports`` as LF lines ``<64 lowercase hex><two spaces><key>``, sorted bytewise by key."""
    try:
        raw = Path(path).read_bytes()
    except OSError as refusal:
        raise HeldOutDataError(f"the sums file {path} does not read: {refusal}") from refusal
    if b"\r" in raw:
        raise HeldOutDataError(f"{path} has a carriage return; its lines end in LF only")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as refusal:
        raise HeldOutDataError(f"{path} is not UTF-8") from refusal
    if not text.endswith("\n"):
        raise HeldOutDataError(f"{path} does not end in a newline")
    sums: dict[str, str] = {}
    order: list[str] = []
    for number, line in enumerate(text[:-1].split("\n"), start=1):
        match = _SUMS_LINE.fullmatch(line)
        if match is None:
            raise HeldOutDataError(f"{path} line {number} is not '<sha256>  <key>'")
        digest, key = match.groups()
        if key in sums:
            raise HeldOutDataError(f"{path} lists {key} twice")
        sums[key] = digest
        order.append(key)
    expected = {key for export in exports for key in export.keys()}
    if set(sums) != expected:
        raise HeldOutDataError(
            f"{path} must hold exactly the {len(expected)} keys of the draw, not {len(sums)}: "
            f"missing {sorted(expected - set(sums))[:3]}, extra {sorted(set(sums) - expected)[:3]}"
        )
    if order != sorted(order):
        raise HeldOutDataError(f"{path} is not sorted bytewise by key")
    return sums


def print_sums(
    preregistration_dir: str | Path,
    rows: str | Path,
    *,
    estates_dir: str | Path = "data/estates",
    holdout_dir: str | Path = "data/holdout",
) -> list[str]:
    """The lines of ``SHA256SUMS`` for the exports under ``rows``; writes nothing, runs no gcloud.

    Verifies the preregistration, refuses a missing or extra export, hashes bytes only.
    """
    document, manifest = _verified(Path(preregistration_dir), Path(estates_dir), Path(holdout_dir))
    try:
        return sums_lines(Path(rows), available_exports(document, manifest, preregistration_dir))
    except OSError as refusal:
        raise HeldOutDataError(f"the exports under {rows} do not read: {refusal}") from refusal


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as refusal:
        raise HeldOutDataError(f"{path} does not read as JSON: {refusal}") from refusal


def _day_start(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def _day_end(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=UTC)


def _check_tier_a(
    guard: ConfirmatoryGuard,
    export: Export,
    stamp_parameters: tuple[str, ...],
    seed: int,
    directory: Path,
    document: Preregistration,
) -> None:
    """The Tier A checks of one design: the stamp, the seed and every event's parameters."""
    draw = document.held_out_draw
    design = sorted(draw.tier_a_parameter_designs[export.design])
    if sorted(stamp_parameters) != design:
        raise HeldOutDataError(
            f"{export.rel}: the stamp names {sorted(stamp_parameters)}, the design is {design}"
        )
    if seed != draw.tier_a_seed + export.design:
        raise HeldOutDataError(
            f"{export.rel}: the seed is {seed}, not {draw.tier_a_seed + export.design}"
        )
    events = _read_json(directory / "event_index.json")
    if not isinstance(events, dict) or not events:
        raise HeldOutDataError(f"{export.rel}: event_index.json holds no events")
    names = [held.parameter for held in guard.manifest.tier_a_ranges]
    for config_id, entry in events.items():
        try:
            values = {name: float(entry[name]) for name in names}
        except (KeyError, TypeError, ValueError) as refusal:
            raise HeldOutDataError(
                f"{export.rel}: event {config_id} does not state the held-out parameters {names}"
            ) from refusal
        guard.check_tier_a(values)


def load_confirmatory_rows(
    guard: ConfirmatoryGuard,
    window,
    *,
    root: Path,
    sums: Path,
    preregistration: Preregistration,
    preregistration_dir: Path,
) -> LadderFrame:
    """The held-out rows of one window, or of Tier A when ``window`` is ``None``.

    Draft 2.3, steps 1 to 8, in order; every failure is a :class:`HeldOutDataError` and no
    partial rows are returned. The loader writes nothing and never writes the marker. The
    frame holds the ``("test",)`` rows of every export of the window pooled by ``pool_frames``;
    its ``keys`` carry a ``stratum`` column (``<product>/<span>`` or ``tier-a/design-<d>``).
    """
    # 1. The guard.
    if not isinstance(guard, ConfirmatoryGuard):
        raise HeldOutDataError("the held-out rows load only through a ConfirmatoryGuard")
    if guard.preregistration_sha256 != preregistration.sha256():
        raise HeldOutDataError("the guard is bound to another preregistration")
    # 2. The expected set, from the preregistration; the guard before any file opens.
    everything = available_exports(preregistration, guard.manifest, preregistration_dir)
    name = None if window is None else window.region
    wanted = [e for e in everything if e.window == name]
    if not wanted:
        raise HeldOutDataError(f"the draw has no export for {'Tier A' if name is None else name}")
    if window is not None:
        for export in wanted:
            guard.check_window(window)
            guard.check_time(export.estate, _day_start(export.span[0]), _day_end(export.span[1]))
    # 3. Exactly the expected exports exist.
    root = Path(root)
    _check_layout(root, everything)
    # 4. The four sums of each export, before any row is parsed.
    recorded = read_sums(sums, everything)
    for export in wanted:
        for entry, digest in export_digests(root / export.rel).items():
            if recorded[f"{export.rel}/{entry}"] != digest:
                raise HeldOutDataError(f"{export.rel}/{entry} does not match {sums}")
    # 5 and 6. The stamp, and for Tier A the design, the seed and each event's parameters.
    for export in wanted:
        directory = root / export.rel
        try:
            exported = SweepManifest.model_validate(_read_json(directory / "manifest.json"))
        except ValueError as refusal:
            raise HeldOutDataError(f"{export.rel}/manifest.json is not valid: {refusal}") from None
        if exported.confirmatory is None:
            raise HeldOutDataError(f"{export.rel} carries no confirmatory stamp")
        if exported.confirmatory.preregistration_sha256 != guard.preregistration_sha256:
            raise HeldOutDataError(f"{export.rel} is stamped with another preregistration")
        if export.design is not None:
            _check_tier_a(
                guard,
                export,
                exported.confirmatory.tier_a_held_out_parameters,
                exported.provenance.seed,
                directory,
                preregistration,
            )
        elif exported.confirmatory.tier_a_held_out_parameters:
            raise HeldOutDataError(f"{export.rel} is not Tier A but names held-out parameters")
    # 7. The rows belong to the window: every family starts with <product>-<region>-.
    for export in wanted:
        if export.window is None:
            continue
        events = _read_json(root / export.rel / "event_index.json")
        if not isinstance(events, dict) or not all(isinstance(e, dict) for e in events.values()):
            raise HeldOutDataError(f"{export.rel}: event_index.json is not a map of events")
        prefix = f"{export.estate}-{export.window}-"
        families = [entry.get("family") for entry in events.values()]
        if not families or not all(isinstance(f, str) and f.startswith(prefix) for f in families):
            raise HeldOutDataError(f"{export.rel} has a family that does not start with {prefix!r}")
    # 8. Only now are rows read.
    frames = []
    for export in wanted:
        frame = load_ladder_frame(root / export.rel, splits=("test",), require_pairs=True)
        if frame.splits != ("test",) or not (frame.keys["split"] == "test").all():
            raise HeldOutDataError(f"{export.rel} did not load as test rows only")
        keys = frame.keys.assign(stratum=export.stratum)
        frames.append(LadderFrame(keys, frame.inputs, frame.outcomes, frame.splits))
    try:
        return pool_frames(frames)
    except ValueError as refusal:
        where = "Tier A" if name is None else name
        raise HeldOutDataError(f"the exports of {where} are repeated: {refusal}") from refusal


# --- staging -----------------------------------------------------------------------------


def _gcloud(*args: str) -> subprocess.CompletedProcess:
    """Run ``gcloud`` with ``args``; every call of this module goes through here."""
    try:
        return subprocess.run(["gcloud", *args], capture_output=True, text=True)
    except OSError as error:
        raise RunRefused(f"gcloud could not be run: {error}") from error


def _inside(path: Path, folder: Path) -> bool:
    return path == folder or path.is_relative_to(folder)


def check_rows_target(
    source: str | None, rows: Path | None, out: Path | None, *, listing: bool = True
) -> None:
    """The refusals of staging that need no copy. ``listing=False`` looks at paths only, so
    that the preflight opens neither the source nor the target."""
    if rows is None or source is None:
        raise RunRefused("the run needs --rows and --rows-from")
    if not source.startswith("gs://"):
        raise RunRefused(f"--rows-from must start with gs://, not {source!r}")
    target = Path(os.path.abspath(rows))
    scratch = os.environ.get("OUT_DIR")
    if scratch and _inside(target, Path(os.path.abspath(scratch))):
        raise RunRefused(f"--rows {rows} lies inside $OUT_DIR; held-out rows never reach runs/")
    if out is not None and _inside(target, Path(os.path.abspath(out))):
        raise RunRefused(f"--rows {rows} lies inside OUT; held-out rows never reach runs/")
    if scratch and not _inside(target, STAGING_ROOT):
        raise RunRefused(f"--rows {rows} is not under {STAGING_ROOT} in the job")
    if listing and target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise RunRefused(f"--rows {rows} exists and is not empty")


def _tree_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def stage_confirmatory_rows(source: str, rows: Path, *, out: Path | None = None) -> dict:
    """Copy the confirmatory estates into ``rows`` with ``gcloud storage cp -r``.

    ``source`` is a ``gs://.../estates`` prefix; ``rows`` then holds ``mrms/``, ``imerg/`` and
    ``tier-a/`` directly. It refuses before any copy (see :func:`check_rows_target`), and a
    failed copy is a refusal: the run is spent. Returns the bytes under ``rows`` and the copy's
    wall time in seconds, measured and not decided from.
    """
    rows = Path(rows)
    check_rows_target(source, rows, out)
    rows.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    done = _gcloud("storage", "cp", "-r", source.rstrip("/") + "/*", str(rows))
    seconds = time.monotonic() - began
    if done.returncode != 0:
        raise RunRefused(f"the copy of {source} failed after the marker: {done.stderr.strip()}")
    return {"bytes": _tree_bytes(rows), "seconds": round(seconds, 3)}


@dataclass(frozen=True)
class EstateRows:
    """One estate's pooled confirmatory rows, one stratum label per row, and the pair file of
    each config (read only for expected-error routing and the saved rung 4 model)."""

    rows: LadderFrame
    stratum: pd.Series
    fields: Mapping[str, Path] = field(default_factory=dict)


def _pair_files(root: Path, exports: Sequence[Export]) -> dict[str, dict[str, Path]]:
    """The pair file of each config under ``root``, by estate: ``<export>/pairs/<config>.nc``."""
    found: dict[str, dict[str, Path]] = {}
    for export in exports:
        pairs = root / export.rel / "pairs"
        found.setdefault(export.estate, {}).update({p.stem: p for p in sorted(pairs.glob("*.nc"))})
    return found


def _pool_estates(
    document: Preregistration,
    frames: Sequence[LadderFrame],
    *,
    fields: Mapping[str, Mapping[str, Path]] | None = None,
) -> dict[str, EstateRows]:
    """Pool the loaded frames per estate in ``scores.per_estate`` order, with row strata.

    ``fields`` holds each estate's pair files by config; it is kept for the configs the estate has.
    """
    pooled: dict[str, EstateRows] = {}
    for entry in document.scores.per_estate:
        mine = []
        for frame in frames:
            keep = (frame.keys["stratum"].str.split("/").str[0] == entry.estate).to_numpy()
            if keep.any():
                mine.append(
                    LadderFrame(
                        frame.keys[keep].reset_index(drop=True),
                        frame.inputs[keep].reset_index(drop=True),
                        frame.outcomes[keep].reset_index(drop=True),
                        frame.splits,
                    )
                )
        if not mine:
            raise RunRefused(f"the estate {entry.estate!r} has no rows; the run stops (C:17)")
        pairs = pd.concat(
            [
                pd.DataFrame({"config_id": f.keys["config_id"], "method": f.inputs["method"]})
                for f in mine
            ],
            ignore_index=True,
        )
        if pairs.duplicated().any():
            repeated = pairs[pairs.duplicated()].iloc[0]
            raise RunRefused(
                f"{entry.estate}: ({repeated['config_id']}, {repeated['method']}) is repeated "
                "across the estate's exports"
            )
        try:
            frame = pool_frames(mine)
        except ValueError as refusal:
            raise RunRefused(f"{entry.estate}: {refusal}") from refusal
        pooled[entry.estate] = EstateRows(
            LadderFrame(
                frame.keys.drop(columns="stratum"), frame.inputs, frame.outcomes, frame.splits
            ),
            frame.keys["stratum"],
            {
                config: path
                for config, path in (fields or {}).get(entry.estate, {}).items()
                if config in set(frame.keys["config_id"])
            },
        )
    return pooled


def load_validation_rows(
    guard: HoldoutGuard,
    window,
    estates_dir: Path,
    exports_root: Path,
    *,
    require_pairs: bool = True,
) -> LadderFrame:
    """The validation rows of the development exports of ``window``, and no other split.

    The guard refuses a held-out window before any export is opened.
    """
    guard.check_window(window)
    exports = [
        export
        for paths in estate_exports(estates_dir, exports_root).values()
        for export in paths
        if export.name == window.region
    ]
    if not exports:
        raise RunRefused(f"no development export of the window {window.region!r}")
    frame = pool_frames(
        load_ladder_frame(export, splits=("validation",), require_pairs=require_pairs)
        for export in exports
    )
    if frame.splits != ("validation",) or not (frame.keys["split"] == "validation").all():
        raise RunRefused("a rehearsal reads validation rows only")
    return frame


def load_validation_estates(
    guard: HoldoutGuard,
    window,
    document: Preregistration,
    estates_dir: Path,
    exports_root: Path,
    *,
    require_pairs: bool = True,
) -> dict[str, EstateRows]:
    """The validation rows of the development exports of ``window``, per estate of the document.

    An estate whose exports are windows takes the export named ``window``; an estate whose
    exports are not windows (Tier A) takes all of them. Validation rows only; the guard refuses a
    held-out window before any export is opened.
    """
    guard.check_window(window)
    development = estate_exports(estates_dir, exports_root)
    registered = proposed_windows()
    pooled: dict[str, EstateRows] = {}
    for score in document.scores.per_estate:
        paths = development.get(score.estate, [])
        windowed = [path for path in paths if path.name in registered]
        mine = [path for path in windowed if path.name == window.region] if windowed else paths
        if not mine:
            raise RunRefused(
                f"no development export of the window {window.region!r} for {score.estate!r}"
            )
        frames, fields = [], {}
        for export in mine:
            frame = load_ladder_frame(export, splits=("validation",), require_pairs=require_pairs)
            frames.append(frame)
            fields.update(
                {c: export / "pairs" / f"{c}.nc" for c in frame.keys["config_id"].unique()}
            )
        rows = pool_frames(frames)
        if rows.splits != ("validation",) or not (rows.keys["split"] == "validation").all():
            raise RunRefused("a rehearsal reads validation rows only")
        label = f"{score.estate}/{window.region}"
        pooled[score.estate] = EstateRows(
            rows, pd.Series(label, index=rows.keys.index, name="stratum"), fields
        )
    return pooled


def _image_commit() -> str:
    """The commit baked into the image as ``GIT_COMMIT`` (a full SHA), else ``unknown``."""
    baked = os.environ.get("GIT_COMMIT", "").strip().lower()
    return baked if re.fullmatch(r"[0-9a-f]{40}", baked) else "unknown"


def _commit() -> str:
    """The commit of the code, ``-dirty`` when tracked files changed, else ``unknown``.

    Git answers first. Where git is absent or the code is not in a work tree (the runner image,
    a non-editable install), the ``GIT_COMMIT`` the image build baked in answers instead.
    """
    here = Path(__file__).parent
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=here,
            capture_output=True,
            text=True,
        )
    except OSError:
        return _image_commit()
    if head.returncode != 0:
        return _image_commit()
    return head.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def _times() -> dict[str, str]:
    now = datetime.now(UTC)
    return {"utc": now.isoformat(), "central": now.astimezone(CENTRAL).isoformat()}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs(
    document: Preregistration,
    estates_dir: Path,
    manifest: HoldoutManifest,
    sums: Path | None = None,
    preregistration_dir: Path | None = None,
) -> dict:
    return {
        "preregistration_sha256": document.sha256(),
        "holdout_sha256s": list(document.holdout_sha256s),
        "development_estates_sha256": document.development_estates_sha256,
        "estates_sums_sha256": _file_sha256(estates_dir / "SHA256SUMS"),
        "holdout_merged_sha256": manifest.sha256(),
        "clarifications_sha256": CLARIFICATIONS_SHA256,
        "availability_sha256": None if preregistration_dir is None else AVAILABILITY_SHA256,
        "unavailable_exports": (
            None
            if preregistration_dir is None
            else sorted(unavailable_exports(preregistration_dir))
        ),
        "confirmatory_sums_sha256": None if sums is None else _file_sha256(sums),
    }


def _verified(
    preregistration_dir: Path,
    estates_dir: Path,
    holdout_dir: Path,
    models_dir: Path | None = None,
) -> tuple[Preregistration, HoldoutManifest]:
    try:
        document = load_frozen(preregistration_dir)
        manifest = load_frozen_holdout(holdout_dir)
        cross_check(
            document, estates_dir=estates_dir, holdout_dir=holdout_dir, models_dir=models_dir
        )
    except (OSError, ValueError, RuntimeError, KeyError) as refusal:
        raise RunRefused(f"the inputs do not verify: {refusal}") from refusal
    return document, manifest


def _window(name: str, manifest: HoldoutManifest, *, rehearse: bool):
    registered = proposed_windows()
    if name not in registered:
        raise RunRefused(f"{name!r} is not one of the registered study windows")
    held_out = {region.region for region in manifest.regions}
    if not rehearse and name not in held_out:
        raise RunRefused(f"{name!r} is not a held-out window; the run takes held-out ones")
    return registered[name]


def _refuse_unbuilt() -> None:
    """Refuse while a seam of the analysis is unbuilt; nothing has been written."""
    if UNBUILT_SEAMS:
        raise RunRefused(
            "the confirmatory analysis is not built: "
            + ", ".join(UNBUILT_SEAMS)
            + " raise NotImplementedError; no marker was written"
        )


def _refuse_unclarified(preregistration_dir: Path) -> None:
    """Refuse unless both clarification notes and their hashes are the recorded ones; no marker."""
    for name, pin in (
        (CLARIFICATIONS_NAME, CLARIFICATIONS_SHA256),
        (AVAILABILITY_NAME, AVAILABILITY_SHA256),
    ):
        try:
            _verified_note(preregistration_dir, name, pin)
        except HeldOutDataError as refusal:
            raise RunRefused(f"{refusal}; no marker was written") from refusal


def _output_folder(preregistration_dir: Path) -> Path:
    """The only OUT the run accepts: ``$OUT_DIR/confirmatory``, else the folder beside the file."""
    scratch = os.environ.get("OUT_DIR")
    if scratch:
        return Path(os.path.abspath(scratch)) / OUT_NAME
    return _beside(preregistration_dir)


def _beside(preregistration_dir: Path) -> Path:
    return Path(preregistration_dir).resolve().parent / OUT_NAME


def _refuse_unless_startable(preregistration_dir: Path, out: Path, commit: str) -> None:
    """The refusals of the run that read no held-out row; the run and the preflight share them."""
    pinned, beside = _output_folder(preregistration_dir), _beside(preregistration_dir)
    if out.resolve() != pinned.resolve():
        raise RunRefused(f"the run writes to {pinned}, the confirmatory directory only")
    if beside.exists() and any(p.name not in _KEPT for p in beside.iterdir()):
        raise RunRefused(
            f"{beside} holds more than {', '.join(_KEPT)}; the confirmatory run is made once"
        )
    if out.exists() and any(p.name not in _KEPT for p in out.iterdir()):
        raise RunRefused(f"{out} holds a record or a marker; the confirmatory run is made once")
    if out.exists() and out.resolve() != beside and any(out.iterdir()):
        raise RunRefused(f"{out} is not empty; the confirmatory run writes to an empty folder")
    if commit == "unknown" or commit.endswith("-dirty"):
        raise RunRefused(f"the record names the commit of the code, and it is {commit}")


def _refuse_other_hash(document: Preregistration, confirmatory: str | None) -> None:
    """Refuse unless ``--confirmatory`` is the frozen document's hash; no marker yet."""
    if confirmatory != document.sha256():
        raise RunRefused(
            "--confirmatory is not the frozen preregistration's sha256; no marker was written"
        )


def _refuse_bad_sums(
    document, manifest, sums: Path | None, preregistration_dir: Path
) -> None:
    """Refuse unless the sums file holds exactly the keys of the draw, in the format."""
    try:
        read_sums(
            DEFAULT_SUMS if sums is None else sums,
            available_exports(document, manifest, preregistration_dir),
        )
    except HeldOutDataError as refusal:
        raise RunRefused(f"{refusal}; no marker was written") from refusal


def _development_exports(exports_root: str | Path | None, who: str) -> Path:
    """The development exports root as a ``Path``; ``RunRefused`` when ``--exports`` is missing."""
    if exports_root is None:
        raise RunRefused(f"{who} needs the development exports (--exports)")
    return Path(exports_root)


def preflight(
    preregistration_dir: str | Path,
    out: str | Path,
    *,
    confirmatory: str | None,
    sums: str | Path | None = None,
    rows: str | Path | None = None,
    rows_from: str | None = None,
    estates_dir: str | Path = "data/estates",
    holdout_dir: str | Path = "data/holdout",
    models_dir: str | Path = "data/models",
    exports_root: str | Path | None = None,
    require_pairs: bool = True,
) -> None:
    """Make every check the run makes before its marker and that reads no held-out row.

    Reads development train and validation rows only, and writes the fixed score models and
    their ``pins.json`` into ``fixed-models/`` beside ``out`` (``$OUT_DIR/fixed-models/``), each
    file created once, and nothing else. ``rows`` and ``rows_from`` are accepted and never
    opened; ``gcloud`` is never called. Raises :class:`RunRefused`.
    """
    _refuse_unbuilt()
    _refuse_unclarified(Path(preregistration_dir))
    estates_dir, holdout_dir, models_dir = Path(estates_dir), Path(holdout_dir), Path(models_dir)
    exports_path = _development_exports(exports_root, "the preflight")
    document, manifest = _verified(Path(preregistration_dir), estates_dir, holdout_dir, models_dir)
    _refuse_other_hash(document, confirmatory)
    _refuse_unless_startable(Path(preregistration_dir), Path(out), _commit())
    _refuse_bad_sums(
        document, manifest, None if sums is None else Path(sums), Path(preregistration_dir)
    )
    if rows is not None or rows_from is not None:
        check_rows_target(rows_from, None if rows is None else Path(rows), Path(out), listing=False)

    guard = HoldoutGuard(manifest)
    registered = proposed_windows()
    try:
        development = estate_exports(estates_dir, exports_path)
    except OSError as refusal:
        raise RunRefused(f"the development exports do not read: {refusal}") from refusal
    rungs = {model.name: model for model in document.ladder.rungs}
    failures = []
    for estate, name in document.confirmatory_tests.h1_rungs.items():
        model = rungs[name]
        pins = [pin for pin in model.saved if pin.estate == estate]
        if not pins:
            failures.append(f"{name} has no saved model for {estate}")
            continue
        if estate not in development:
            raise RunRefused(f"no development export of the estate {estate!r}")
        for export in development[estate]:
            if export.name in registered:
                guard.check_window(registered[export.name])  # refuses a held-out window
        frame, fields = saved.load_validation(development[estate], require_pairs=require_pairs)
        if frame.splits != ("validation",) or not (frame.keys["split"] == "validation").all():
            raise RunRefused("the preflight reads validation rows only")
        for pin in pins:
            label = f"{name}, {estate}, seed {pin.seed}"
            try:
                loaded = saved.load_model(model.module, models_dir / pin.file, pin.sha256, fields)
                saved.check_prediction_pin(loaded, frame, pin.validation_predictions_sha256, label)
            except (saved.SavedModelRefused, OSError) as refusal:
                failures.append(f"{label}: {refusal}")
    if failures:
        raise RunRefused("the saved H1 models do not verify: " + "; ".join(failures))
    # The Phase 4 record and every model fit and hash check, before any marker (seam c). The
    # fitted models are saved; the run loads them and checks their hashes.
    fix_score_models(
        document,
        exports=exports_path,
        estates=estates_dir,
        preregistration_dir=Path(preregistration_dir),
        guard=guard,
        models=Path(out).parent / confirmatory_inputs.MODELS_FOLDER,
        save=True,
        require_pairs=require_pairs,
    )


def _phase4_input(fixed) -> dict[str, str]:
    """The Phase 4 record's sha256 for the record's ``inputs``, as ``phase4_record_sha256``."""
    return {"phase4_record_sha256": fixed.record_sha256} if isinstance(fixed, FixedModels) else {}


def _write_once(path: Path, content: bytes) -> None:
    """Write ``content`` and its ``.sha256`` once, exclusive, leaving no record without a hash."""
    with path.open("xb") as handle:
        handle.write(content)
    try:
        with path.with_name(path.name + ".sha256").open("x") as handle:
            handle.write(f"{hashlib.sha256(content).hexdigest()}  {path.name}\n")
    except BaseException:
        path.unlink()
        raise


def _start_marker(out: Path, entry: dict) -> Path:
    """Create the run-once marker. ``x`` makes the OS refuse a second creator."""
    out.mkdir(parents=True, exist_ok=True)
    marker = out / MARKER_NAME
    try:
        with marker.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, indent=2, sort_keys=True) + "\n")
            handle.flush()
    except FileExistsError as refusal:
        raise RunRefused(f"{marker} exists; the confirmatory run is made once") from refusal
    return marker


def run(
    preregistration_dir: str | Path,
    out: str | Path,
    *,
    estates_dir: str | Path = "data/estates",
    holdout_dir: str | Path = "data/holdout",
    rehearse: bool = False,
    window: str | None = None,
    confirmatory: str | None = None,
    rows: str | Path | None = None,
    rows_from: str | None = None,
    sums: str | Path | None = None,
    exports_root: str | Path | None = None,
    require_pairs: bool = True,
    models_dir: str | Path = "data/models",
) -> Path:
    """Make the run, or its rehearsal, and return the path of the record it wrote.

    The real run takes no window: it loads every window the draw admits, and Tier A. A
    rehearsal takes one development ``window`` and never stages.
    """
    estates_dir, holdout_dir = Path(estates_dir), Path(holdout_dir)
    out = Path(out)
    document, manifest = _verified(Path(preregistration_dir), estates_dir, holdout_dir)
    commit = _commit()
    pinned, beside = _output_folder(Path(preregistration_dir)), _beside(Path(preregistration_dir))
    sums_path = None if rehearse else Path(DEFAULT_SUMS if sums is None else sums)
    # The rehearsal reads development exports only; the real run reads the draw less the Nov 29
    # note's one export, and takes its list after the note is checked (below).
    exports = expected_exports(document, manifest)
    header = {
        "schema_version": SCHEMA,
        "stamp": REHEARSAL_STAMP if rehearse else STAMP,
        "commit": commit,
        "analysis_order": [hypothesis.id for hypothesis in document.hypotheses],
    }

    if rehearse:
        if window is None:
            raise RunRefused("a rehearsal needs one development window (--window)")
        target = _window(window, manifest, rehearse=True)
        header = {
            **header,
            "windows": [window],
            "inputs": _inputs(document, estates_dir, manifest),
        }
        exports_path = _development_exports(exports_root, "a rehearsal")
        resolved = out.resolve()
        for folder in {pinned, beside}:
            if _inside(resolved, folder) or folder.is_relative_to(resolved):
                raise RunRefused(
                    f"a rehearsal may not write to the run's folder {folder}, inside it or above it"
                )
        if "rehearsal" not in out.name:
            raise RunRefused(f"a rehearsal writes to a directory named *rehearsal*, not {out}")
        record_path = out / (REHEARSAL_PREFIX + RECORD_NAME)
        if record_path.exists():
            raise RunRefused(f"{record_path} exists; a rehearsal does not overwrite")
        guard = HoldoutGuard(manifest)
        guard.check_window(target)  # refuses a held-out window before anything is read or fitted
        fixed = fix_score_models(
            document,
            exports=exports_path,
            estates=estates_dir,
            preregistration_dir=Path(preregistration_dir),
            guard=guard,
            models=out / confirmatory_inputs.MODELS_FOLDER,
            save=True,
            rehearse=True,
            require_pairs=require_pairs,
        )
        header = {**header, "inputs": {**header["inputs"], **_phase4_input(fixed)}}
        frames = load_validation_estates(
            guard, target, document, estates_dir, exports_path, require_pairs=require_pairs
        )
        staging = None
    else:
        if window is not None:
            raise RunRefused("the real run takes no window; --window is for a rehearsal")
        _refuse_unbuilt()
        _refuse_unclarified(Path(preregistration_dir))
        exports = available_exports(document, manifest, preregistration_dir)
        names = [name for name in proposed_windows() if any(e.window == name for e in exports)]
        _refuse_other_hash(document, confirmatory)
        _refuse_unless_startable(Path(preregistration_dir), out, commit)
        _refuse_bad_sums(document, manifest, sums_path, Path(preregistration_dir))
        header = {
            **header,
            "windows": [*names, None],
            "inputs": _inputs(
                document, estates_dir, manifest, sums_path, Path(preregistration_dir)
            ),
        }
        check_rows_target(rows_from, None if rows is None else Path(rows), out)
        record_path = out / RECORD_NAME
        # Every model fit and every hash check happens before the marker is written.
        exports_path = _development_exports(exports_root, "the real run")
        fixed = fix_score_models(
            document,
            exports=exports_path,
            estates=estates_dir,
            preregistration_dir=Path(preregistration_dir),
            guard=HoldoutGuard(manifest),
            models=out.parent / confirmatory_inputs.MODELS_FOLDER,
            save=False,
            require_pairs=require_pairs,
        )
        header = {**header, "inputs": {**header["inputs"], **_phase4_input(fixed)}}
        # Before any data is read: a second run now exits non-zero, whatever this one does.
        _start_marker(out, {**header, "started": _times()})
        staging = stage_confirmatory_rows(rows_from, Path(rows), out=out)
        print(
            f"staged {staging['bytes']} bytes in {staging['seconds']} s into {rows}",
            file=sys.stderr,
        )
        loaded = []
        for name in (*names, None):
            guard = ConfirmatoryGuard(manifest, document.sha256())
            if name is not None:
                guard = guard.for_window(proposed_windows()[name])
            loaded.append(
                load_confirmatory_rows(
                    guard,
                    None if name is None else proposed_windows()[name],
                    root=Path(rows),
                    sums=sums_path,
                    preregistration=document,
                    preregistration_dir=Path(preregistration_dir),
                )
            )
        frames = _pool_estates(document, loaded, fields=_pair_files(Path(rows), exports))

    inputs = prepare_confirmatory_inputs(document, frames, fixed, models_dir=Path(models_dir))
    statistics = compute_confirmatory_statistics(document, inputs)

    record = {**header, "statistics": statistics, "written": _times()}
    if staging is not None:
        record["staging"] = staging
    if rehearse:
        out.mkdir(parents=True, exist_ok=True)
    content = json.dumps(record, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    _write_once(record_path, content)
    return record_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Make the one confirmatory run of Phase 5 from the frozen preregistration."
    )
    parser.add_argument("preregistration", type=Path, help="directory of the frozen file")
    parser.add_argument("out", type=Path, nargs="?", help="the output folder (not --print-sums)")
    parser.add_argument("--confirmatory", help="the frozen preregistration's sha256")
    parser.add_argument("--rows", type=Path, help="the folder the rows are staged into")
    parser.add_argument("--rows-from", help="the gs:// prefix of the confirmatory estates")
    parser.add_argument("--sums", type=Path, default=DEFAULT_SUMS, help="the committed SHA256SUMS")
    parser.add_argument("--estates", type=Path, default=Path("data/estates"))
    parser.add_argument("--holdout", type=Path, default=Path("data/holdout"))
    parser.add_argument("--rehearse", action="store_true", help="validation rows only")
    parser.add_argument("--window", help="the development window of a rehearsal")
    parser.add_argument("--exports", type=Path, help="root of the development exports")
    parser.add_argument("--labels-only", action="store_true", help="open copies without pairs")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="check the inputs and the saved H1 models before the marker; saves the score models",
    )
    parser.add_argument(
        "--print-sums",
        action="store_true",
        help="print the SHA256SUMS of the exports under --rows; writes nothing",
    )
    parser.add_argument("--models", type=Path, default=Path("data/models"), help="saved H1 models")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if sum([args.print_sums, args.preflight, args.rehearse]) > 1:
        parser.error("--print-sums, --preflight and --rehearse are different modes")
    if args.print_sums:
        if args.out is not None or args.rows is None:
            parser.error("--print-sums takes the preregistration and --rows, and no OUT")
        try:
            lines = print_sums(
                args.preregistration, args.rows, estates_dir=args.estates, holdout_dir=args.holdout
            )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, HeldOutDataError) as no:
            print(f"refused: {no}", file=sys.stderr)
            return 1
        sys.stdout.write("".join(f"{line}\n" for line in lines))
        return 0
    if args.out is None:
        parser.error("OUT is required")
    if args.window is not None and not args.rehearse:
        parser.error("--window is for --rehearse only")
    if args.preflight:
        try:
            preflight(
                args.preregistration,
                args.out,
                confirmatory=args.confirmatory,
                sums=args.sums,
                rows=args.rows,
                rows_from=args.rows_from,
                estates_dir=args.estates,
                holdout_dir=args.holdout,
                models_dir=args.models,
                exports_root=args.exports,
                require_pairs=not args.labels_only,
            )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, HeldOutDataError) as no:
            print(f"refused: {no}", file=sys.stderr)
            return 1
        print("preflight: ok")
        return 0
    try:
        path = run(
            args.preregistration,
            args.out,
            estates_dir=args.estates,
            holdout_dir=args.holdout,
            rehearse=args.rehearse,
            window=args.window,
            confirmatory=args.confirmatory,
            rows=args.rows,
            rows_from=args.rows_from,
            sums=args.sums,
            exports_root=args.exports,
            require_pairs=not args.labels_only,
            models_dir=args.models,
        )
    except NotImplementedError as stopped:
        print(f"stopped: {stopped}", file=sys.stderr)
        return 3
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, HeldOutDataError) as refusal:
        print(f"refused: {refusal}", file=sys.stderr)
        return 1
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
