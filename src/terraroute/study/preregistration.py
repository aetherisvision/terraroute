"""Phase 4: the preregistration, proposed, frozen once and verified (standing rule 4).

The preregistration fixes the hypotheses, alpha, the tolerance grid, the
metrics, the scores, the baseline specification and the analysis order before
the calibration run. This module holds the document, hashes it, freezes it
once and verifies it, in the form of ``study.holdout``. It ships no values.
They come from a JSON file that is reviewed and signed before the freeze.

The frozen file is the document's canonical JSON (sorted keys, no whitespace,
UTF-8, no final newline), and the ``.sha256`` beside it is in the format
``sha256sum -c`` reads, so the hash of the document and that of the file are
one number, the one the confirmatory flag of ``terraroute-estates`` takes.

:func:`cross_check` refuses a document that disagrees with the repository.
The hash of ``data/estates/SHA256SUMS`` and the hashes of the held-out chain
must equal the files on disk, the split rule must equal the loader's, every
held-out parameter must be a range of the chain, every rung's module must be
importable, every score must be one the comparison knows, and every epsilon
must be the one the quantile model uses.

Rubric element: Model Optimization.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from datetime import date
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from terraroute.study.calibration.compare import SCORES
from terraroute.study.calibration.upper_quantile import EPSILON
from terraroute.study.features.frame import SPLIT_FRACTIONS, SPLIT_SALT
from terraroute.study.holdout import load_chain

SCHEMA = "terraroute-preregistration/1"
FILE_NAME = "preregistration.json"
HASH_NAME = FILE_NAME + ".sha256"
HYPOTHESES = ("H1", "H2", "H3", "H4")

_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)
_Text = Field(min_length=1)
_Sha256 = Field(pattern=r"^[0-9a-f]{64}$")
_Seed = Field(ge=0, lt=2**32)
MODULES = "terraroute.study."
_LEGACY_MODULES = "terra_downscale.study."
UNITS = ("config_id", "family")
Setting = float | int | str | bool


def resolve_module(name: str) -> str:
    """Resolve a module path, mapping pre-rename frozen preregistration entries."""
    if name.startswith(_LEGACY_MODULES):
        return MODULES + name[len(_LEGACY_MODULES) :]
    return name


class PreregistrationError(RuntimeError):
    """Raised when a preregistration cannot be frozen or does not verify."""


class _Part(BaseModel):
    model_config = _STRICT


class Hypothesis(_Part):
    """One hypothesis, its statistic, what it is compared with and when it passes."""

    id: Literal["H1", "H2", "H3", "H4"]
    statistic: str = _Text
    comparison: str = _Text
    pass_rule: str = _Text
    opportunity_check: str | None = None


class ToleranceLevels(_Part):
    """The tolerance levels of one outcome on one estate, increasing.

    ``semantics`` names the quantity semantics whose rows the tolerance applies
    to. Empty means every row. Level ``i`` of the decision rule takes the
    ``i``-th tolerance of each outcome of the estate together.
    """

    estate: str = _Text
    outcome: str = _Text
    levels: tuple[float, ...] = Field(min_length=1)
    semantics: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _increasing(self) -> ToleranceLevels:
        if self.levels[0] <= 0.0 or any(a >= b for a, b in pairwise(self.levels)):
            raise ValueError("tolerance levels must be positive and strictly increasing")
        return self


class EstateScore(_Part):
    """The score the validation comparison chose on an estate and its two units."""

    estate: str = _Text
    chosen: str = _Text
    event_unit: str = _Text
    family_unit: str = _Text


class Scores(_Part):
    """The primary, secondary and comparison scores and the choice per estate."""

    primary: str = _Text
    secondary: str = _Text
    comparison: str = _Text
    family_statement: str = _Text
    per_estate: tuple[EstateScore, ...] = Field(min_length=1)


class DecisionRule(_Part):
    """The margin grid, the loss and the cost order, cheapest method first."""

    margin_grid: tuple[float, ...] = Field(min_length=1)
    loss: str = _Text
    cost_order: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _increasing(self) -> DecisionRule:
        if any(a >= b for a, b in pairwise(self.margin_grid)):
            raise ValueError("the margin grid must be strictly increasing")
        return self


class SavedModel(_Part):
    """The pins of one saved, fitted model: its file and its validation predictions (J9 (c)).

    The record is typed only. ``baselines.saved`` saves and loads the model, and
    ``cross_check`` with ``models_dir`` checks the file against ``sha256``.
    """

    estate: str = _Text
    seed: Annotated[int, _Seed]
    file: str = _Text
    sha256: str = _Sha256
    validation_predictions_sha256: str = _Sha256

    @model_validator(mode="after")
    def _relative_path(self) -> SavedModel:
        path = PurePosixPath(self.file)
        if "\\" in self.file or path.is_absolute() or ".." in path.parts:
            raise ValueError(
                f"the saved model file {self.file!r} must be a relative POSIX path without '..'"
            )
        return self


class Model(_Part):
    """A fitted model of the ladder, its module, settings, seeds and estates.

    A model fitted once has one seed and an ensemble has one per member.
    ``saved`` pins the saved fitted models, and ``seed_aggregate`` says whether
    an ensemble is read as the mean of its seeds.
    """

    name: str = _Text
    module: str = _Text
    settings: dict[str, Setting] = {}
    seeds: tuple[Annotated[int, _Seed], ...] = Field(min_length=1)
    estates: tuple[str, ...] = Field(min_length=1)
    saved: tuple[SavedModel, ...] = ()
    seed_aggregate: Literal["single", "mean"] = "single"

    @model_validator(mode="after")
    def _saved_consistent(self) -> Model:
        stray = sorted({pin.estate for pin in self.saved} - set(self.estates))
        if stray:
            raise ValueError(
                f"saved models of {self.name} name estates {stray} outside its estates"
            )
        if len(self.seeds) > 1 and self.saved and self.seed_aggregate != "mean":
            raise ValueError(
                f"{self.name} has several seeds and saved models: seed_aggregate must be mean"
            )
        if len(self.seeds) == 1 and self.seed_aggregate != "single":
            raise ValueError(f"{self.name} has one seed: seed_aggregate must be single")
        return self


class Ladder(_Part):
    """The baseline by estate, the retained rungs and the upper quantile model."""

    baselines: dict[str, str] = Field(min_length=1)
    rungs: tuple[Model, ...]
    upper_quantile: Model


class SplitRule(_Part):
    """The salt and fractions of the family split."""

    salt: str = _Text
    fractions: dict[str, float]


class Span(_Part):
    """A closed span of dates."""

    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> Span:
        if self.start > self.end:
            raise ValueError("a span must start on or before its end")
        return self


class MrmsSpan(Span):
    """A span of MRMS dates and whether it is drawn on the held-out regions or on all."""

    regions: Literal["held_out", "all"]


class HeldOutDraw(_Part):
    """What the one confirmatory build draws from the held-out set.

    Each Tier A design names the parameters drawn from their held-out ranges
    together, and gets ``tier_a_events_per_design`` events from the one seed.
    """

    statement: str = _Text
    mrms_spans: tuple[MrmsSpan, ...] = Field(min_length=1)
    imerg_span: Span
    imerg_run: str = _Text
    tier_a_events_per_design: int = Field(gt=0)
    tier_a_seed: Annotated[int, _Seed]
    tier_a_parameter_designs: tuple[tuple[str, ...], ...] = Field(min_length=1)


class Analysis(_Part):
    """The order of the tests and the bootstrap."""

    order: Literal["fixed", "holm"]
    bootstrap_unit: str = _Text
    bootstrap_resamples: int = Field(gt=0)
    bootstrap_seed: Annotated[int, _Seed]


class ConfirmatoryTests(_Part):
    """The levels, margins, minimums and choices the confirmatory analysis reads."""

    familywise_alpha: float = Field(gt=0.0, lt=1.0)  # J3, the Holm level
    sided: Literal["one-sided"]  # J3
    holm_family: tuple[Literal["H1", "H2", "H3", "H4"], ...] = Field(min_length=1)  # J3
    coverage_margin: float = Field(ge=0.0, lt=1.0)  # J13
    risk_margin: float = Field(ge=0.0, lt=1.0)  # J13
    min_families: int = Field(ge=1)  # J26
    min_execution_share: float = Field(ge=0.0, lt=1.0)  # J15
    h1_min_effect: float = Field(ge=0.0)  # J11
    h3_levels: Literal["every_non_vacuous"]  # J14
    h2_unit: Literal["event", "family"]  # J12
    h1_rungs: dict[str, str]  # J25 (c): estate to the name of its primary H1 rung

    @model_validator(mode="after")
    def _family_ordered(self) -> ConfirmatoryTests:
        ranks = [HYPOTHESES.index(h) for h in self.holm_family]
        if any(a >= b for a, b in pairwise(ranks)):
            raise ValueError(f"the Holm family must be in {HYPOTHESES} order, without repeats")
        if not self.h1_rungs and "H1" in self.holm_family:
            raise ValueError("H1 is in the Holm family but h1_rungs names no estate")
        return self


class Envelope(_Part):
    """Whether the applicability envelope is in the analysis, and the statement."""

    in_analysis: bool
    statement: str = _Text


class Preregistration(_Part):
    """The frozen preregistration of the redesigned study."""

    schema_version: Literal["terraroute-preregistration/1"] = SCHEMA
    prepared: date
    signed_by: tuple[str, ...] = Field(min_length=1)
    hypotheses: tuple[Hypothesis, ...]
    alpha: float = Field(gt=0.0, lt=1.0)
    coverage_levels: tuple[float, ...] = Field(min_length=1)
    metrics: dict[str, float] = Field(min_length=1)  # outcome to its epsilon
    tolerances: tuple[ToleranceLevels, ...] = Field(min_length=1)
    scores: Scores
    decision: DecisionRule
    ladder: Ladder
    split: SplitRule
    development_estates_sha256: str = _Sha256
    holdout_sha256s: tuple[Annotated[str, _Sha256], ...] = Field(min_length=1)
    held_out_draw: HeldOutDraw
    analysis: Analysis
    envelope: Envelope
    confirmatory_tests: ConfirmatoryTests

    @model_validator(mode="after")
    def _consistent(self) -> Preregistration:
        if tuple(h.id for h in self.hypotheses) != HYPOTHESES:
            raise ValueError(f"the hypotheses must be {HYPOTHESES}, in that order")
        if not self.hypotheses[-1].opportunity_check:
            raise ValueError("H4 needs its opportunity check")
        if self.held_out_draw.tier_a_seed == 0:
            raise ValueError("seed 0 drew the development Tier A estate")
        levels = self.coverage_levels
        if not 0.0 < levels[0] or not levels[-1] < 1.0 or any(a >= b for a, b in pairwise(levels)):
            raise ValueError("coverage levels must increase strictly between zero and one")
        if not any(math.isclose(1.0 - self.alpha, level) for level in levels):
            raise ValueError("one minus alpha must be a coverage level")
        scored = [score.estate for score in self.scores.per_estate]
        graded = [(t.estate, t.outcome) for t in self.tolerances]
        order = self.decision.cost_order
        if any(len(set(names)) != len(names) for names in (scored, graded, order)):
            raise ValueError("an estate's score, a tolerance or a method is given twice")
        named = {estate for estate, _ in graded} | set(self.ladder.baselines)
        named |= {estate for model in self.ladder.rungs for estate in model.estates}
        if named != set(scored):
            raise ValueError(
                f"{sorted(named ^ set(scored))} lack a score, a baseline or a tolerance"
            )
        for estate in scored:
            if len({len(t.levels) for t in self.tolerances if t.estate == estate}) != 1:
                raise ValueError(f"the outcomes of {estate} need the same number of levels")
        self._confirmatory_consistent(set(scored))
        return self

    def _confirmatory_consistent(self, scored: set[str]) -> None:
        tests = self.confirmatory_tests
        if len(tests.holm_family) > 1 and self.analysis.order != "holm":
            raise ValueError("analysis.order must be holm when the Holm family has several tests")
        names = [rung.name for rung in self.ladder.rungs]
        if len(set(names)) != len(names):
            raise ValueError("the names in ladder.rungs must be unique")
        files = [
            pin.file
            for model in (*self.ladder.rungs, self.ladder.upper_quantile)
            for pin in model.saved
        ]
        if len(set(files)) != len(files):
            raise ValueError("a saved model file is pinned twice")
        rungs = {rung.name: rung for rung in self.ladder.rungs}
        for estate, name in tests.h1_rungs.items():
            if estate not in scored:
                raise ValueError(f"h1_rungs names {estate!r}, which is not in scores.per_estate")
            rung = rungs.get(name)
            if rung is None or estate not in rung.estates:
                raise ValueError(
                    f"h1_rungs gives {name!r} for {estate!r}, which is not a rung of that estate"
                )
            pinned = sorted(pin.seed for pin in rung.saved if pin.estate == estate)
            if pinned != sorted(rung.seeds):
                raise ValueError(
                    f"rung {name!r} must have exactly one saved model per seed {sorted(rung.seeds)}"
                    f" on {estate!r}, found seeds {pinned}"
                )

    def canonical_json(self) -> str:
        """Sorted-key JSON without whitespace, the bytes that are hashed and written."""
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def _saved_model_failures(document: Preregistration, models_dir: Path) -> list[str]:
    """One message per saved model whose file is missing or does not hash to its pin."""
    failures = []
    for model in (*document.ladder.rungs, document.ladder.upper_quantile):
        for pin in model.saved:
            path = models_dir / pin.file
            label = f"the saved model {pin.file} of {model.name} ({pin.estate}, seed {pin.seed})"
            if not path.is_file():
                failures.append(f"{label} is not under {models_dir}")
            elif hashlib.sha256(path.read_bytes()).hexdigest() != pin.sha256:
                failures.append(f"{label} does not hash to its pinned sha256")
    return failures


def cross_check(
    document: Preregistration,
    *,
    estates_dir: str | Path,
    holdout_dir: str | Path,
    models_dir: str | Path | None = None,
) -> None:
    """Refuse a document that disagrees with the repository it is frozen in.

    With ``models_dir``, every saved model of every model of the ladder must exist there under
    its ``file`` and hash to its ``sha256``. The prediction pins are checked by the
    confirmatory preflight, which loads the models.
    """
    sums = hashlib.sha256((Path(estates_dir) / "SHA256SUMS").read_bytes()).hexdigest()
    chain = load_chain(holdout_dir)
    ranges = {held.parameter for manifest in chain for held in manifest.tier_a_ranges}
    drawn = {name for design in document.held_out_draw.tier_a_parameter_designs for name in design}
    scores = document.scores
    named = {scores.primary, scores.secondary, scores.comparison}
    named |= {estate.chosen for estate in scores.per_estate}
    checks = {
        "the development estates' SHA256SUMS has another hash": (
            document.development_estates_sha256 == sums
        ),
        "the held-out chain on disk has other hashes": (
            document.holdout_sha256s == tuple(manifest.sha256() for manifest in chain)
        ),
        "the split rule is not the loader's": (
            document.split == SplitRule(salt=SPLIT_SALT, fractions=dict(SPLIT_FRACTIONS))
        ),
        f"held-out parameters {sorted(drawn - ranges)} are not ranges of the chain": (
            drawn <= ranges
        ),
        f"scores {sorted(named - set(SCORES))} are not among {SCORES}": named <= set(SCORES),
        f"a unit of a score is not one of {UNITS}": all(
            {score.event_unit, score.family_unit} <= set(UNITS) for score in scores.per_estate
        ),
        "a tolerance names an outcome that has no metric": all(
            tolerance.outcome in document.metrics for tolerance in document.tolerances
        ),
        "a metric's epsilon is not the quantile model's": all(
            EPSILON.get(outcome) == epsilon for outcome, epsilon in document.metrics.items()
        ),
    }
    for model in (*document.ladder.rungs, document.ladder.upper_quantile):
        resolved = resolve_module(model.module)
        if not resolved.startswith(MODULES):
            checks[f"the module {model.module} of {model.name} is outside {MODULES}"] = False
            continue
        try:
            importlib.import_module(resolved)
        except Exception:  # noqa: BLE001, any failure of the import is a refusal
            checks[f"the module {model.module} of {model.name} cannot be imported"] = False
    failed = [message for message, passed in checks.items() if not passed]
    if models_dir is not None:
        failed += _saved_model_failures(document, Path(models_dir))
    if failed:
        raise PreregistrationError("; ".join(failed))


def freeze(
    document: Preregistration,
    directory: str | Path,
    *,
    estates_dir: str | Path,
    holdout_dir: str | Path,
    models_dir: str | Path | None = None,
) -> Path:
    """Write the cross-checked document and its hash once.

    A directory that holds either file is refused. ``models_dir`` is passed to
    :func:`cross_check`.
    """
    cross_check(document, estates_dir=estates_dir, holdout_dir=holdout_dir, models_dir=models_dir)
    directory = Path(directory)
    path, hash_path = directory / FILE_NAME, directory / HASH_NAME
    if path.exists() or hash_path.exists():
        raise FileExistsError(f"{path} is already frozen; the preregistration is frozen once")
    directory.mkdir(parents=True, exist_ok=True)
    # Exclusive creation, so two freezers cannot overwrite each other's record.
    with path.open("xb") as handle:
        handle.write(document.canonical_json().encode("utf-8"))
    try:
        with hash_path.open("x", encoding="utf-8") as handle:
            handle.write(f"{document.sha256()}  {FILE_NAME}\n")
    except BaseException:
        path.unlink()  # a file without its hash would block the freeze and never verify
        raise
    return path


def load_frozen(directory: str | Path) -> Preregistration:
    """The frozen document, refused when its bytes or its fields do not verify."""
    path, hash_path = Path(directory) / FILE_NAME, Path(directory) / HASH_NAME
    if not path.is_file():
        raise FileNotFoundError(f"no frozen preregistration in {directory}")
    if not hash_path.is_file():
        raise PreregistrationError(f"{hash_path} is missing; the file cannot be verified")
    recorded = hash_path.read_text(encoding="utf-8").split()
    content = path.read_bytes()
    if recorded != [hashlib.sha256(content).hexdigest(), FILE_NAME]:
        raise PreregistrationError(f"{path} does not match its recorded hash")
    document = Preregistration.model_validate_json(content)
    if document.canonical_json().encode("utf-8") != content:
        raise PreregistrationError(f"{path} is not the canonical JSON of its document")
    return document


__all__ = [
    "FILE_NAME",
    "HASH_NAME",
    "SCHEMA",
    "ConfirmatoryTests",
    "Preregistration",
    "PreregistrationError",
    "SavedModel",
    "cross_check",
    "freeze",
    "load_frozen",
]
