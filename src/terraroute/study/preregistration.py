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
from collections.abc import Mapping
from datetime import date
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from terraroute.study.calibration.compare import SCORES
from terraroute.study.calibration.upper_quantile import EPSILON
from terraroute.study.features.frame import SPLIT_FRACTIONS, SPLIT_SALT
from terraroute.study.holdout import load_chain
from terraroute.study.holdout_wave1 import (
    WAVE1_PRODUCTS,
    load_frozen_wave1,
)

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


WAVE1_SCHEMA = "terraroute-preregistration-wave1/1"
WAVE1_FILE_NAME = "wave1_aies_preregistration.json"
WAVE1_HASH_NAME = WAVE1_FILE_NAME + ".sha256"
WAVE1_HYPOTHESES: tuple[str, ...] = ("H1", "H2", "H3", "H4", "H6a")
WAVE1_MIN_CALIBRATION_FAMILIES = 30
WAVE1_SYNTHETIC_EXTENDED_ESTATES: tuple[str, ...] = ("satellite_swath",)

Wave1PreregEstate = Literal[
    "tier_a_v2",
    "mrms",
    "stage4",
    "hrrr",
    "mur_sst",
    "satellite_swath",
]
Wave1HypothesisId = Literal["H1", "H2", "H3", "H4", "H6a"]
Wave1Stage = Literal["E0", "E1", "E2", "E3", "E4a", "E4b"]
Wave1ValidationStatus = Literal["pending", "in_progress", "completed"]


class ValidationGate(_Part):
    """Explicit Stage E4b post-validation gate preventing premature E0 locking.

    Wave-1 separates experimental locking into E0 (spatial/temporal holdout
    blocks frozen before any data fetch) and E4b (preregistration tolerances,
    estate hashes, and model hashes frozen strictly AFTER dev/validation tuning
    completes and BEFORE calibration or confirmatory evaluation begins).
    """

    stage: Wave1Stage
    validation_status: Wave1ValidationStatus
    validation_completed_on: date
    validation_summary_sha256: str = _Sha256
    calibration_started: bool = False

    @model_validator(mode="after")
    def _post_validation_only(self) -> ValidationGate:
        if self.stage != "E4b":
            raise ValueError(
                f"Wave-1 preregistration cannot freeze at stage {self.stage!r}; "
                "numerical NRMSE tolerances and model pins require stage 'E4b' "
                "after dev/validation completes"
            )
        if self.validation_status != "completed":
            raise ValueError(
                f"Wave-1 preregistration requires validation_status='completed', "
                f"got {self.validation_status!r}"
            )
        if self.calibration_started:
            raise ValueError(
                "Wave-1 preregistration must freeze before calibration starts "
                "(calibration_started must be False)"
            )
        return self


class Wave1EstatePin(_Part):
    """SHA-256 lock and pre-execution validation scale for one Wave-1 estate."""

    estate: Wave1PreregEstate
    sha256: str = _Sha256
    validation_scale: float = Field(gt=0.0)
    validation_scale_name: str = _Text
    n_calibration_families: int = Field(ge=WAVE1_MIN_CALIBRATION_FAMILIES)


class Wave1Hypothesis(_Part):
    """One Wave-1 Holm-Bonferroni hypothesis (H1, H2, H3, H4, or H6a)."""

    id: Wave1HypothesisId
    statistic: str = _Text
    comparison: str = _Text
    pass_rule: str = _Text
    opportunity_check: str | None = None


class Wave1ToleranceLevels(_Part):
    """Pre-execution scale-normalized NRMSE or physical tolerances for one estate."""

    estate: Wave1PreregEstate
    outcome: str = _Text
    scale_normalized: bool
    normalization_basis: str = _Text
    levels: tuple[float, ...] = Field(min_length=1)
    semantics: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _valid(self) -> Wave1ToleranceLevels:
        if self.levels[0] <= 0.0 or any(a >= b for a, b in pairwise(self.levels)):
            raise ValueError("tolerance levels must be positive and strictly increasing")
        if "nrmse" in self.outcome.lower() and not self.scale_normalized:
            raise ValueError("NRMSE tolerances must set scale_normalized=True")
        basis_lower = self.normalization_basis.lower()
        if "reference" in basis_lower or "truth" in basis_lower:
            raise ValueError(
                "normalization_basis must use a pre-execution source scale, never "
                "reference or truth fields"
            )
        return self


class Wave1DecisionRule(_Part):
    """Wave-1 execute-or-validate decision rule enforcing non-negative margins."""

    margin_grid: tuple[float, ...] = Field(min_length=1)
    loss: str = _Text
    cost_order: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _valid(self) -> Wave1DecisionRule:
        if self.margin_grid[0] < 0.0:
            raise ValueError("Wave-1 margin_grid must be non-negative (lambda >= 0)")
        if any(a >= b for a, b in pairwise(self.margin_grid)):
            raise ValueError("the margin grid must be strictly increasing")
        if len(set(self.cost_order)) != len(self.cost_order):
            raise ValueError("cost_order must not repeat methods")
        return self


class Wave1EnvelopeSpec(_Part):
    """H4 operational applicability envelope specification and pinned artifact."""

    in_analysis: bool
    method: str = _Text
    deterministic_vetoes: tuple[str, ...] = Field(min_length=1)
    model_pin: SavedModel | None = None
    statement: str = _Text

    @model_validator(mode="after")
    def _valid(self) -> Wave1EnvelopeSpec:
        if len(set(self.deterministic_vetoes)) != len(self.deterministic_vetoes):
            raise ValueError("deterministic_vetoes must not contain duplicates")
        return self


class Wave1ConfirmatoryTests(_Part):
    """Wave-1 Holm-Bonferroni confirmatory controls for H1, H2, H3, H4, H6a."""

    familywise_alpha: float = Field(gt=0.0, lt=1.0)
    sided: Literal["one-sided"]
    holm_family: tuple[Wave1HypothesisId, ...] = Field(min_length=1)
    coverage_margin: float = Field(ge=0.0, lt=1.0)
    risk_margin: float = Field(ge=0.0, lt=1.0)
    selective_risk_delta: float = Field(gt=0.0, lt=1.0)
    min_families: int = Field(ge=WAVE1_MIN_CALIBRATION_FAMILIES)
    min_execution_share: float = Field(ge=0.0, lt=1.0)
    h1_min_effect: float = Field(ge=0.0)
    h2_unit: Literal["event", "family"]
    h3_levels: Literal["every_non_vacuous"]
    h1_rungs: dict[Wave1PreregEstate, str]

    @model_validator(mode="after")
    def _family_ordered(self) -> Wave1ConfirmatoryTests:
        ranks = [WAVE1_HYPOTHESES.index(h) for h in self.holm_family]
        if any(a >= b for a, b in pairwise(ranks)):
            raise ValueError(
                f"the Wave-1 Holm family must be in {WAVE1_HYPOTHESES} order, without repeats"
            )
        if "H1" in self.holm_family and not self.h1_rungs:
            raise ValueError("H1 is in the Holm family but h1_rungs names no estate")
        return self


class Wave1Preregistration(_Part):
    """Frozen Stage E4b post-validation preregistration for Wave 1 (AIES)."""

    schema_version: Literal["terraroute-preregistration-wave1/1"] = WAVE1_SCHEMA
    prepared: date
    signed_by: tuple[str, ...] = Field(min_length=1)
    validation_gate: ValidationGate
    holdout_wave1_sha256: str = _Sha256
    estates: tuple[Wave1EstatePin, ...] = Field(min_length=1)
    hypotheses: tuple[Wave1Hypothesis, ...]
    alpha: float = Field(gt=0.0, lt=1.0)
    coverage_levels: tuple[float, ...] = Field(min_length=1)
    metrics: dict[str, float] = Field(min_length=1)
    tolerances: tuple[Wave1ToleranceLevels, ...] = Field(min_length=1)
    scores: Scores
    decision: Wave1DecisionRule
    ladder: Ladder
    split: SplitRule
    analysis: Analysis
    envelope: Wave1EnvelopeSpec
    confirmatory_tests: Wave1ConfirmatoryTests

    @model_validator(mode="after")
    def _consistent(self) -> Wave1Preregistration:
        if tuple(h.id for h in self.hypotheses) != WAVE1_HYPOTHESES:
            raise ValueError(f"Wave-1 hypotheses must be {WAVE1_HYPOTHESES}, in that order")
        h4 = self.hypotheses[WAVE1_HYPOTHESES.index("H4")]
        if not h4.opportunity_check:
            raise ValueError("H4 requires a non-empty opportunity_check")

        levels = self.coverage_levels
        if not 0.0 < levels[0] or not levels[-1] < 1.0 or any(a >= b for a, b in pairwise(levels)):
            raise ValueError("coverage levels must increase strictly between zero and one")
        if not any(math.isclose(1.0 - self.alpha, level) for level in levels):
            raise ValueError("one minus alpha must be a coverage level")

        if "nrmse" not in self.metrics:
            raise ValueError("Wave-1 metrics must define a positive epsilon floor for 'nrmse'")
        for outcome, eps in self.metrics.items():
            if eps <= 0.0:
                raise ValueError(f"metric {outcome!r} epsilon must be strictly positive")

        estate_names = [pin.estate for pin in self.estates]
        if len(set(estate_names)) != len(estate_names):
            raise ValueError("estates must not contain duplicates")
        estate_set = set(estate_names)

        scored = [score.estate for score in self.scores.per_estate]
        graded = [(t.estate, t.outcome) for t in self.tolerances]
        if len(set(scored)) != len(scored) or len(set(graded)) != len(graded):
            raise ValueError("an estate score or tolerance pair is given twice")

        named = {estate for estate, _ in graded} | set(self.ladder.baselines)
        named |= {estate for model in self.ladder.rungs for estate in model.estates}
        named |= set(self.ladder.upper_quantile.estates)
        if named != estate_set or set(scored) != estate_set:
            mismatch = sorted((named | set(scored)) ^ estate_set)
            raise ValueError(
                f"estates {mismatch} disagree across estates, scores, tolerances, and ladder"
            )

        for estate in estate_names:
            estate_tols = [t for t in self.tolerances if t.estate == estate]
            if not any(t.outcome == "nrmse" and t.scale_normalized for t in estate_tols):
                raise ValueError(
                    f"estate {estate!r} must declare a scale-normalized 'nrmse' tolerance grid"
                )
            if len({len(t.levels) for t in estate_tols}) != 1:
                raise ValueError(f"the outcomes of {estate!r} need the same number of levels")

        self._confirmatory_consistent(estate_set)
        return self

    def _confirmatory_consistent(self, estate_set: set[str]) -> None:
        tests = self.confirmatory_tests
        if len(tests.holm_family) > 1 and self.analysis.order != "holm":
            raise ValueError("analysis.order must be holm when the Holm family has several tests")
        if "H4" in tests.holm_family:
            if not self.envelope.in_analysis or self.envelope.model_pin is None:
                raise ValueError(
                    "H4 is in holm_family so envelope.in_analysis must be True with a model_pin"
                )
        rung_names = [rung.name for rung in self.ladder.rungs]
        if len(set(rung_names)) != len(rung_names):
            raise ValueError("the names in ladder.rungs must be unique")

        pinned_models = [
            pin
            for model in (*self.ladder.rungs, self.ladder.upper_quantile)
            for pin in model.saved
        ]
        if self.envelope.model_pin is not None:
            pinned_models.append(self.envelope.model_pin)
        files = [pin.file for pin in pinned_models]
        if len(set(files)) != len(files):
            raise ValueError("a saved model file is pinned twice")

        rungs = {rung.name: rung for rung in self.ladder.rungs}
        for estate, name in tests.h1_rungs.items():
            if estate not in estate_set:
                raise ValueError(f"h1_rungs names {estate!r}, which is not a declared estate")
            rung = rungs.get(name)
            if rung is None or estate not in rung.estates:
                raise ValueError(
                    f"h1_rungs gives {name!r} for {estate!r}, which is not a rung of that estate"
                )
            pinned = sorted(pin.seed for pin in rung.saved if pin.estate == estate)
            if pinned != sorted(rung.seeds):
                raise ValueError(
                    f"rung {name!r} must have exactly one saved model per seed "
                    f"{sorted(rung.seeds)} on {estate!r}, found seeds {pinned}"
                )

    def canonical_json(self) -> str:
        """Sorted-key JSON without whitespace, the exact bytes hashed and frozen."""
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    def sha256(self) -> str:
        """SHA-256 hex digest of :meth:`canonical_json`."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def wave1_preregistration_template(*, holdout_wave1_sha256: str) -> dict[str, object]:
    """Return an unfrozen pre-E4b Wave-1 preregistration template.

    This template is intentionally unfreezable at Stage E0 (``stage='E0'``,
    ``validation_status='pending'``) so numerical ``NRMSE`` tolerances, estate
    checksums, and model pins cannot be fabricated before dev/validation
    completes.
    """
    if not isinstance(holdout_wave1_sha256, str) or len(holdout_wave1_sha256) != 64:
        raise PreregistrationError(
            "holdout_wave1_sha256 must be a 64-character lowercase SHA-256 hex digest"
        )
    return {
        "schema_version": WAVE1_SCHEMA,
        "prepared": None,
        "signed_by": [],
        "validation_gate": {
            "stage": "E0",
            "validation_status": "pending",
            "validation_completed_on": None,
            "validation_summary_sha256": None,
            "calibration_started": False,
        },
        "holdout_wave1_sha256": holdout_wave1_sha256,
        "estates": [
            {
                "estate": product,
                "sha256": None,
                "validation_scale": None,
                "validation_scale_name": "pre_exec_source_std",
                "n_calibration_families": None,
            }
            for product in WAVE1_PRODUCTS
        ],
        "hypotheses": [
            {
                "id": hyp_id,
                "statistic": None,
                "comparison": None,
                "pass_rule": None,
                "opportunity_check": None,
            }
            for hyp_id in WAVE1_HYPOTHESES
        ],
        "alpha": 0.1,
        "coverage_levels": [0.9],
        "metrics": {"nrmse": 1e-8, "conservation_defect_rel": 1e-12},
        "tolerances": [],
        "scores": None,
        "decision": {
            "margin_grid": [0.0, 0.05, 0.1, 0.25, 0.5, 1.0],
            "loss": None,
            "cost_order": ["nearest", "bilinear", "bicubic", "conservative"],
        },
        "ladder": None,
        "split": {"salt": SPLIT_SALT, "fractions": dict(SPLIT_FRACTIONS)},
        "analysis": {
            "order": "holm",
            "bootstrap_unit": "family",
            "bootstrap_resamples": 2000,
            "bootstrap_seed": None,
        },
        "envelope": {
            "in_analysis": True,
            "method": "ledoit_wolf_mahalanobis_plus_ensemble_spread",
            "deterministic_vetoes": [
                "crs_datum_mismatch",
                "unrotated_grid_relative_vector",
            ],
            "model_pin": None,
            "statement": None,
        },
        "confirmatory_tests": {
            "familywise_alpha": 0.05,
            "sided": "one-sided",
            "holm_family": list(WAVE1_HYPOTHESES),
            "coverage_margin": 0.05,
            "risk_margin": 0.05,
            "selective_risk_delta": 0.05,
            "min_families": WAVE1_MIN_CALIBRATION_FAMILIES,
            "min_execution_share": 0.05,
            "h1_min_effect": 0.0,
            "h2_unit": "family",
            "h3_levels": "every_non_vacuous",
            "h1_rungs": {},
        },
    }


def _json_date_default(value: object) -> str:
    if type(value) is date:
        return value.isoformat()
    raise TypeError(f"object of type {type(value).__name__} is not JSON serializable")


def build_wave1_preregistration(values: Mapping[str, object]) -> Wave1Preregistration:
    """Validate and construct an immutable Stage E4b :class:`Wave1Preregistration`.

    Refuses any pre-E4b payload (e.g., ``stage='E0'`` or
    ``validation_status!='completed'``) with :class:`PreregistrationError`.
    """
    gate = values.get("validation_gate") if isinstance(values, Mapping) else None
    if isinstance(gate, Mapping):
        stage = gate.get("stage")
        status = gate.get("validation_status")
        if stage != "E4b":
            raise PreregistrationError(
                f"refusing premature Wave-1 preregistration at stage {stage!r}; "
                "tolerances and pins may only freeze at stage 'E4b' after validation"
            )
        if status != "completed":
            raise PreregistrationError(
                f"refusing Wave-1 preregistration with validation_status={status!r}; "
                "validation must be completed before E4b freeze"
            )
        if gate.get("calibration_started") is True:
            raise PreregistrationError(
                "refusing Wave-1 preregistration after calibration has already started"
            )
    try:
        payload = json.dumps(values, default=_json_date_default, allow_nan=False)
        return Wave1Preregistration.model_validate_json(payload)
    except (TypeError, ValueError, ValidationError) as err:
        raise PreregistrationError(f"invalid Wave-1 E4b preregistration: {err}") from err


def _wave1_saved_model_failures(document: Wave1Preregistration, models_dir: Path) -> list[str]:
    failures: list[str] = []
    for model in (*document.ladder.rungs, document.ladder.upper_quantile):
        for pin in model.saved:
            path = models_dir / pin.file
            label = f"the saved model {pin.file} of {model.name} ({pin.estate}, seed {pin.seed})"
            if not path.is_file():
                failures.append(f"{label} is not under {models_dir}")
            elif hashlib.sha256(path.read_bytes()).hexdigest() != pin.sha256:
                failures.append(f"{label} does not hash to its pinned sha256")
    if document.envelope.model_pin is not None:
        pin = document.envelope.model_pin
        path = models_dir / pin.file
        label = f"the envelope model {pin.file} ({pin.estate}, seed {pin.seed})"
        if not path.is_file():
            failures.append(f"{label} is not under {models_dir}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != pin.sha256:
            failures.append(f"{label} does not hash to its pinned sha256")
    return failures


def cross_check_wave1(
    document: Wave1Preregistration,
    *,
    holdout_dir: str | Path,
    estates_hashes: Mapping[str, str] | None = None,
    models_dir: str | Path | None = None,
) -> None:
    """Refuse a Wave-1 E4b preregistration that disagrees with frozen E0 or artifacts."""
    manifest = load_frozen_wave1(holdout_dir)
    declared_estates = {pin.estate for pin in document.estates}
    allowed_products = set(manifest.products) | set(WAVE1_SYNTHETIC_EXTENDED_ESTATES)
    scores = document.scores
    named_scores = {scores.primary, scores.secondary, scores.comparison}
    named_scores |= {estate.chosen for estate in scores.per_estate}

    checks: dict[str, bool] = {
        "the frozen E0 Wave-1 holdout manifest has another sha256": (
            document.holdout_wave1_sha256 == manifest.sha256()
        ),
        f"declared estates {sorted(declared_estates - allowed_products)} are outside E0 scope": (
            declared_estates <= allowed_products
        ),
        "the split rule is not the loader's": (
            document.split == SplitRule(salt=SPLIT_SALT, fractions=dict(SPLIT_FRACTIONS))
        ),
        f"scores {sorted(named_scores - set(SCORES))} are not among {SCORES}": (
            named_scores <= set(SCORES)
        ),
        f"a unit of a score is not one of {UNITS}": all(
            {score.event_unit, score.family_unit} <= set(UNITS) for score in scores.per_estate
        ),
        "a tolerance names an outcome that has no metric": all(
            tolerance.outcome in document.metrics for tolerance in document.tolerances
        ),
    }

    if estates_hashes is not None:
        for pin in document.estates:
            actual = estates_hashes.get(pin.estate)
            if actual is None:
                checks[f"estate {pin.estate!r} is missing from estates_hashes"] = False
            elif actual != pin.sha256:
                checks[f"estate {pin.estate!r} does not match its pinned sha256"] = False

    for model in (*document.ladder.rungs, document.ladder.upper_quantile):
        resolved = resolve_module(model.module)
        if not resolved.startswith(MODULES):
            checks[f"the module {model.module} of {model.name} is outside {MODULES}"] = False
            continue
        try:
            importlib.import_module(resolved)
        except Exception:  # noqa: BLE001, any import failure refuses freeze
            checks[f"the module {model.module} of {model.name} cannot be imported"] = False

    failed = [message for message, passed in checks.items() if not passed]
    if models_dir is not None:
        failed += _wave1_saved_model_failures(document, Path(models_dir))
    if failed:
        raise PreregistrationError("; ".join(failed))


def freeze_wave1(
    document: Wave1Preregistration,
    directory: str | Path,
    *,
    holdout_dir: str | Path,
    estates_hashes: Mapping[str, str] | None = None,
    models_dir: str | Path | None = None,
) -> Path:
    """Freeze a verified Stage E4b Wave-1 preregistration and its ``.sha256`` once."""
    cross_check_wave1(
        document,
        holdout_dir=holdout_dir,
        estates_hashes=estates_hashes,
        models_dir=models_dir,
    )
    directory = Path(directory)
    path = directory / WAVE1_FILE_NAME
    hash_path = directory / WAVE1_HASH_NAME
    if path.exists() or hash_path.exists():
        raise FileExistsError(
            f"{path} is already frozen; the Wave-1 E4b preregistration is frozen once"
        )
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(document.canonical_json().encode("utf-8"))
    try:
        with hash_path.open("x", encoding="utf-8") as handle:
            handle.write(f"{document.sha256()}  {WAVE1_FILE_NAME}\n")
    except BaseException:
        path.unlink()
        raise
    return path


def load_frozen_wave1_preregistration(directory: str | Path) -> Wave1Preregistration:
    """Load and verify a frozen Stage E4b Wave-1 preregistration."""
    path = Path(directory) / WAVE1_FILE_NAME
    hash_path = Path(directory) / WAVE1_HASH_NAME
    if not path.is_file():
        raise FileNotFoundError(f"no frozen Wave-1 preregistration in {directory}")
    if not hash_path.is_file():
        raise PreregistrationError(f"{hash_path} is missing; the file cannot be verified")
    recorded = hash_path.read_text(encoding="utf-8").split()
    content = path.read_bytes()
    if recorded != [hashlib.sha256(content).hexdigest(), WAVE1_FILE_NAME]:
        raise PreregistrationError(f"{path} does not match its recorded hash")
    document = Wave1Preregistration.model_validate_json(content)
    if document.canonical_json().encode("utf-8") != content:
        raise PreregistrationError(f"{path} is not the canonical JSON of its document")
    return document


__all__ = [
    "FILE_NAME",
    "HASH_NAME",
    "SCHEMA",
    "WAVE1_FILE_NAME",
    "WAVE1_HASH_NAME",
    "WAVE1_HYPOTHESES",
    "WAVE1_MIN_CALIBRATION_FAMILIES",
    "WAVE1_SCHEMA",
    "WAVE1_SYNTHETIC_EXTENDED_ESTATES",
    "ConfirmatoryTests",
    "Preregistration",
    "PreregistrationError",
    "SavedModel",
    "ValidationGate",
    "Wave1ConfirmatoryTests",
    "Wave1DecisionRule",
    "Wave1EnvelopeSpec",
    "Wave1EstatePin",
    "Wave1Hypothesis",
    "Wave1PreregEstate",
    "Wave1Preregistration",
    "Wave1ToleranceLevels",
    "build_wave1_preregistration",
    "cross_check",
    "cross_check_wave1",
    "freeze",
    "freeze_wave1",
    "load_frozen",
    "load_frozen_wave1_preregistration",
    "wave1_preregistration_template",
]
