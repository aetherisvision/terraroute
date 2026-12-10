"""Phase 0: the held-out set for the redesigned study, frozen and hashed.

The September 2026 test split has been opened three times, so its rows are
development data. The redesigned study's claims rest on a fresh held-out
set, declared here before any estate is built (training data plan, Section
7.5; publication plan, Section 4.1):

* whole regions: the eight proposed MRMS windows chosen by a fixed rule
  (``windows.held_out_window_names``);
* a whole year: 2026, for every Tier B product;
* whole Tier A parameter ranges the worked examples never drew;
* an external test: the published MIRA and CERFACS metric tables.

Freezing writes the manifest once, with the SHA-256 of its canonical JSON
beside it, and never overwrites. The record grows only by amendment: each
later manifest carries the next sequence number and the hash of the one
before it, and may only add (the Tier A ranges are added this way at Phase
2 by :func:`proposed_amendment`, before any draw). The owner signs
off on each by reviewing and committing its two files; after that,
:func:`load_frozen` verifies every hash and link on every load, and every
estate builder asks :class:`HoldoutGuard` before it
crops a window, takes a time span or draws a Tier A parameter. The guard
fails closed: held-out data raise :class:`HeldOutDataError`, and so does a
request the guard cannot judge (a draw that omits a held-out parameter, a
NaN, a naive timestamp, a registry that drifted from the frozen windows).

Rubric element: Model/Pipeline Design and Building.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.windows import held_out_window_names, proposed_windows

SCHEMA = "terraroute-holdout/1"
MANIFEST_NAME = "holdout-manifest.json"
HASH_NAME = MANIFEST_NAME + ".sha256"


def manifest_name(sequence: int) -> str:
    """``holdout-manifest.json`` for the first, ``holdout-manifest.<n>.json`` after."""
    return MANIFEST_NAME if sequence == 1 else f"holdout-manifest.{sequence}.json"

# Strict: a manifest that only verifies after type coercion (a year written
# as "2026") is not the record that was frozen.
_STRICT = ConfigDict(extra="forbid", frozen=True, strict=True)


class HeldOutDataError(RuntimeError):
    """Raised when a builder asks for data the frozen held-out set reserves."""


class HeldOutRange(BaseModel):
    """A Tier A generator parameter range, lower bound open, upper bound closed."""

    model_config = _STRICT

    parameter: str = Field(min_length=1)
    low_exclusive: float
    high_inclusive: float
    note: str = ""

    @model_validator(mode="after")
    def _ordered(self) -> HeldOutRange:
        if self.low_exclusive >= self.high_inclusive:
            raise ValueError("low_exclusive must be smaller than high_inclusive")
        return self

    def contains(self, value: float) -> bool:
        return self.low_exclusive < value <= self.high_inclusive


class HeldOutYear(BaseModel):
    """A held-out calendar year (UTC); ``products=None`` means every product."""

    model_config = _STRICT

    year: int
    products: tuple[str, ...] | None = None

    def covers(self, product: str) -> bool:
        return self.products is None or product in self.products


class ExternalTest(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1)
    doi: str = Field(min_length=1)
    scope: str = Field(min_length=1)


class HoldoutManifest(BaseModel):
    """Everything the redesigned study holds out, as one immutable record."""

    model_config = _STRICT

    schema_version: Literal["terraroute-holdout/1"] = SCHEMA
    sequence: int = Field(default=1, ge=1)
    previous_sha256: str | None = None
    prepared: str = Field(description="ISO date the manifest was drafted")
    region_rule: str = ""
    regions: tuple[SpatialWindow, ...] = ()
    years: tuple[HeldOutYear, ...] = ()
    tier_a_ranges: tuple[HeldOutRange, ...] = ()
    external_tests: tuple[ExternalTest, ...] = ()
    notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> HoldoutManifest:
        names = [w.region for w in self.regions]
        if len(set(names)) != len(names):
            raise ValueError("held-out regions must be distinct")
        if (self.sequence == 1) != (self.previous_sha256 is None):
            raise ValueError("only the first manifest has no previous_sha256")
        return self

    def canonical_json(self) -> str:
        """Sorted-key, whitespace-free JSON; the bytes the hash is taken of."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True,
                          separators=(",", ":"), ensure_ascii=False)

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def proposed_manifest(prepared: str = "2026-10-23") -> HoldoutManifest:
    """The held-out set the two plans recommend, for review before freezing.

    The Tier A ranges are not frozen here: they are added by an amendment
    at Phase 2 (:func:`proposed_amendment`), once the generator's
    parameters exist and before any draw. 2026 is held out for every
    product (owner's decision, 2026-10-23), gaps accepted.
    """
    windows = proposed_windows()
    return HoldoutManifest(
        prepared=prepared,
        region_rule=("Sort the 24 proposed 1-degree MRMS windows by longitude and hold out "
                     "every third, starting from the third (fixed before any fetch)."),
        regions=tuple(windows[name] for name in held_out_window_names()),
        years=(HeldOutYear(year=2026),),
        external_tests=(
            ExternalTest(name="MIRA metric tables", doi="10.5281/zenodo.5518065",
                         scope="Rows whose method TerraRoute implements (first-order "
                               "conservative); every MIRA field and table stays out of "
                               "training. Needs spherical and unstructured operators."),
            ExternalTest(name="CERFACS regridding benchmark metric tables",
                         doi="10.5281/zenodo.5343166",
                         scope="Rows for nearest, bilinear and first-order conservative; "
                               "predicted before each table is opened."),
        ),
        notes=(
            "The September 2026 test split was opened three times; its rows are "
            "development data, not part of this held-out set.",
            "The worked examples' MIRA 2 to 1 degree regular-grid case is development "
            "data and is disclosed as such.",
            "2026 is held out for every product, gaps accepted: MRMS 2026 is available "
            "only up to the confirmatory run (late November), and IMERG Final for 2026 "
            "is not yet produced (about 11 months' latency), so the capstone has no "
            "held-out-year IMERG cases.",
            "The 13 September region-seasons that were frozen calibration or test "
            "families are development data and may be used for training.",
            "Tier A parameter ranges are added by amendment at Phase 2, before any "
            "draw; the worked examples drew spectral slope beta from 1 to 5, so that "
            "range is development data.",
        ),
    )


def amend(previous: HoldoutManifest, prepared: str, **additions) -> HoldoutManifest:
    """The next manifest in the chain, carrying only what it adds."""
    return HoldoutManifest(sequence=previous.sequence + 1, previous_sha256=previous.sha256(),
                           prepared=prepared, **additions)


TIER_A_PARAMETERS: tuple[str, ...] = ("spectral_slope_beta", "anisotropy", "wet_fraction",
                                      "latitude_center_deg", "source_cell_deg")


def proposed_amendment(previous: HoldoutManifest, prepared: str = "2026-11-10") -> HoldoutManifest:
    """The Phase 2 amendment: the Tier A ranges of the spectral generator.

    Each held-out range starts where its development range ends, so the
    confirmatory run tests extrapolation in parameter space by a stated
    margin (training data plan 7.5, publication plan 4.1). The five
    parameters are the ones every draw of ``study.estates.tier_a_spectral``
    states; a generator that omits one is refused by the guard. The notes
    carry the disclosures the Phase 0 review asked for.
    """
    ranges = (
        HeldOutRange(parameter="spectral_slope_beta", low_exclusive=5.0, high_inclusive=6.0,
                     note="development draws 1 to 5, the range the worked examples swept; "
                          "smoother fields than any seen in training"),
        HeldOutRange(parameter="anisotropy", low_exclusive=2.0, high_inclusive=4.0,
                     note="development draws 0.5 to 2; the meridional to zonal scale ratio "
                          "of the modes"),
        HeldOutRange(parameter="wet_fraction", low_exclusive=0.1, high_inclusive=0.3,
                     note="development draws 0.3 to 1, the share of the domain above zero "
                          "(1 is a field with no zeros); drier fields than any in training"),
        HeldOutRange(parameter="latitude_center_deg", low_exclusive=50.0, high_inclusive=65.0,
                     note="development draws 25 to 50, the band of the MRMS windows; the "
                          "conservative operator's great-circle leak grows poleward"),
        HeldOutRange(parameter="source_cell_deg", low_exclusive=0.25, high_inclusive=1.0,
                     note="development draws 0.01 to 0.25, the MRMS and IMERG lattices and "
                          "coarser; the sagitta bound grows with cell size"),
    )
    notes = (
        "Every Tier A draw states all five parameters; a draw that omits one is refused "
        "(HoldoutGuard.check_tier_a). The September 2026 generator's four families and the "
        "worked examples' spectral slope sweep from 1 to 5 are development data and are not "
        "drawn for the redesigned study.",
        "Each held-out range starts where its development range ends, so the confirmatory run "
        "tests extrapolation in parameter space by a stated margin, as the training data plan "
        "(7.5) and the publication plan (4.1) ask.",
        "Edge-to-edge separation of each held-out window from its nearest window on the "
        "training side, among the 16 proposed training windows and the 8 September windows "
        "(Fable review of the Phase 0 proposal, 2026-11-08, revised 2026-11-10): "
        "lower-michigan-thumb 105 km from michigan, interior-maine 182 km from "
        "northeast-coast (September), south-florida 189 km from central-florida, tennessee "
        "218 km from southeast (September), minnesota 329 km from nebraska, northern-rockies "
        "342 km from montana-plains, new-mexico 350 km from west-texas, south-texas 420 km "
        "from west-texas. Three held-out windows lie within 200 km of such a window. The "
        "held-out regions are unseen ground, not unseen weather.",
    )
    return amend(previous, prepared, tier_a_ranges=ranges, notes=notes)


def load_chain(directory: str | Path) -> list[HoldoutManifest]:
    """Every frozen manifest in order, each verified against its hash and its link."""
    directory = Path(directory)
    chain: list[HoldoutManifest] = []
    while (directory / manifest_name(len(chain) + 1)).is_file():
        sequence = len(chain) + 1
        path = directory / manifest_name(sequence)
        manifest = HoldoutManifest.model_validate_json(path.read_text(encoding="utf-8"))
        hash_path = path.with_name(path.name + ".sha256")
        if not hash_path.is_file():
            raise HeldOutDataError(f"{hash_path} is missing; the manifest cannot be verified")
        if manifest.sha256() != hash_path.read_text(encoding="utf-8").strip():
            raise HeldOutDataError(f"{path} does not match its recorded hash")
        if manifest.sequence != sequence:
            raise HeldOutDataError(f"{path} carries sequence {manifest.sequence}")
        if sequence > 1 and manifest.previous_sha256 != chain[-1].sha256():
            raise HeldOutDataError(f"{path} does not link to the manifest before it")
        chain.append(manifest)
    if not chain:
        raise FileNotFoundError(f"no frozen held-out manifest in {directory}")
    # Fail closed on a broken chain: a manifest or hash file beyond the last
    # consecutive sequence (a gap, or an orphan left by a deleted link) would
    # otherwise be silently dropped, and with it the restrictions it added.
    expected = {manifest_name(s) for s in range(1, len(chain) + 1)}
    expected |= {name + ".sha256" for name in expected}
    strays = sorted(p.name for p in directory.glob("holdout-manifest*") if p.name not in expected)
    if strays:
        raise HeldOutDataError(
            f"{directory} holds manifest files outside the verified chain of "
            f"{len(chain)}: {strays}; the chain has a gap or an orphaned file")
    return chain


def write_manifest(manifest: HoldoutManifest, directory: str | Path) -> Path:
    """Freeze one manifest of the chain: written once, never overwritten."""
    directory = Path(directory)
    path = directory / manifest_name(manifest.sequence)
    hash_path = path.with_name(path.name + ".sha256")
    if path.exists() or hash_path.exists():
        raise FileExistsError(f"{path} is already frozen; a held-out manifest is frozen once")
    if manifest.sequence > 1:
        chain = load_chain(directory)
        if len(chain) != manifest.sequence - 1 or manifest.previous_sha256 != chain[-1].sha256():
            raise HeldOutDataError("an amendment must follow the latest frozen manifest")
    elif (directory / MANIFEST_NAME).exists():
        raise FileExistsError(f"{directory} already holds a first manifest")
    directory.mkdir(parents=True, exist_ok=True)
    # Exclusive creation ("x"): two freezers that both passed the existence
    # check above cannot overwrite each other's record; the second gets
    # FileExistsError from the OS instead.
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True,
                                ensure_ascii=False) + "\n")
    with hash_path.open("x", encoding="utf-8") as handle:
        handle.write(manifest.sha256() + "\n")
    return path


def merge(chain: list[HoldoutManifest]) -> HoldoutManifest:
    """The held-out set the whole chain declares: the union of its additions."""
    first = chain[0]
    return HoldoutManifest(
        prepared=chain[-1].prepared, region_rule=first.region_rule,
        regions=tuple(w for m in chain for w in m.regions),
        years=tuple(y for m in chain for y in m.years),
        tier_a_ranges=tuple(r for m in chain for r in m.tier_a_ranges),
        external_tests=tuple(t for m in chain for t in m.external_tests),
        notes=tuple(n for m in chain for n in m.notes),
    )


def load_frozen(directory: str | Path) -> HoldoutManifest:
    """The verified, merged held-out set of every frozen manifest in ``directory``.

    Hashes are of each manifest's canonical JSON, not of the files' bytes,
    so they are checked with this function (or ``terraroute-holdout
    --verify``), not with ``shasum``.
    """
    return merge(load_chain(directory))


def _overlap(a: SpatialWindow, b: SpatialWindow) -> bool:
    """Do two windows share ground? ``SpatialWindow`` accepts longitudes in
    both the -180..180 and 0..360 conventions, so 261..262 and -99..-98 are
    the same box; longitudes are compared modulo 360 by also testing ``a``
    shifted a full turn either way (windows never wrap, so one shift suffices)."""
    if not (a.lat_min < b.lat_max and b.lat_min < a.lat_max):
        return False
    return any(a.lon_min + shift < b.lon_max and b.lon_min < a.lon_max + shift
               for shift in (0.0, 360.0, -360.0))


class HoldoutGuard:
    """The check every estate builder calls; it fails closed."""

    def __init__(self, manifest: HoldoutManifest) -> None:
        self.manifest = manifest
        # The registry must still describe the frozen windows exactly; a
        # moved centre would let a training window drift onto held-out ground.
        registry = proposed_windows()
        for frozen in manifest.regions:
            if registry.get(frozen.region) != frozen:
                raise HeldOutDataError(
                    f"window registry drifted from the frozen manifest at {frozen.region!r}")

    def check_window(self, window: SpatialWindow) -> None:
        """Refuse a held-out window by name, or any window overlapping one."""
        for held in self.manifest.regions:
            if window.region == held.region or _overlap(window, held):
                raise HeldOutDataError(f"window {window.region!r} touches held-out "
                                       f"window {held.region!r}")

    def check_time(self, product: str, start: datetime, end: datetime | None = None) -> None:
        """Refuse a time span (an instant, or an accumulation from start to end)
        that reaches into a held-out year for this product."""
        end = start if end is None else end
        for t in (start, end):
            if not isinstance(t, datetime) or t.tzinfo is None or t.utcoffset() is None:
                raise HeldOutDataError("times must be timezone-aware datetimes (UTC)")
        first, last = start.astimezone(UTC), end.astimezone(UTC)
        if last < first:
            raise HeldOutDataError("the span ends before it starts")
        for held in self.manifest.years:
            if held.covers(product) and first.year <= held.year <= last.year:
                raise HeldOutDataError(f"{product} {first.isoformat()} to {last.isoformat()} "
                                       f"reaches into held-out year {held.year}")

    def check_tier_a(self, parameters: Mapping[str, float]) -> None:
        """Refuse a draw in a held-out range, or one that omits a held-out parameter."""
        for held in self.manifest.tier_a_ranges:
            if held.parameter not in parameters:
                raise HeldOutDataError(f"draw does not state {held.parameter!r}; every "
                                       "held-out parameter must be present")
            value = float(parameters[held.parameter])
            if math.isnan(value):
                raise HeldOutDataError(f"{held.parameter} is NaN")
            if held.contains(value):
                raise HeldOutDataError(f"{held.parameter}={value} lies in a held-out range")


_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


class ConfirmatoryGuard(HoldoutGuard):
    """The guard of the one confirmatory build, which admits only held-out cases.

    The builders ask about a window and a span in two calls, and a span
    cannot be judged without its window, so the guard is bound to one
    registered window by :meth:`for_window`. An unbound guard refuses every
    window and every span.
    """

    def __init__(
        self,
        manifest: HoldoutManifest,
        preregistration_sha256: str,
        *,
        window: SpatialWindow | None = None,
    ) -> None:
        super().__init__(manifest)
        if not isinstance(preregistration_sha256, str) or not _SHA256_HEX.fullmatch(
            preregistration_sha256
        ):
            raise HeldOutDataError(
                "the preregistration hash must be 64 lowercase hexadecimal characters"
            )
        if window is not None and proposed_windows().get(window.region) != window:
            raise HeldOutDataError(
                f"window {window.region!r} is not one of the registered study windows"
            )
        self.preregistration_sha256 = preregistration_sha256
        self.window = window

    def for_window(self, window: SpatialWindow) -> ConfirmatoryGuard:
        """A new guard bound to one of the 24 registered windows, bounds exact."""
        return ConfirmatoryGuard(self.manifest, self.preregistration_sha256, window=window)

    def _bound(self) -> SpatialWindow:
        if self.window is None:
            raise HeldOutDataError("the confirmatory guard is not bound to a window")
        return self.window

    def check_window(self, window: SpatialWindow) -> None:
        """Refuse every window but the one this guard is bound to."""
        if window != self._bound():
            raise HeldOutDataError(
                f"window {window.region!r} is not the window this guard is bound to"
            )

    def check_time(self, product: str, start: datetime, end: datetime | None = None) -> None:
        """Refuse a span that crosses the edge of a held-out year, and a span
        outside every held-out year unless the bound window is held out."""
        bound = self._bound()
        end = start if end is None else end
        for t in (start, end):
            if not isinstance(t, datetime) or t.tzinfo is None or t.utcoffset() is None:
                raise HeldOutDataError("times must be timezone-aware datetimes (UTC)")
        first, last = start.astimezone(UTC), end.astimezone(UTC)
        if last < first:
            raise HeldOutDataError("the span ends before it starts")
        span = f"{product} {first.isoformat()} to {last.isoformat()}"
        in_held_out_year = False
        for held in self.manifest.years:
            if not held.covers(product):
                continue
            inside = first.year == last.year == held.year
            if first.year <= held.year <= last.year and not inside:
                raise HeldOutDataError(f"{span} crosses the edge of held-out year {held.year}")
            in_held_out_year = in_held_out_year or inside
        if not in_held_out_year and bound.region not in {w.region for w in self.manifest.regions}:
            raise HeldOutDataError(
                f"{span} is development data for training window {bound.region!r}"
            )

    def check_tier_a(self, parameters: Mapping[str, float]) -> None:
        """Refuse a draw that omits a held-out parameter or lies in no held-out range."""
        held_out = False
        for held in self.manifest.tier_a_ranges:
            if held.parameter not in parameters:
                raise HeldOutDataError(
                    f"draw does not state {held.parameter!r}; every "
                    "held-out parameter must be present"
                )
            value = float(parameters[held.parameter])
            if math.isnan(value):
                raise HeldOutDataError(f"{held.parameter} is NaN")
            held_out = held_out or held.contains(value)
        if not held_out:
            raise HeldOutDataError("no parameter of the draw lies in a held-out range")
