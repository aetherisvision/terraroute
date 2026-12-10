"""``terraroute-estates``: build the estates from the frozen held-out chain.

Every subcommand loads the frozen chain from ``--holdout-dir`` with
:func:`load_frozen` and refuses to run without it; there is no flag that
substitutes the proposal (``notes/estates-spec-2026-11-08.md``, Sections 2
and 5.6). ``tier-a`` further needs the chain to hold Tier A ranges, which
:class:`SpectralGenerator` enforces.

Subcommands: ``tier-a`` (the spectral generator), ``mrms`` (wet-hour
discovery and cases for named or custom windows), ``imerg`` (Harmony
subsets for every day of a range) and ``verify-stations`` (one archive day
per registered station, the live check ``windows.py`` requires, behind the
same window and time guard as the builders).

``--confirmatory SHA256`` turns the build to the held-out estates of the one
confirmatory run. ``SHA256`` is the SHA-256 of the frozen preregistration, as
64 lowercase hexadecimal characters. The guard then admits only held-out
windows, the held-out year and held-out stations, the export is stamped with
that hash, and ``--out`` may not lie beside a development export.
``tier-a`` then needs ``--held-out-parameters``, the parameters it draws from
their frozen held-out ranges while the others keep their development ranges.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

from terraroute.data.contract import SweepManifest
from terraroute.data.products.asos import discover_wet_hours
from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.imerg import EarthdataAuthRequired
from terraroute.data.products.pilot import TIERB_STATIONS
from terraroute.data.products.windows import CURRENT_WINDOWS, proposed_windows
from terraroute.study.estates.cases import EstateCase, Geometry
from terraroute.study.estates.imerg_harmony import (
    IMERG_GEOMETRIES,
    HarmonyError,
    cases_for_day,
)
from terraroute.study.estates.mrms_scaleup import (
    HELD_OUT_STATIONS,
    MRMS_GEOMETRIES,
    SCALEUP_STATIONS,
    cases_for_hour,
    discover,
)
from terraroute.study.estates.mrms_scaleup import PRODUCT as MRMS_PRODUCT
from terraroute.study.estates.tier_a_spectral import SpectralGenerator, held_out_ranges
from terraroute.study.estates.writer import EstateWriter
from terraroute.study.holdout import (
    TIER_A_PARAMETERS,
    ConfirmatoryGuard,
    HeldOutDataError,
    HoldoutGuard,
    load_frozen,
)

STATION_CHECK_DAY = date(2025, 6, 1)
"""One archived day every routine ASOS station reports; zero rows means the station or its
coverage is wrong, not a dry day (asos.discover_wet_hours)."""


def parse_geometry(label: str) -> Geometry:
    """``shifted``, ``reconstruction-f<k>`` or ``unnested-<k>to<c>`` back to a Geometry."""
    if label == "shifted":
        return Geometry("shifted")
    if label.startswith("reconstruction-f"):
        return Geometry("reconstruction", factor=int(label.removeprefix("reconstruction-f")))
    if label.startswith("unnested-") and "to" in label:
        factor, coarse = label.removeprefix("unnested-").split("to", 1)
        return Geometry("unnested", factor=int(factor), coarse_cells=int(coarse))
    raise argparse.ArgumentTypeError(f"unknown geometry {label!r}")


def parse_window(spec: str) -> SpatialWindow:
    """A registered window name, or ``region:lat_min:lat_max:lon_min:lon_max``."""
    registry = proposed_windows()
    registry.update({window.region: window for window in CURRENT_WINDOWS})
    if spec in registry:
        return registry[spec]
    parts = spec.split(":")
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(
            f"{spec!r} is neither a registered window nor region:lat_min:lat_max:lon_min:lon_max"
        )
    region, *bounds = parts
    lat_min, lat_max, lon_min, lon_max = (float(value) for value in bounds)
    return SpatialWindow(
        region=region, lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max
    )


def _station_for(window: SpatialWindow, override: str | None, confirmatory: bool = False) -> str:
    if override:
        return override
    # The confirmatory build also takes the training windows, for the held-out year.
    for stations in (HELD_OUT_STATIONS, SCALEUP_STATIONS) if confirmatory else (SCALEUP_STATIONS,):
        if window.region in stations:
            return stations[window.region].id
    for registered, station in TIERB_STATIONS.items():
        if registered == window:
            return station
    raise SystemExit(f"no registered station for window {window.region!r}; pass --station")


def _days(start: date, end: date) -> list[date]:
    if end < start:
        raise SystemExit("--end is before --start")
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def _refuse_out_beside_development(out: Path) -> None:
    for ancestor in out.resolve().parents:
        for manifest in sorted(ancestor.glob("*/manifest.json")):
            try:
                stamp = SweepManifest.model_validate_json(manifest.read_bytes()).confirmatory
            except (OSError, ValueError):
                stamp = None
            if stamp is None and manifest.with_name("labels.arrow").is_file():
                raise HeldOutDataError(
                    f"--out lies under {ancestor}, which holds the development export "
                    f"{manifest.parent.name}"
                )


def _write(
    out: Path,
    cases: list[EstateCase],
    *,
    sweep_id: str,
    generator: str,
    seed: int,
    preregistration_sha256: str | None,
    tier_a_held_out_parameters: Sequence[str] = (),
) -> int:
    if not cases:
        print("no cases to write", file=sys.stderr)
        return 1
    writer = EstateWriter(
        out,
        sweep_id=sweep_id,
        generator=generator,
        seed=seed,
        preregistration_sha256=preregistration_sha256,
        tier_a_held_out_parameters=tier_a_held_out_parameters,
    )
    export = writer.write(cases)
    print(f"{export}: {len(cases)} cases, {len(cases) * len(writer.methods)} rows")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="terraroute-estates", description="Build the redesigned study's estates."
    )
    parser.add_argument(
        "--holdout-dir",
        default="data/holdout",
        metavar="DIR",
        help="the frozen held-out chain (default data/holdout)",
    )
    parser.add_argument(
        "--confirmatory",
        metavar="SHA256",
        help="build held-out estates for the confirmatory run, stamped with this SHA-256 "
        "of the frozen preregistration (64 lowercase hexadecimal characters)",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    tier_a = commands.add_parser("tier-a", help="the continuous spectral generator")
    tier_a.add_argument("--out", required=True, type=Path)
    tier_a.add_argument("--events", type=int, default=2000)
    tier_a.add_argument("--seed", type=int, default=0)
    tier_a.add_argument("--sweep-id", default="estates-tier-a-spectral")
    tier_a.add_argument(
        "--held-out-parameters",
        nargs="+",
        choices=TIER_A_PARAMETERS,
        help="with --confirmatory, the parameters drawn from their frozen held-out ranges",
    )

    for name, default_geometries in (("mrms", MRMS_GEOMETRIES), ("imerg", IMERG_GEOMETRIES)):
        product = commands.add_parser(name, help=f"{name} cases for windows and a date range")
        product.add_argument("--out", required=True, type=Path)
        product.add_argument("--cache", required=True, type=Path)
        product.add_argument("--windows", required=True, nargs="+", type=parse_window)
        product.add_argument("--start", required=True, type=date.fromisoformat)
        product.add_argument("--end", required=True, type=date.fromisoformat)
        product.add_argument(
            "--geometries", nargs="+", type=parse_geometry, default=list(default_geometries)
        )
        product.add_argument("--sweep-id", default=f"estates-{name}")
        if name == "mrms":
            product.add_argument("--station", help="ASOS station for every window given")
            product.add_argument("--min-precip-in", type=float, default=0.01)

    verify = commands.add_parser("verify-stations", help="one archive day per registered station")
    verify.add_argument("--cache", type=Path, help="unused; kept for a uniform invocation")

    args = parser.parse_args(argv)
    try:
        guard = HoldoutGuard(load_frozen(args.holdout_dir))
    except FileNotFoundError:
        print(
            f"no frozen held-out manifest in {args.holdout_dir}; freeze it first with "
            "terraroute-holdout --freeze",
            file=sys.stderr,
        )
        return 1

    confirmatory = args.confirmatory is not None
    sha = args.confirmatory
    try:
        if confirmatory:
            guard = ConfirmatoryGuard(guard.manifest, sha)
            if args.command != "verify-stations":
                _refuse_out_beside_development(args.out)
        bind = guard.for_window if confirmatory else (lambda window: guard)
        if args.command == "tier-a":
            held_out = sorted(args.held_out_parameters or [])
            if bool(held_out) != confirmatory:
                raise HeldOutDataError(
                    "tier-a needs --held-out-parameters with --confirmatory and refuses it without"
                )
            ranges = held_out_ranges(guard.manifest, held_out)
            if confirmatory and args.seed == 0:
                # Seed 0 drew the development estate, and the same stream would pair the two.
                raise HeldOutDataError("give the held-out draw its own --seed, other than 0")
            generator = SpectralGenerator(guard, args.seed, ranges=ranges)
            return _write(
                args.out,
                generator.cases(args.events),
                sweep_id=args.sweep_id,
                generator="terraroute.study.estates.tier_a_spectral",
                seed=args.seed,
                preregistration_sha256=sha,
                tier_a_held_out_parameters=held_out,
            )
        if args.command == "mrms":
            cases: list[EstateCase] = []
            for window in args.windows:
                bound = bind(window)
                station = _station_for(window, args.station, confirmatory)
                hours = discover(
                    bound, window, station, args.start, args.end, min_precip_in=args.min_precip_in
                )
                print(f"{window.region}: {len(hours)} wet hours at {station}")
                for hour in hours:
                    cases.extend(
                        cases_for_hour(bound, window, hour, args.cache, geometries=args.geometries)
                    )
            return _write(
                args.out,
                cases,
                sweep_id=args.sweep_id,
                generator="terraroute.study.estates.mrms_scaleup",
                seed=0,
                preregistration_sha256=sha,
            )
        if args.command == "imerg":
            cases = []
            for window in args.windows:
                bound = bind(window)
                for day in _days(args.start, args.end):
                    cases.extend(
                        cases_for_day(bound, window, day, args.cache, geometries=args.geometries)
                    )
            return _write(
                args.out,
                cases,
                sweep_id=args.sweep_id,
                generator="terraroute.study.estates.imerg_harmony",
                seed=0,
                preregistration_sha256=sha,
            )
        registry = proposed_windows()
        failures = 0
        for name, station in (HELD_OUT_STATIONS if confirmatory else SCALEUP_STATIONS).items():
            bound = bind(registry[name])
            bound.check_time(
                MRMS_PRODUCT,
                datetime.combine(STATION_CHECK_DAY, time.min, tzinfo=UTC),
                datetime.combine(STATION_CHECK_DAY, time.max, tzinfo=UTC),
            )
            bound.check_window(registry[name])
            try:
                hours = discover_wet_hours(station.id, STATION_CHECK_DAY, STATION_CHECK_DAY)
            except Exception as error:  # noqa: BLE001
                failures += 1
                print(f"{name}: {station.id} failed: {error}", file=sys.stderr)
                continue
            print(
                f"{name}: {station.id} answered for {STATION_CHECK_DAY}, "
                f"{len(hours)} wet observations"
            )
        return 1 if failures else 0
    except HeldOutDataError as error:
        print(f"refused by the held-out guard: {error}", file=sys.stderr)
        return 1
    except (EarthdataAuthRequired, HarmonyError) as error:
        print(str(error), file=sys.stderr)
        return 1
