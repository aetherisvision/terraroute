"""Rebuild the tiny binary product fixtures from documented scientific content.

The checked-in containers make the ingestion tests course-safe and offline, but
opaque binary files are only reproducible when their construction is preserved.
This module records that construction and compares decoder-visible content; HDF5,
gzip, and GRIB encoders may legitimately produce different container bytes.
"""

from __future__ import annotations

import argparse
import gzip
import io
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import eccodes
import h5py
import numpy as np
import xarray as xr

from terraroute.data.products.imerg import decode_imerg
from terraroute.data.products.mrms import decode_mrms

FIXTURE_DIRECTORY = Path(__file__).resolve().parent
IMERG_FIXTURE_NAME = "imerg_daily_v07_tiny.nc4"
MRMS_FIXTURE_NAME = "mrms_qpe_tiny.grib2.gz"

IMERG_FILL_VALUE = np.float32(-9999.9)
MRMS_MISSING_SENTINEL = -999.0

Decoder = Callable[[bytes], xr.DataArray]


class FixtureGenerationError(RuntimeError):
    """A fixture container could not be constructed or written."""


class FixtureMismatchError(AssertionError):
    """Generated content differs from the checked-in decoder-visible fixture."""


def generate_imerg_fixture(destination: str | Path) -> Path:
    """Write the tiny IMERG HDF5 fixture with its native ``time,lon,lat`` order.

    Keeping the producer's nonstandard axis order and fill attributes is
    intentional: the sample exists to exercise the decoder's orientation and
    missing-value handling, not merely to store a convenient array.
    """

    destination = Path(destination)
    lat = np.array([34.95, 35.05, 35.15], dtype=np.float32)
    lon = np.array([-100.15, -100.05, -99.95, -99.85], dtype=np.float32)
    precipitation = np.array(
        [
            [
                [0.0, 1.0, 2.0],
                [3.0, IMERG_FILL_VALUE, 5.0],
                [6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0],
            ]
        ],
        dtype=np.float32,
    )

    try:
        buffer = io.BytesIO()
        with h5py.File(buffer, "w") as handle:
            grid = handle.create_group("Grid")
            grid.create_dataset("lat", data=lat)
            grid.create_dataset("lon", data=lon)
            data = grid.create_dataset("precipitation", data=precipitation)
            data.attrs["DimensionNames"] = "time,lon,lat"
            data.attrs["_FillValue"] = IMERG_FILL_VALUE
            data.attrs["missing_value"] = IMERG_FILL_VALUE
            data.attrs["units"] = "mm/day"
            data.attrs["long_name"] = "Tiny IMERG daily precipitation"

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(buffer.getvalue())
    except (OSError, TypeError, ValueError) as exc:
        raise FixtureGenerationError(f"could not generate IMERG fixture at {destination}") from exc
    return destination


def generate_mrms_fixture(destination: str | Path) -> Path:
    """Write the gzipped one-message MRMS GRIB2 fixture via ecCodes.

    The grid keys retain the decoded source geometry: four 1-degree longitudes
    in the GRIB-native 0..360 convention and three north-to-south latitude rows.
    The ordinary negative value is deliberate because MRMS QPE uses negative
    values as missing sentinels and the package decoder must turn it into NaN.
    """

    destination = Path(destination)
    handle = None
    try:
        handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        if handle is None:
            raise FixtureGenerationError("ecCodes did not create the regular_ll_sfc_grib2 sample")

        # These keys were recovered from the checked-in single-message fixture.
        # Explicitly recording even metadata that normalization later drops keeps
        # the synthetic message's product definition unambiguous and rerunnable.
        keys: dict[str, int | float | str] = {
            "discipline": 0,
            "centre": 98,
            "subCentre": 0,
            "tablesVersion": 4,
            "localTablesVersion": 0,
            "significanceOfReferenceTime": 1,
            "dataDate": 20240824,
            "dataTime": 1200,
            "productionStatusOfProcessedData": 0,
            "typeOfProcessedData": 2,
            "gridDefinitionTemplateNumber": 0,
            "Ni": 4,
            "Nj": 3,
            "latitudeOfFirstGridPointInDegrees": 40.0,
            "longitudeOfFirstGridPointInDegrees": 255.0,
            "latitudeOfLastGridPointInDegrees": 38.0,
            "longitudeOfLastGridPointInDegrees": 258.0,
            "resolutionAndComponentFlags": 48,
            "iDirectionIncrementInDegrees": 1.0,
            "jDirectionIncrementInDegrees": 1.0,
            "scanningMode": 0,
            "productDefinitionTemplateNumber": 8,
            "parameterCategory": 1,
            "parameterNumber": 8,
            "typeOfGeneratingProcess": 0,
            "backgroundProcess": 255,
            "generatingProcessIdentifier": 128,
            "hoursAfterDataCutoff": 0,
            "minutesAfterDataCutoff": 0,
            "indicatorOfUnitOfTimeRange": 1,
            "forecastTime": 0,
            "typeOfFirstFixedSurface": 1,
            "typeOfStatisticalProcessing": 1,
            "lengthOfTimeRange": 1,
            "indicatorOfUnitForTimeRange": 1,
            "bitmapPresent": 0,
            "missingValue": 9999.0,
            "packingType": "grid_simple",
            "bitsPerValue": 24,
        }
        for key, value in keys.items():
            eccodes.codes_set(handle, key, value)

        # GRIB scanningMode=0 stores rows west-to-east, north-to-south.  Thus
        # the decoder's ascending-latitude result is the vertical reversal of
        # these source values, with the -999 sentinel at (lat=39, lon=256).
        values = np.arange(12, dtype=np.float64)
        values[5] = MRMS_MISSING_SENTINEL
        eccodes.codes_set_values(handle, values)
        message = eccodes.codes_get_message(handle)

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(gzip.compress(message, mtime=0))
    except FixtureGenerationError:
        raise
    except (eccodes.CodesInternalError, OSError, TypeError, ValueError) as exc:
        raise FixtureGenerationError(f"could not generate MRMS fixture at {destination}") from exc
    finally:
        if handle is not None:
            eccodes.codes_release(handle)
    return destination


def generate_fixtures(output_directory: str | Path) -> tuple[Path, Path]:
    """Generate both product fixtures beneath ``output_directory``."""

    output_directory = Path(output_directory)
    imerg_path = generate_imerg_fixture(output_directory / IMERG_FIXTURE_NAME)
    mrms_path = generate_mrms_fixture(output_directory / MRMS_FIXTURE_NAME)
    return imerg_path, mrms_path


def assert_decoded_fixtures_equal(
    generated_directory: str | Path,
    reference_directory: str | Path = FIXTURE_DIRECTORY,
) -> None:
    """Assert exact decoder-visible equality for both generated fixtures.

    ``xarray.assert_identical`` covers values (including NaN positions), names,
    dimensions, coordinates, and attributes.  Dtypes are checked separately
    because xarray's equality helpers permit some dtype differences.
    """

    generated_directory = Path(generated_directory)
    reference_directory = Path(reference_directory)
    fixtures: tuple[tuple[str, Decoder], ...] = (
        (IMERG_FIXTURE_NAME, decode_imerg),
        (MRMS_FIXTURE_NAME, decode_mrms),
    )

    for fixture_name, decoder in fixtures:
        try:
            expected = decoder((reference_directory / fixture_name).read_bytes())
            generated = decoder((generated_directory / fixture_name).read_bytes())
            if generated.dtype != expected.dtype:
                raise AssertionError(f"data dtype differs: {generated.dtype} != {expected.dtype}")
            for coordinate in expected.coords:
                if coordinate in generated.coords:
                    generated_dtype = generated.coords[coordinate].dtype
                    expected_dtype = expected.coords[coordinate].dtype
                    if generated_dtype != expected_dtype:
                        raise AssertionError(
                            f"{coordinate} dtype differs: {generated_dtype} != {expected_dtype}"
                        )
            xr.testing.assert_identical(generated, expected)
        except AssertionError as exc:
            raise FixtureMismatchError(
                f"decoded fixture mismatch for {fixture_name}: {exc}"
            ) from exc
        except (OSError, TypeError, ValueError) as exc:
            raise FixtureGenerationError(
                f"could not decode fixture pair for {fixture_name}"
            ) from exc


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "generate in a temporary directory and compare decoder-visible "
            "content with the checked-in fixtures"
        ),
    )
    return parser.parse_args(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.check:
            with tempfile.TemporaryDirectory(prefix="terraroute-fixtures-check-") as temp:
                generate_fixtures(temp)
                assert_decoded_fixtures_equal(temp)
            print(
                "Fixture check passed: generated decoder-visible content "
                "matches both checked-in fixtures."
            )
            return 0

        print(
            f"WARNING: overwriting checked-in IMERG and MRMS fixtures in {FIXTURE_DIRECTORY}",
            file=sys.stderr,
        )
        paths = generate_fixtures(FIXTURE_DIRECTORY)
        for path in paths:
            print(f"Wrote {path}")
        return 0
    except (FixtureGenerationError, FixtureMismatchError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(_main())
