"""Offline-testable ingestion for the Tier B IMERG and MRMS product sweeps.

The package keeps transport, container decoding, and sweep assembly separate.
That boundary is intentional: callers can inject byte openers and reproduce a
complete export without allowing test code to reach a live product archive.

Rubric element: Infrastructure.
"""

from terraroute.data.products.asos import (
    ASOSDecodeError,
    ASOSFetchError,
    discover_wet_hours,
    mrms_hour_for_observation,
)
from terraroute.data.products.common import (
    SpatialWindow,
    TierBEvent,
    TierBSweepWriter,
    Window,
    cell_edges,
    compute_field_features,
    crop_window,
    fetch_identity_digest,
    overlap_weighted_average,
    shifted_edges,
)
from terraroute.data.products.imerg import (
    EARTHDATA_TOKEN_ENV,
    EarthdataAuthRequired,
    IMERGDecodeError,
    decode_imerg,
    fetch_imerg,
)
from terraroute.data.products.mrms import (
    MRMSDecodeError,
    MRMSFetchError,
    build_mrms_url,
    decode_mrms,
    decode_mrms_grib2,
    fetch_mrms,
)

__all__ = [
    "ASOSDecodeError",
    "ASOSFetchError",
    "EARTHDATA_TOKEN_ENV",
    "EarthdataAuthRequired",
    "IMERGDecodeError",
    "MRMSDecodeError",
    "MRMSFetchError",
    "SpatialWindow",
    "TierBEvent",
    "TierBSweepWriter",
    "Window",
    "build_mrms_url",
    "cell_edges",
    "compute_field_features",
    "crop_window",
    "decode_imerg",
    "decode_mrms",
    "decode_mrms_grib2",
    "discover_wet_hours",
    "fetch_identity_digest",
    "fetch_imerg",
    "fetch_mrms",
    "mrms_hour_for_observation",
    "overlap_weighted_average",
    "shifted_edges",
]
