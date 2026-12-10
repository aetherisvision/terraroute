"""Registry of the MRMS windows for the redesigned study, and the held-out rule.

The September 2026 study used the eight registered windows in ``pilot.py``.
The redesigned study (``docs/STUDY.md``; training data plan, Section 7.1)
adds 24 climate-diverse 1° × 1° CONUS land windows. Eight of them are held
out for the new test set by a rule fixed before any data were fetched:
sort the 24 by longitude and take every third, starting from the third. The
other 16 are the training-side windows, the only new windows the
2026-10-23 exploration cropped or scored.

The centres are exploration placeholders. They have not yet received the
station verification the original eight windows had; that check comes
before the estate is built (Phase 2).

Rubric element: Data Cleaning.
"""

from __future__ import annotations

from terraroute.data.products.common import SpatialWindow
from terraroute.data.products.pilot import (
    DESERT_SOUTHWEST,
    GULF_COAST,
    HIGH_PLAINS,
    NORTHEAST_COAST,
    PACIFIC_NORTHWEST,
    SOUTHEAST,
    SOUTHERN_PLAINS,
    UPPER_MIDWEST,
)

# The eight windows of the September 2026 estate (registered in pilot.py).
CURRENT_WINDOWS: tuple[SpatialWindow, ...] = (
    SOUTHERN_PLAINS,
    GULF_COAST,
    PACIFIC_NORTHWEST,
    DESERT_SOUTHWEST,
    UPPER_MIDWEST,
    NORTHEAST_COAST,
    HIGH_PLAINS,
    SOUTHEAST,
)

# Window centres (latitude, longitude in degrees east) of the 24 proposed
# windows; each window is the 1° × 1° box around its centre.
PROPOSED_CENTRES: dict[str, tuple[float, float]] = {
    "northern-california": (38.6, -121.5),
    "southern-california": (34.0, -118.2),
    "great-basin": (40.8, -111.9),
    "northern-rockies": (46.9, -114.0),
    "montana-plains": (45.8, -108.5),
    "dakotas": (46.8, -100.8),
    "nebraska": (41.3, -96.0),
    "kansas": (37.7, -97.3),
    "west-texas": (33.6, -101.8),
    "south-texas": (29.4, -98.5),
    "arkansas": (34.7, -92.3),
    "missouri": (38.6, -90.2),
    "minnesota": (45.0, -93.3),
    "michigan": (43.0, -85.7),
    "ohio-valley": (39.1, -84.5),
    "tennessee": (36.2, -86.8),
    "mid-atlantic": (38.9, -77.0),
    "appalachia": (38.4, -81.6),
    "carolina-coast": (34.2, -77.9),
    "central-florida": (28.5, -81.4),
    "south-florida": (25.8, -80.3),
    "interior-maine": (44.8, -68.8),
    "new-mexico": (35.1, -106.6),
    "lower-michigan-thumb": (43.6, -83.4),
}


# The held-out rule is fixed over exactly these 24 centres; a new window goes
# in a separate list, never here, or the rule would select a different set.
if len(PROPOSED_CENTRES) != 24 or len({lon for _, lon in PROPOSED_CENTRES.values()}) != 24:
    raise RuntimeError("the held-out rule is fixed over 24 windows with distinct longitudes")


def proposed_windows() -> dict[str, SpatialWindow]:
    """The 24 proposed windows, keyed by name."""
    return {
        name: SpatialWindow(region=name, lat_min=lat - 0.5, lat_max=lat + 0.5,
                            lon_min=lon - 0.5, lon_max=lon + 0.5)
        for name, (lat, lon) in PROPOSED_CENTRES.items()
    }


def held_out_window_names() -> list[str]:
    """The held-out rule: sort the 24 by longitude, take every third from the third."""
    by_longitude = sorted(PROPOSED_CENTRES, key=lambda name: PROPOSED_CENTRES[name][1])
    return by_longitude[2::3]


def training_window_names() -> list[str]:
    """The 16 proposed windows on the training side, in longitude order."""
    held = set(held_out_window_names())
    by_longitude = sorted(PROPOSED_CENTRES, key=lambda name: PROPOSED_CENTRES[name][1])
    return [name for name in by_longitude if name not in held]
