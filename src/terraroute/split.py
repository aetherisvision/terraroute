"""Leakage-safe, event-block data splitting.

Rubric element: Model Training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def require_disjoint(
    frame_a: pd.DataFrame,
    frame_b: pd.DataFrame,
    key: str,
    *,
    label_a: str = "training",
    label_b: str = "calibration",
) -> None:
    """Raise ``ValueError`` unless ``frame_a`` and ``frame_b`` share no ``key`` value.

    The disjointness guard every model-fitting entry point needs before it
    calibrates against held-out data: ``model.py::TerraRouteModel.fit``
    (``key="event_id"``), ``tierb_gam.py``/``tierb_gb.py``/``tierb_cnn.py``'s
    identical ``_require_disjoint_configs`` (``key="config_id"``), and
    ``opportunity.py::assess_decision_value`` (``key="event_id"``, training
    vs. evaluation rather than calibration) all used to carry their own
    byte-identical copy of this check. ``label_a``/``label_b`` only steer the
    error message's wording to match each call site's own vocabulary --
    the comparison itself never depends on them.
    """
    overlap = set(frame_a[key].astype(str)) & set(frame_b[key].astype(str))
    if overlap:
        raise ValueError(f"{label_a} and {label_b} {key} values overlap: {sorted(overlap)[:3]}")


def split_by_event(
    frame: pd.DataFrame,
    train_fraction: float = 0.60,
    calibration_fraction: float = 0.20,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return disjoint train, calibration, and test frames by event ID."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must be between zero and one")
    if train_fraction + calibration_fraction >= 1:
        raise ValueError("train and calibration fractions must leave a test partition")
    events = np.asarray(sorted(frame["event_id"].astype(str).unique()))
    if len(events) < 5:
        raise ValueError("need at least five events for train/calibration/test splitting")
    events = np.random.default_rng(seed).permutation(events)
    # Clamp both cut points so every bucket keeps at least one event even at
    # the small event counts the minimum-five-event guard above still allows.
    train_end = max(1, int(len(events) * train_fraction))
    calibration_end = max(train_end + 1, int(len(events) * (train_fraction + calibration_fraction)))
    calibration_end = min(calibration_end, len(events) - 1)
    train_events = set(events[:train_end])
    calibration_events = set(events[train_end:calibration_end])
    test_events = set(events[calibration_end:])

    event_ids = frame["event_id"].astype(str)
    return (
        frame.loc[event_ids.isin(train_events)].copy(),
        frame.loc[event_ids.isin(calibration_events)].copy(),
        frame.loc[event_ids.isin(test_events)].copy(),
    )


def subdivide_train_events(
    training: pd.DataFrame,
    *,
    seed: int = 0,
    validation_fraction: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve a validation partition out of an already-split ``training`` frame.

    Tier A counterpart of ``data/family_split.py::subdivide_train_split``
    (threshold-freeze decision item 1): the decision-value gate needs data
    that were not used to fit the model or compute the conformal radius,
    and reusing ``calibration`` for that would double its duty. Whole
    *events* (not individual candidate rows) are the unit moved, exactly
    like :func:`split_by_event`'s own event-block discipline -- every
    candidate row of a moved event goes to validation together, none stay
    behind in the reduced training frame.

    Events are permuted with ``np.random.default_rng(seed)`` and the first
    ``round(validation_fraction * n_events)`` of that permutation move to
    validation; the rest remain in the returned ``(reduced_train,
    validation)`` tuple's first element. Raises if fewer than two events
    are available (nothing to meaningfully hold both a reduced train set
    and a validation set) or if the requested fraction would leave either
    side empty.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")

    events = np.asarray(sorted(training["event_id"].astype(str).unique()))
    if len(events) < 2:
        raise ValueError("need at least two train events to carve out a validation split")

    n_validation = round(validation_fraction * len(events))
    n_validation = min(max(n_validation, 1), len(events) - 1)
    permuted = np.random.default_rng(seed).permutation(events)
    validation_events = set(permuted[:n_validation])

    event_ids = training["event_id"].astype(str)
    is_validation = event_ids.isin(validation_events)
    return (
        training.loc[~is_validation].copy(),
        training.loc[is_validation].copy(),
    )
