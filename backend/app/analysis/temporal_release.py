"""Conservative delayed-release evidence for Bullseye's ShotTracker.

Direct rise near a wrist may precede direct ball separation by several frames.
This module ONLY proposes a release; the existing tracker still requires
flight/hoop evidence before appending a shot.
"""
from __future__ import annotations

from math import isfinite


def _direct(frame):
    return (
        isinstance(frame, dict)
        and frame.get("ball_detected") is True
        and not frame.get("interpolated", False)
        and isinstance(frame.get("ball"), dict)
        and all(
            isinstance(frame["ball"].get(k), (int, float))
            and isfinite(frame["ball"][k])
            for k in ("x", "y", "x1", "x2")
        )
    )


def observed_upward_near_hand(
    frames, index, diameter, hand_distance,
    near_factor, up_step, up_total,
):
    """Require three *direct* consecutive ball observations at a near wrist."""
    if (
        index < 2 or index >= len(frames)
        or hand_distance is None or diameter <= 0
        or hand_distance >= near_factor * diameter
    ):
        return False

    a, b, c = frames[index - 2:index + 1]
    if not all(_direct(f) for f in (a, b, c)):
        return False

    return (
        b["ball"]["y"] - c["ball"]["y"] >= up_step * diameter
        and a["ball"]["y"] - c["ball"]["y"] > up_total * diameter
    )


def confirmed_delayed_separation(
    frames, index, last_rise_index, diameter, hand_distance,
    near_factor, *, max_gap=8, max_interpolated_run=2,
):
    """Conservative release candidate after a direct rise; NOT a shot verdict.

    Require a direct ball at the separation frame, an earlier direct
    near-wrist rise, and no extended interpolated or missing interval.
    The caller must reset last_rise_index on scene cuts/state resets.
    """
    if (
        last_rise_index is None
        or not isinstance(last_rise_index, int)
        or index >= len(frames)
        or not 0 < index - last_rise_index <= max_gap
        or diameter <= 0
        or hand_distance is None
        or hand_distance < near_factor * diameter
        or not _direct(frames[index])
        or not _direct(frames[last_rise_index])
    ):
        return False

    interpolated_run = 0
    for frame in frames[last_rise_index + 1:index]:
        if frame.get("ball_detected") is not True:
            return False
        if frame.get("interpolated", False):
            interpolated_run += 1
            if interpolated_run > max_interpolated_run:
                return False
        else:
            if not _direct(frame):
                return False
            interpolated_run = 0

    return True
