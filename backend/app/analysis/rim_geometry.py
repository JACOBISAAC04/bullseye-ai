"""Conservative rim geometry helpers.

Phase 10, Stage 1.

Geometry only:
- No outcome predictions.
- No human ground-truth access.
- No rim-crossing decisions.
"""

import math
from dataclasses import dataclass
from typing import Literal


BallRimPosition = Literal[
    "above",
    "below",
    "level",
    "outside",
]


@dataclass(frozen=True)
class RimGeometry:
    left: float
    right: float
    top: float
    bottom: float
    center_x: float
    center_y: float
    width: float
    height: float


def _finite_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(number):
        return None

    return number


def parse_rim_geometry(box):
    """Return validated geometry or None."""

    if not isinstance(box, dict):
        return None

    values = [
        _finite_number(box.get(key))
        for key in ("x", "y", "w", "h")
    ]

    if any(value is None for value in values):
        return None

    x, y, width, height = values

    if width <= 0 or height <= 0:
        return None

    right = x + width
    bottom = y + height
    center_x = x + width / 2
    center_y = y + height / 2

    if not all(
        math.isfinite(value)
        for value in (
            right,
            bottom,
            center_x,
            center_y,
        )
    ):
        return None

    return RimGeometry(
        left=x,
        right=right,
        top=y,
        bottom=bottom,
        center_x=center_x,
        center_y=center_y,
        width=width,
        height=height,
    )


def classify_ball_center(ball_x, ball_y, rim):
    """Classify ball center relative to rim top.

    Image coordinates increase downward.
    Returns None for invalid inputs.
    """

    if not isinstance(rim, RimGeometry):
        return None

    x = _finite_number(ball_x)
    y = _finite_number(ball_y)

    if x is None or y is None:
        return None

    if x < rim.left or x > rim.right:
        return "outside"

    if y < rim.top:
        return "above"

    if y > rim.top:
        return "below"

    return "level"
