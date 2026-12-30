"""Stage 2C post-crossing reliability regression tests."""

from types import SimpleNamespace

import pytest

from app.analysis.post_crossing_trajectory import (
    analyze_post_crossing,
)


def ball(frame, x, y):
    return {"frame": frame, "x": x, "y": y}


def rim(y=200):
    return {"x": 100, "y": y, "w": 40, "h": 10}


def analyze(positions, rims, tolerance=1.0):
    crossing = SimpleNamespace(
        start_frame=1,
        end_frame=2,
    )

    return analyze_post_crossing(
        positions,
        rims,
        (tuple(p["frame"] for p in positions),),
        crossing,
        motion_tolerance_pixels=tolerance,
    )


def test_small_upward_jitter_does_not_count_as_rebound():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 219.7),
            ball(5, 120, 230),
        ],
        [rim()] * 5,
    )

    assert result.state == "continued_downward"


def test_significant_upward_reversal_counts_as_rebound():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 217),
            ball(5, 120, 225),
        ],
        [rim()] * 5,
    )

    assert result.state == "rebounded_upward"


def test_rebound_and_lateral_exit_are_conflicting():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 160, 215),
        ],
        [rim()] * 4,
    )

    assert result.state == "conflicting_evidence"


def test_motion_above_rim_is_not_downward_passage():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 230),
        ],
        [
            rim(y=200),
            rim(y=200),
            rim(y=225),
            rim(y=235),
        ],
    )

    assert result.state != "continued_downward"


@pytest.mark.parametrize(
    "tolerance",
    [-1, float("nan")],
)
def test_invalid_motion_tolerance_rejected(tolerance):
    with pytest.raises(ValueError):
        analyze([], [], tolerance=tolerance)
