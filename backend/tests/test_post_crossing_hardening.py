"""Regression tests for post-crossing trajectory hardening."""

from types import SimpleNamespace

from app.analysis.post_crossing_trajectory import (
    analyze_post_crossing,
)


def ball(frame, x, y):
    return {"frame": frame, "x": x, "y": y}


def rim(x=100, y=200):
    return {"x": x, "y": y, "w": 40, "h": 10}


def analyze(positions, rims):
    crossing = SimpleNamespace(
        start_frame=1,
        end_frame=2,
    )

    frames = tuple(p["frame"] for p in positions)

    return analyze_post_crossing(
        positions,
        rims,
        (frames,),
        crossing,
    )


def test_moving_rim_compensation_detects_relative_rebound():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 215),
            ball(4, 120, 220),
        ],
        [
            rim(y=200),
            rim(y=200),
            rim(y=210),
            rim(y=220),
        ],
    )

    assert result.state == "rebounded_upward"


def test_moving_rim_compensation_preserves_downward_motion():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 208),
            ball(4, 120, 206),
        ],
        [
            rim(y=200),
            rim(y=200),
            rim(y=195),
            rim(y=190),
        ],
    )

    assert result.state == "continued_downward"


def test_late_rebound_is_not_missed():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 230),
            ball(5, 120, 215),
        ],
        [rim()] * 5,
    )

    assert result.state == "rebounded_upward"


def test_late_lateral_exit_is_detected():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 230),
            ball(5, 160, 240),
        ],
        [rim()] * 5,
    )

    assert result.state == "exited_laterally"


def test_late_missing_observation_is_insufficient():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 230),
            ball(5, float("nan"), 240),
        ],
        [rim()] * 5,
    )

    assert result.state == "insufficient_evidence"


def test_stationary_ball_is_not_downward_progress():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 210),
            ball(4, 120, 210),
        ],
        [rim()] * 4,
    )

    assert result.state == "insufficient_evidence"
