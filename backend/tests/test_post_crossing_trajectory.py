"""Tests for Phase 10 post-crossing evidence."""

from types import SimpleNamespace

from app.analysis.post_crossing_trajectory import (
    analyze_post_crossing,
)


def ball(frame, x, y):
    return {"frame": frame, "x": x, "y": y}


def rim():
    return {"x": 100, "y": 200, "w": 40, "h": 10}


def analyze(positions, segments, end_frame=2):
    crossing = SimpleNamespace(
        start_frame=1,
        end_frame=end_frame,
    )

    return analyze_post_crossing(
        positions,
        [rim() for _ in range(max(p["frame"] for p in positions))],
        segments,
        crossing,
    )


def test_continued_downward():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 230),
        ],
        ((1, 2, 3, 4),),
    )

    assert result.state == "continued_downward"
    assert result.observed_frames == (3, 4)


def test_rebounded_upward():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 205),
            ball(4, 120, 190),
        ],
        ((1, 2, 3, 4),),
    )

    assert result.state == "rebounded_upward"


def test_exited_laterally():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 150, 220),
            ball(4, 160, 230),
        ],
        ((1, 2, 3, 4),),
    )

    assert result.state == "exited_laterally"


def test_missing_followup_frames():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
        ],
        ((1, 2),),
    )

    assert result.state == "insufficient_evidence"


def test_disconnected_track():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 230),
        ],
        ((1, 2), (3, 4)),
    )

    assert result.state == "insufficient_evidence"


def test_gap_breaks_continuity():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(6, 120, 220),
            ball(7, 120, 230),
        ],
        ((1, 2, 6, 7),),
    )

    assert result.state == "insufficient_evidence"


def test_duplicate_followup_rejected():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(3, 125, 220),
            ball(4, 120, 230),
        ],
        ((1, 2, 3, 4),),
    )

    assert result.state == "insufficient_evidence"


def test_single_followup_is_insufficient():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
        ],
        ((1, 2, 3),),
    )

    assert result.state == "insufficient_evidence"
