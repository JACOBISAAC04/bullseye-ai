import pytest

from app.analysis.shot_outcome_detector import (
    ShotOutcomeDetector,
)


def ball(frame, x, y, confidence=0.9):
    return {
        "frame": frame,
        "x": x,
        "y": y,
        "confidence": confidence,
    }


def hoops(count):
    return {
        "rim_frames": [
            {"x": 100, "y": 100, "w": 40, "h": 10}
            for _ in range(count)
        ]
    }


def test_empty_observations_return_unknown():
    result = ShotOutcomeDetector().analyze(
        {"ball_positions": []},
        hoops(10),
        1,
        10,
    )

    assert result.outcome == "unknown"
    assert result.paired_frame_count == 0


def test_frame_alignment_is_one_based():
    data = hoops(3)
    data["rim_frames"][0] = None

    result = ShotOutcomeDetector().analyze(
        {"ball_positions": [ball(1, 100, 100)]},
        data,
        1,
        3,
    )

    assert result.accepted_ball_frames == (1,)
    assert result.paired_frame_count == 0


def test_low_confidence_observation_excluded():
    result = ShotOutcomeDetector().analyze(
        {
            "ball_positions": [
                ball(1, 100, 100, 0.2),
                ball(2, 101, 105, 0.9),
            ]
        },
        hoops(3),
        1,
        3,
    )

    assert result.accepted_ball_frames == (2,)


def test_large_position_jump_rejected():
    result = ShotOutcomeDetector().analyze(
        {
            "ball_positions": [
                ball(1, 100, 100),
                ball(2, 105, 105),
                ball(3, 900, 900),
            ]
        },
        hoops(3),
        1,
        3,
    )

    assert result.accepted_ball_frames == (1, 2)
    assert result.rejected_ball_frames == (3,)


def test_long_gap_is_not_interpolated():
    result = ShotOutcomeDetector().analyze(
        {
            "ball_positions": [
                ball(1, 100, 100),
                ball(8, 300, 300),
            ]
        },
        hoops(10),
        1,
        10,
    )

    assert result.accepted_ball_frames == (1, 8)
    assert result.outcome == "unknown"


def test_duplicate_frame_uses_highest_confidence():
    result = ShotOutcomeDetector().analyze(
        {
            "ball_positions": [
                ball(1, 100, 100, 0.6),
                ball(1, 101, 101, 0.95),
            ]
        },
        hoops(2),
        1,
        2,
    )

    assert result.accepted_ball_frames == (1,)


def test_invalid_frame_window_rejected():
    with pytest.raises(ValueError):
        ShotOutcomeDetector().analyze(
            {"ball_positions": []},
            hoops(10),
            0,
            10,
        )


def test_missing_hoop_positions_do_not_count():
    data = hoops(2)
    data["rim_frames"][1] = None

    result = ShotOutcomeDetector().analyze(
        {
            "ball_positions": [
                ball(1, 100, 100),
                ball(2, 105, 105),
            ]
        },
        data,
        1,
        2,
    )

    assert result.paired_frame_count == 1
    assert result.outcome == "unknown"
