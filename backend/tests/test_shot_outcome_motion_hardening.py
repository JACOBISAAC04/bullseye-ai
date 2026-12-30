"""Regression tests for conservative motion segmentation."""

from app.analysis.shot_outcome_detector import ShotOutcomeDetector


def ball(frame, x, y, confidence=0.9):
    return {
        "frame": frame,
        "x": x,
        "y": y,
        "confidence": confidence,
    }


def analyze(positions, end_frame=None, detector=None):
    if end_frame is None:
        end_frame = max(p["frame"] for p in positions)

    return (detector or ShotOutcomeDetector()).analyze(
        {"ball_positions": positions},
        {
            "rim_frames": [
                {"x": 100, "y": 100, "w": 40, "h": 10}
                for _ in range(end_frame)
            ]
        },
        start_frame=1,
        end_frame=end_frame,
    )


def test_isolated_large_jump_is_rejected():
    result = analyze([
        ball(1, 100, 100),
        ball(2, 105, 105),
        ball(3, 900, 900),
    ])

    assert result.accepted_ball_frames == (1, 2)
    assert result.rejected_ball_frames == (3,)
    assert result.track_segments == ((1, 2),)
    assert result.outcome == "unknown"


def test_confirmed_jump_creates_new_segment():
    result = analyze([
        ball(1, 100, 100),
        ball(2, 105, 105),
        ball(3, 600, 600),
        ball(4, 605, 605),
    ])

    assert result.accepted_ball_frames == (1, 2, 3, 4)
    assert result.rejected_ball_frames == ()
    assert result.track_segments == ((1, 2), (3, 4))
    assert result.outcome == "unknown"


def test_consecutive_large_jumps_remain_conservative():
    result = analyze([
        ball(1, 100, 100),
        ball(2, 105, 105),
        ball(3, 600, 600),
        ball(4, 900, 900),
    ])

    assert result.accepted_ball_frames == (1, 2)
    assert result.rejected_ball_frames == (3, 4)
    assert result.track_segments == ((1, 2),)


def test_large_frame_gap_starts_new_segment():
    result = analyze([
        ball(1, 100, 100),
        ball(2, 105, 105),
        ball(7, 110, 110),
        ball(8, 115, 115),
    ])

    assert result.accepted_ball_frames == (1, 2, 7, 8)
    assert result.rejected_ball_frames == ()
    assert result.track_segments == ((1, 2), (7, 8))


def test_gap_at_exact_threshold_remains_continuous():
    result = analyze([
        ball(1, 100, 100),
        ball(4, 110, 110),
    ])

    assert result.accepted_ball_frames == (1, 4)
    assert result.track_segments == ((1, 4),)


def test_isolated_jump_after_confirmed_segment():
    result = analyze([
        ball(1, 100, 100),
        ball(2, 105, 105),
        ball(3, 600, 600),
        ball(4, 605, 605),
        ball(5, 950, 950),
    ])

    assert result.accepted_ball_frames == (1, 2, 3, 4)
    assert result.rejected_ball_frames == (5,)
    assert result.track_segments == ((1, 2), (3, 4))


def test_tracking_invariants_with_mixed_observations():
    result = analyze([
        ball(8, 605, 605),
        ball(1, 100, 100),
        ball(2, 105, 105),
        ball(3, 900, 900),
        ball(7, 600, 600),
        ball(9, 950, 950),
    ])

    accepted = result.accepted_ball_frames
    rejected = result.rejected_ball_frames
    segments = result.track_segments

    assert len(accepted) == len(set(accepted))
    assert len(rejected) == len(set(rejected))
    assert set(accepted).isdisjoint(rejected)

    assert accepted == tuple(sorted(accepted))
    assert rejected == tuple(sorted(rejected))

    flattened = tuple(
        frame
        for segment in segments
        for frame in segment
    )

    assert flattened == accepted
    assert all(segment for segment in segments)
    assert result.paired_frame_count == len(accepted)
    assert result.outcome == "unknown"


def test_duplicate_frame_prefers_higher_confidence():
    result = analyze([
        ball(1, 100, 100, 0.9),
        ball(2, 900, 900, 0.6),
        ball(2, 105, 105, 0.95),
        ball(3, 110, 110, 0.9),
    ])

    assert result.accepted_ball_frames == (1, 2, 3)
    assert result.rejected_ball_frames == ()
    assert result.track_segments == ((1, 2, 3),)


def test_low_confidence_jump_does_not_break_track():
    result = analyze([
        ball(1, 100, 100),
        ball(2, 105, 105),
        ball(3, 900, 900, 0.1),
        ball(4, 110, 110),
    ])

    assert result.accepted_ball_frames == (1, 2, 4)
    assert result.rejected_ball_frames == ()
    assert result.track_segments == ((1, 2, 4),)
    assert result.outcome == "unknown"
