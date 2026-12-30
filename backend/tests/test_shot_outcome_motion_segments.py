from app.analysis.shot_outcome_detector import ShotOutcomeDetector


def test_motion_jump_starts_new_segment():
    balls = {
        "ball_positions": [
            {"frame": 1, "x": 100, "y": 100, "confidence": 0.9},
            {"frame": 2, "x": 105, "y": 110, "confidence": 0.9},
            {"frame": 3, "x": 600, "y": 600, "confidence": 0.9},
            {"frame": 4, "x": 605, "y": 610, "confidence": 0.9},
        ]
    }

    hoops = {
        "rim_frames": [
            {"x": 100, "y": 100, "w": 40, "h": 10}
            for _ in range(4)
        ]
    }

    result = ShotOutcomeDetector().analyze(
        balls,
        hoops,
        start_frame=1,
        end_frame=4,
    )

    assert result.outcome == "unknown"

    assert result.track_segments == (
        (1, 2),
        (3, 4),
    )
