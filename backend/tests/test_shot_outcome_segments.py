from app.analysis.shot_outcome_detector import ShotOutcomeDetector


def test_track_segments_split_at_long_gap():
    balls = {
        "ball_positions": [
            {"frame": 1, "x": 100, "y": 100, "confidence": 0.9},
            {"frame": 2, "x": 105, "y": 110, "confidence": 0.9},
            {"frame": 3, "x": 110, "y": 120, "confidence": 0.9},
            {"frame": 10, "x": 200, "y": 200, "confidence": 0.9},
            {"frame": 11, "x": 205, "y": 215, "confidence": 0.9},
        ]
    }

    hoops = {
        "rim_frames": [
            {"x": 100, "y": 100, "w": 40, "h": 10}
            for _ in range(12)
        ]
    }

    result = ShotOutcomeDetector().analyze(
        balls,
        hoops,
        start_frame=1,
        end_frame=12,
    )

    assert result.outcome == "unknown"

    assert result.track_segments == (
        (1, 2, 3),
        (10, 11),
    )
