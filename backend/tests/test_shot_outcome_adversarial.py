"""Stage 2E: adversarial shot-outcome evidence tests."""

from app.analysis.shot_outcome_detector import ShotOutcomeDetector


def ball(frame, x, y, confidence=0.95):
    return {
        "frame": frame,
        "x": x,
        "y": y,
        "confidence": confidence,
    }


def rim(x=100, y=200, w=40, h=10):
    return {"x": x, "y": y, "w": w, "h": h}


def analyze(positions, rims, detector=None):
    detector = detector or ShotOutcomeDetector()

    return detector.analyze(
        {"ball_positions": positions},
        {"rim_frames": rims},
        1,
        len(rims),
    )


def test_front_back_apparent_pass_stays_unknown():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 230),
        ],
        [rim()] * 4,
    )

    assert len(result.rim_crossings) == 1
    assert result.outcome == "unknown"


def test_moving_rim_relative_downward_motion():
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

    assert len(result.rim_crossings) == 1
    assert result.post_crossing_evidence[0].state == (
        "continued_downward"
    )
    assert result.outcome == "unknown"


def test_missing_post_crossing_frames():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
        ],
        [rim()] * 4,
    )

    assert len(result.rim_crossings) == 1
    assert result.post_crossing_evidence[0].state == (
        "insufficient_evidence"
    )
    assert result.outcome == "unknown"


def test_large_identity_jump_does_not_create_crossing():
    result = analyze(
        [
            ball(1, 120, 100),
            ball(2, 120, 300),
        ],
        [rim()] * 2,
    )

    assert result.rim_crossings == ()
    assert result.outcome == "unknown"


def test_duplicate_detection_uses_higher_confidence():
    result = analyze(
        [
            ball(1, 180, 190, 0.7),
            ball(1, 120, 190, 0.99),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 120, 230),
        ],
        [rim()] * 4,
    )

    assert len(result.rim_crossings) == 1
    assert result.rim_crossings[0].crossing_x == 120
    assert result.outcome == "unknown"


def test_invalid_rim_blocks_crossing():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
        ],
        [
            rim(),
            rim(w=0),
        ],
    )

    assert result.rim_crossings == ()
    assert result.outcome == "unknown"


def test_late_rebound_remains_unknown():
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

    assert len(result.rim_crossings) == 1
    assert result.post_crossing_evidence[0].state == (
        "rebounded_upward"
    )
    assert result.outcome == "unknown"


def test_rebound_and_lateral_exit_remain_unknown():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
            ball(3, 120, 220),
            ball(4, 160, 215),
        ],
        [rim()] * 4,
    )

    assert len(result.rim_crossings) == 1
    assert result.post_crossing_evidence[0].state == (
        "conflicting_evidence"
    )
    assert result.outcome == "unknown"


def test_disconnected_track_does_not_bridge_crossing():
    result = analyze(
        [
            ball(1, 120, 190),
            ball(6, 120, 210),
            ball(7, 120, 220),
        ],
        [rim()] * 7,
    )

    assert result.rim_crossings == ()
    assert result.outcome == "unknown"


def test_low_confidence_ball_cannot_supply_crossing():
    result = analyze(
        [
            ball(1, 120, 190, 0.1),
            ball(2, 120, 210),
            ball(3, 120, 220),
        ],
        [rim()] * 3,
    )

    assert result.rim_crossings == ()
    assert result.outcome == "unknown"
