"""Stage 2D: conservative evidence integration tests."""

from app.analysis.shot_outcome_detector import ShotOutcomeDetector


def ball(frame, x, y, confidence=0.95):
    return {
        "frame": frame,
        "x": x,
        "y": y,
        "confidence": confidence,
    }


def hoop():
    return {"x": 100, "y": 200, "w": 40, "h": 10}


def analyze(positions, rim_frames=None, detector=None):
    if rim_frames is None:
        rim_frames = [hoop()] * max(
            (p["frame"] for p in positions),
            default=1,
        )

    if detector is None:
        detector = ShotOutcomeDetector()

    return detector.analyze(
        {"ball_positions": positions},
        {"rim_frames": rim_frames},
        1,
        len(rim_frames),
    )


def test_crossing_exposes_candidate_evidence():
    result = analyze([
        ball(1, 120, 190),
        ball(2, 120, 210),
        ball(3, 120, 220),
        ball(4, 120, 230),
    ])

    assert result.outcome == "unknown"
    assert len(result.rim_crossings) == 1
    assert len(result.post_crossing_evidence) == 1
    assert (
        result.post_crossing_evidence[0].state
        == "continued_downward"
    )


def test_low_confidence_crossing_not_used():
    result = analyze([
        ball(1, 120, 190, confidence=0.1),
        ball(2, 120, 210),
        ball(3, 120, 220),
        ball(4, 120, 230),
    ])

    assert result.rim_crossings == ()
    assert result.post_crossing_evidence == ()
    assert result.outcome == "unknown"


def test_high_confidence_duplicate_is_selected():
    result = analyze([
        ball(1, 180, 190, confidence=0.6),
        ball(1, 120, 190, confidence=0.95),
        ball(2, 120, 210),
        ball(3, 120, 220),
        ball(4, 120, 230),
    ])

    assert len(result.rim_crossings) == 1
    assert result.rim_crossings[0].crossing_x == 120


def test_rejected_motion_jump_cannot_create_crossing():
    result = analyze([
        ball(1, 120, 100),
        ball(2, 120, 300),
    ])

    assert result.rim_crossings == ()
    assert result.outcome == "unknown"


def test_cross_segment_pair_cannot_create_crossing():
    result = analyze([
        ball(1, 120, 190),
        ball(6, 120, 210),
        ball(7, 120, 220),
    ])

    assert result.rim_crossings == ()
    assert result.outcome == "unknown"


def test_no_crossing_has_no_post_crossing_evidence():
    result = analyze([
        ball(1, 120, 210),
        ball(2, 120, 220),
        ball(3, 120, 230),
    ])

    assert result.rim_crossings == ()
    assert result.post_crossing_evidence == ()


def test_rebound_still_does_not_classify_outcome():
    result = analyze([
        ball(1, 120, 190),
        ball(2, 120, 210),
        ball(3, 120, 220),
        ball(4, 120, 215),
    ])

    assert len(result.rim_crossings) == 1
    assert (
        result.post_crossing_evidence[0].state
        == "rebounded_upward"
    )
    assert result.outcome == "unknown"


def test_ambiguous_front_back_pass_stays_unknown():
    result = analyze([
        ball(1, 120, 190),
        ball(2, 120, 210),
        ball(3, 120, 220),
        ball(4, 120, 230),
    ])

    assert len(result.rim_crossings) == 1
    assert result.outcome == "unknown"
