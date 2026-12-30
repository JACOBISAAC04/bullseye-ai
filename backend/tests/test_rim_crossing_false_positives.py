"""False-positive rim-crossing regression tests."""

from app.analysis.rim_crossing_evidence import detect_rim_crossings


def ball(frame, x, y):
    return {"frame": frame, "x": x, "y": y}


def rim():
    return {"x": 100, "y": 200, "w": 40, "h": 10}


def detect(positions, segments):
    return detect_rim_crossings(
        positions,
        [rim() for _ in range(max(p["frame"] for p in positions))],
        segments,
    )


def test_side_miss_has_no_candidate_crossing():
    result = detect(
        [
            ball(1, 180, 180),
            ball(2, 180, 220),
            ball(3, 180, 240),
        ],
        ((1, 2, 3),),
    )
    assert result == ()


def test_rim_bounce_without_crossing():
    result = detect(
        [
            ball(1, 120, 180),
            ball(2, 120, 195),
            ball(3, 130, 180),
        ],
        ((1, 2, 3),),
    )
    assert result == ()


def test_crossing_then_rebound_is_candidate_only():
    result = detect(
        [
            ball(1, 120, 190),
            ball(2, 120, 205),
            ball(3, 135, 190),
        ],
        ((1, 2, 3),),
    )
    assert len(result) == 1
    assert result[0].start_frame == 1
    assert result[0].end_frame == 2


def test_front_or_back_crossing_remains_ambiguous():
    result = detect(
        [
            ball(1, 120, 190),
            ball(2, 120, 220),
            ball(3, 120, 240),
        ],
        ((1, 2, 3),),
    )
    assert len(result) == 1


def test_disconnected_tracks_do_not_cross():
    result = detect(
        [
            ball(1, 120, 190),
            ball(2, 120, 210),
        ],
        ((1,), (2,)),
    )
    assert result == ()


def test_crossing_outside_rim_bounds():
    result = detect(
        [
            ball(1, 145, 190),
            ball(2, 150, 220),
        ],
        ((1, 2),),
    )
    assert result == ()
