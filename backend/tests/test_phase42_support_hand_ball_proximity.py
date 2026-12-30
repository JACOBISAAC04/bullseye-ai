"""Conservative support-hand-to-ball 2D proximity contract."""

from copy import deepcopy
import math

import pytest


def hand(frame=10, side="left", x=100, y=100):
    return {
        "frame": frame,
        "handedness": side,
        "coordinate_system": "2d_image_pixels",
        "landmarks": {
            "wrist": {"x": x, "y": y},
        },
    }


def ball(frame=10, x=130, y=140):
    return {
        "frame": frame,
        "ball_detected": True,
        "interpolated": False,
        "ball": {
            "x": x,
            "y": y,
            "confidence": 0.9,
        },
    }


def analyze(hands, balls, release=10, shooting="right"):
    from app.analysis.support_hand_ball_proximity import (
        analyze_support_hand_ball_proximity,
    )

    return analyze_support_hand_ball_proximity(
        hands,
        balls,
        release_frame=release,
        shooting_hand=shooting,
    )


def test_right_shooter_left_support_hand_distance():
    result = analyze([hand()], [ball()])
    assert result["status"] == "observed_descriptive_only"
    assert result["support_hand"] == "left"
    assert result["evidence_frame"] == 10
    assert result["distance_2d_pixels"] == pytest.approx(50)


def test_left_shooter_right_support_hand_distance():
    result = analyze(
        [hand(side="right")],
        [ball()],
        shooting="left",
    )
    assert result["status"] == "observed_descriptive_only"
    assert result["support_hand"] == "right"
    assert result["distance_2d_pixels"] == pytest.approx(50)


def test_nearest_frame_not_substituted():
    result = analyze([hand(frame=9)], [ball()])
    assert result["status"] == "insufficient_evidence"
    assert result["distance_2d_pixels"] is None


def test_unknown_physical_hand_identity_rejected():
    result = analyze([hand(side="unknown")], [ball()])
    assert result["status"] == "insufficient_evidence"


def test_duplicate_support_hands_ambiguous():
    result = analyze([hand(), hand()], [ball()])
    assert result["status"] == "insufficient_evidence"


def test_duplicate_ball_frames_ambiguous():
    result = analyze([hand()], [ball(), ball()])
    assert result["status"] == "insufficient_evidence"


def test_missing_ball_detection_unknown():
    observation = ball()
    observation["ball_detected"] = False
    result = analyze([hand()], [observation])
    assert result["status"] == "insufficient_evidence"


def test_interpolated_ball_frame_rejected():
    observation = ball()
    observation["interpolated"] = True
    result = analyze([hand()], [observation])
    assert result["status"] == "insufficient_evidence"


def test_interpolated_ball_object_rejected():
    observation = ball()
    observation["ball"]["interpolated"] = True
    result = analyze([hand()], [observation])
    assert result["status"] == "insufficient_evidence"


def test_invalid_ball_confidence_rejected():
    observation = ball()
    observation["ball"]["confidence"] = 0
    result = analyze([hand()], [observation])
    assert result["status"] == "insufficient_evidence"


def test_nonfinite_hand_coordinate_rejected():
    observation = hand()
    observation["landmarks"]["wrist"]["x"] = math.nan
    result = analyze([observation], [ball()])
    assert result["status"] == "insufficient_evidence"


def test_mismatched_coordinate_system_rejected():
    observation = hand()
    observation["coordinate_system"] = "normalized"
    result = analyze([observation], [ball()])
    assert result["status"] == "insufficient_evidence"


def test_proximity_never_verifies_grip():
    result = analyze([hand(x=130, y=140)], [ball()])
    assert result["distance_2d_pixels"] == pytest.approx(0)
    assert result["ball_contact_verified"] is False
    assert result["grip_assessment"] is None
    assert result["technique_assessment"] is None
    assert result["coordinate_system"] == "2d_image_pixels"


def test_inputs_not_mutated():
    hands = [hand()]
    balls = [ball()]
    original_hands = deepcopy(hands)
    original_balls = deepcopy(balls)
    analyze(hands, balls)
    assert hands == original_hands
    assert balls == original_balls


@pytest.mark.parametrize("shooting", ["unknown", "", None, "LEFT"])
def test_invalid_shooting_hand_rejected(shooting):
    with pytest.raises(ValueError):
        analyze([hand()], [ball()], shooting=shooting)


@pytest.mark.parametrize("release", [0, -1, True, 10.0])
def test_invalid_release_frame_rejected(release):
    with pytest.raises(ValueError):
        analyze([hand()], [ball()], release=release)


def test_non_list_hands_rejected():
    with pytest.raises(ValueError):
        analyze({}, [ball()])


def test_non_list_balls_rejected():
    with pytest.raises(ValueError):
        analyze([hand()], {})