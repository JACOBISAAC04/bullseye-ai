"""Phase 41: conservative observed 2D finger-to-rim geometry.

These tests require descriptive projected angles, not an automatic
claim of correct finger alignment or shot accuracy.
"""

import math

import pytest

from app.analysis.finger_rim_alignment import (
    analyze_finger_rim_alignment,
)


def hand(*, side="right", frame=10):
    return {
        "frame": frame,
        "handedness": side,
        "coordinate_system": "2d_image_pixels",
        "landmarks": {
            "index_mcp": {"x": 100.0, "y": 100.0},
            "index_tip": {"x": 120.0, "y": 100.0},
            "middle_mcp": {"x": 100.0, "y": 120.0},
            "middle_tip": {"x": 120.0, "y": 120.0},
        },
    }


def rim():
    return {"x": 190.0, "y": 90.0, "w": 20.0, "h": 20.0}


def analyze(observations=None, rim_box=None, **kwargs):
    parameters = {
        "release_frame": 10,
        "shooting_hand": "right",
        "rim_box": rim() if rim_box is None else rim_box,
    }
    parameters.update(kwargs)
    return analyze_finger_rim_alignment(
        [hand()] if observations is None else observations,
        **parameters,
    )


def test_observed_parallel_fingers_have_projected_angles():
    result = analyze()
    assert result["status"] == "observed"
    assert result["coordinate_system"] == "2d_image_pixels"
    assert result["index_angle_to_rim_degrees"] == pytest.approx(0.0)
    assert result["middle_angle_to_rim_degrees"] == pytest.approx(
        math.degrees(math.atan2(20.0, 80.0))
    )


def test_angles_are_descriptive_not_technique_verdict():
    result = analyze()
    assert result["technique_assessment"] is None
    assert result["alignment_verified"] is False


def test_support_hand_cannot_substitute_for_shooting_hand():
    result = analyze(observations=[hand(side="left")])
    assert result["status"] == "insufficient_evidence"
    assert result["index_angle_to_rim_degrees"] is None


def test_unknown_handedness_is_not_accepted():
    result = analyze(observations=[hand(side="unknown")])
    assert result["status"] == "insufficient_evidence"


def test_wrong_frame_is_not_accepted():
    result = analyze(observations=[hand(frame=11)])
    assert result["status"] == "insufficient_evidence"


def test_missing_rim_is_not_a_zero_degree_measurement():
    result = analyze(rim_box={})
    assert result["status"] == "insufficient_evidence"
    assert result["index_angle_to_rim_degrees"] is None


def test_nonfinite_finger_coordinate_is_rejected():
    observation = hand()
    observation["landmarks"]["index_tip"]["x"] = float("nan")
    result = analyze(observations=[observation])
    assert result["status"] == "insufficient_evidence"


def test_zero_length_finger_direction_is_rejected():
    observation = hand()
    observation["landmarks"]["index_tip"] = {
        "x": 100.0,
        "y": 100.0,
    }
    result = analyze(observations=[observation])
    assert result["status"] == "insufficient_evidence"


def test_ambiguous_duplicate_shooting_hands_are_rejected():
    result = analyze(observations=[hand(), hand()])
    assert result["status"] == "insufficient_evidence"


def test_missing_observations_return_unknown():
    result = analyze(observations=[])
    assert result["status"] == "insufficient_evidence"
    assert result["technique_assessment"] is None


def test_invalid_shooting_hand_raises():
    with pytest.raises(ValueError):
        analyze(shooting_hand="unknown")


def test_invalid_release_frame_raises():
    with pytest.raises(ValueError):
        analyze(release_frame=0)