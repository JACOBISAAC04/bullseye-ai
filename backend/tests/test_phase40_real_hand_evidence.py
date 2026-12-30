"""Phase 40: real MediaPipe hand landmarks lack visibility fields."""

from app.analysis.support_thumb_evidence import assess_support_thumb


def observed_hand():
    return {
        "frame": 12,
        "handedness": "left",
        "model_handedness": "Right",
        "model_handedness_score": 0.95,
        "coordinate_system": "2d_image_pixels",
        "landmarks": {
            "wrist": {"x": 100.0, "y": 100.0},
            "thumb_cmc": {"x": 110.0, "y": 90.0},
            "thumb_mcp": {"x": 120.0, "y": 80.0},
            "thumb_ip": {"x": 130.0, "y": 70.0},
            "thumb_tip": {"x": 140.0, "y": 60.0},
        },
    }


def test_real_mediapipe_landmarks_are_descriptive_only():
    result = assess_support_thumb(
        [observed_hand()],
        release_frame=12,
    )

    assert result["status"] == "observed_descriptive_only"
    assert result["thumbing_detected"] is None
    assert result["evidence_frame"] == 12
    assert result["thumb_landmarks_2d"]["thumb_tip"] == {
        "x": 140.0,
        "y": 60.0,
    }


def test_unassigned_hand_is_not_assessed():
    item = observed_hand()
    item["handedness"] = "unknown"

    result = assess_support_thumb(
        [item],
        release_frame=12,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None


def test_invalid_thumb_coordinate_is_not_assessed():
    item = observed_hand()
    item["landmarks"]["thumb_tip"]["x"] = float("nan")

    result = assess_support_thumb(
        [item],
        release_frame=12,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None


def test_missing_thumb_tip_is_not_assessed():
    item = observed_hand()
    del item["landmarks"]["thumb_tip"]

    result = assess_support_thumb(
        [item],
        release_frame=12,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None