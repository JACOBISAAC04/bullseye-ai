"""Unidentified hands must not interrupt support-thumb evidence."""

from app.analysis.support_thumb_evidence import assess_support_thumb


def observation(side, frame=10):
    return {
        "frame": frame,
        "handedness": side,
        "coordinate_system": "2d_image_pixels",
        "landmarks": {
            "wrist": {"x": 100, "y": 100},
            "thumb_cmc": {"x": 110, "y": 100},
            "thumb_mcp": {"x": 120, "y": 100},
            "thumb_ip": {"x": 130, "y": 100},
            "thumb_tip": {"x": 140, "y": 100},
        },
    }


def test_two_unknown_hands_same_frame_do_not_raise():
    result = assess_support_thumb(
        [observation("unknown"), observation("unknown")],
        release_frame=10,
        shooting_hand="right",
    )

    assert result["status"] == "insufficient_evidence"
    assert result["thumb_landmarks_2d"] is None
    assert result["thumbing_detected"] is None


def test_unknown_hands_do_not_mask_valid_support_hand():
    result = assess_support_thumb(
        [
            observation("unknown"),
            observation("unknown"),
            observation("left"),
        ],
        release_frame=10,
        shooting_hand="right",
    )

    assert result["status"] == "observed_descriptive_only"
    assert result["support_hand"] == "left"
    assert result["thumbing_detected"] is None


def test_duplicate_identified_support_hand_still_rejected():
    try:
        assess_support_thumb(
            [observation("left"), observation("left")],
            release_frame=10,
            shooting_hand="right",
        )
    except ValueError as exc:
        assert "Duplicate" in str(exc)
    else:
        raise AssertionError("Duplicate identified support hand accepted")


def test_invalid_handedness_still_rejected():
    try:
        assess_support_thumb(
            [observation("not-a-hand")],
            release_frame=10,
            shooting_hand="right",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid handedness accepted")