"""Support-thumb descriptions must respect the physical support hand."""

from app.analysis.support_thumb_evidence import assess_support_thumb


def observation(side):
    return {
        "frame": 10,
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


def test_right_shooter_left_support_thumb_reason():
    result = assess_support_thumb(
        [observation("left")],
        release_frame=10,
        shooting_hand="right",
    )

    assert result["support_hand"] == "left"
    assert "left-thumb" in result["reason"]
    assert result["thumbing_detected"] is None


def test_left_shooter_right_support_thumb_reason():
    result = assess_support_thumb(
        [observation("right")],
        release_frame=10,
        shooting_hand="left",
    )

    assert result["support_hand"] == "right"
    assert "right-thumb" in result["reason"]
    assert "left-thumb" not in result["reason"]
    assert result["thumbing_detected"] is None