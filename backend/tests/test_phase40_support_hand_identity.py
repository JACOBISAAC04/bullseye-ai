"""Phase 40: physical support hand depends on shooting arm."""

import pytest

from app.analysis.support_thumb_evidence import assess_support_thumb


def hand(side, frame=12):
    return {
        "frame": frame,
        "handedness": side,
        "landmarks": {
            "wrist": {"x": 100.0, "y": 100.0},
            "thumb_cmc": {"x": 110.0, "y": 90.0},
            "thumb_mcp": {"x": 120.0, "y": 80.0},
            "thumb_ip": {"x": 130.0, "y": 70.0},
            "thumb_tip": {"x": 140.0, "y": 60.0},
        },
    }


def test_right_shooter_uses_left_support_hand():
    result = assess_support_thumb(
        [hand("left"), hand("right")],
        release_frame=12,
        shooting_hand="right",
    )

    assert result["support_hand"] == "left"
    assert result["status"] == "observed_descriptive_only"
    assert result["thumbing_detected"] is None


def test_left_shooter_uses_right_support_hand():
    result = assess_support_thumb(
        [hand("left"), hand("right")],
        release_frame=12,
        shooting_hand="left",
    )

    assert result["support_hand"] == "right"
    assert result["status"] == "observed_descriptive_only"
    assert result["thumbing_detected"] is None


def test_left_shooter_does_not_use_left_hand_as_support():
    result = assess_support_thumb(
        [hand("left")],
        release_frame=12,
        shooting_hand="left",
    )

    assert result["support_hand"] == "right"
    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None


def test_unknown_physical_hand_is_not_support_evidence():
    result = assess_support_thumb(
        [hand("unknown")],
        release_frame=12,
        shooting_hand="right",
    )

    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None


@pytest.mark.parametrize("shooting_hand", [
    "unknown", "", None, "LEFT", 1
])
def test_invalid_shooting_hand_rejected(shooting_hand):
    with pytest.raises(ValueError):
        assess_support_thumb(
            [],
            release_frame=12,
            shooting_hand=shooting_hand,
        )