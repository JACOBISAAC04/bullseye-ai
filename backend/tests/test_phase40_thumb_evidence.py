"""Phase 40: conservative left-support-thumb evidence contract.

A hand pose is not proof of thumb force or shooting interference.
"""

import pytest

from app.analysis.support_thumb_evidence import assess_support_thumb


def landmark(x, y, visibility=0.95):
    return {"x": x, "y": y, "visibility": visibility}


def observation(
    *,
    frame=12,
    hand="left",
    thumb_visible=True,
    wrist_visible=True,
):
    landmarks = {
        "wrist": landmark(100, 100),
        "thumb_cmc": landmark(110, 90),
        "thumb_mcp": landmark(120, 80),
        "thumb_ip": landmark(130, 70),
        "thumb_tip": landmark(140, 60),
    }

    if not thumb_visible:
        landmarks["thumb_tip"]["visibility"] = 0.1

    if not wrist_visible:
        landmarks["wrist"]["visibility"] = 0.1

    return {
        "frame": frame,
        "handedness": hand,
        "landmarks": landmarks,
    }


def test_missing_hand_observations_are_unassessed():
    result = assess_support_thumb([], release_frame=12)

    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None


def test_visible_thumb_is_not_proof_of_thumbing():
    result = assess_support_thumb(
        [observation()],
        release_frame=12,
    )

    assert result["thumbing_detected"] is None
    assert result["status"] != "thumbing_confirmed"


def test_occluded_thumb_is_not_assessed():
    result = assess_support_thumb(
        [observation(thumb_visible=False)],
        release_frame=12,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None


def test_occluded_wrist_is_not_assessed():
    result = assess_support_thumb(
        [observation(wrist_visible=False)],
        release_frame=12,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None


def test_wrong_hand_cannot_support_left_thumb_assessment():
    result = assess_support_thumb(
        [observation(hand="right")],
        release_frame=12,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None


def test_outside_release_window_is_not_assessed():
    result = assess_support_thumb(
        [observation(frame=40)],
        release_frame=12,
    )

    assert result["status"] == "insufficient_evidence"
    assert result["thumbing_detected"] is None


def test_invalid_release_frame_is_rejected():
    with pytest.raises(ValueError):
        assess_support_thumb(
            [observation()],
            release_frame=0,
        )


def test_duplicate_frame_hand_observation_is_rejected():
    with pytest.raises(ValueError):
        assess_support_thumb(
            [observation(), observation()],
            release_frame=12,
        )