"""Phase 40: conservative hand-to-pose wrist association."""

import pytest

from app.analysis.hand_pose_association import associate_hands_to_pose


def point(x, y, visibility=0.95):
    return {"x": x, "y": y, "visibility": visibility}


def pose(left=(100, 100), right=(300, 100)):
    return {
        "frame": 12,
        "pose_detected": True,
        "left_wrist": point(*left),
        "right_wrist": point(*right),
    }


def hand(x, y, label="Right"):
    return {
        "frame": 12,
        "handedness": "unknown",
        "model_handedness": label,
        "model_handedness_score": 0.95,
        "landmarks": {
            "wrist": {"x": x, "y": y},
            "thumb_cmc": {"x": x + 1, "y": y},
            "thumb_mcp": {"x": x + 2, "y": y},
            "thumb_ip": {"x": x + 3, "y": y},
            "thumb_tip": {"x": x + 4, "y": y},
        },
    }


def test_matches_left_wrist_despite_opposite_model_label():
    matched = associate_hands_to_pose(
        [hand(104, 102, label="Right")],
        pose(),
    )

    assert len(matched) == 1
    assert matched[0]["handedness"] == "left"
    assert matched[0]["model_handedness"] == "Right"


def test_matches_both_hands_without_duplicate_identity():
    matched = associate_hands_to_pose(
        [hand(102, 100), hand(298, 100)],
        pose(),
    )

    assert [item["handedness"] for item in matched] == [
        "left",
        "right",
    ]


def test_far_away_hand_remains_unknown():
    matched = associate_hands_to_pose(
        [hand(900, 900)],
        pose(),
    )

    assert matched[0]["handedness"] == "unknown"


def test_ambiguous_midpoint_remains_unknown():
    matched = associate_hands_to_pose(
        [hand(200, 100)],
        pose(),
    )

    assert matched[0]["handedness"] == "unknown"


def test_low_visibility_pose_wrist_cannot_assign_identity():
    frame = pose()
    frame["left_wrist"]["visibility"] = 0.1

    matched = associate_hands_to_pose(
        [hand(102, 100)],
        frame,
    )

    assert matched[0]["handedness"] == "unknown"


def test_no_pose_detection_cannot_assign_identity():
    frame = pose()
    frame["pose_detected"] = False

    matched = associate_hands_to_pose(
        [hand(102, 100)],
        frame,
    )

    assert matched[0]["handedness"] == "unknown"


def test_mismatched_frame_rejected():
    observation = hand(102, 100)
    observation["frame"] = 13

    with pytest.raises(ValueError):
        associate_hands_to_pose(
            [observation],
            pose(),
        )


def test_duplicate_near_left_hands_remain_unassigned():
    matched = associate_hands_to_pose(
        [hand(102, 100), hand(105, 100)],
        pose(),
    )

    assert all(
        item["handedness"] == "unknown"
        for item in matched
    )


def test_input_observations_are_not_mutated():
    original = hand(102, 100)
    matched = associate_hands_to_pose(
        [original],
        pose(),
    )

    assert original["handedness"] == "unknown"
    assert matched[0]["handedness"] == "left"