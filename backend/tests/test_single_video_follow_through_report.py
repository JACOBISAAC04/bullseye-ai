from uuid import uuid4

import pytest

from app.analysis.single_video_follow_through_report import (
    analyze_shots_with_follow_through,
)


def shot(number, start, release, end, arm="right"):
    return {
        "shot_number": number,
        "start_frame": start,
        "release_frame": release,
        "end_frame": end,
        "arm": arm,
    }


def pose(frame, arm="right", elbow=150, wrist=None):
    item = {
        "frame": frame,
        "pose_detected": True,
        f"{arm}_elbow_angle": elbow,
    }
    if wrist is not None:
        item[f"{arm}_wrist"] = {
            "x": wrist[0],
            "y": wrist[1],
        }
    return item


def ball(frame, x, y):
    return {
        "frame": frame,
        "ball_detected": True,
        "interpolated": False,
        "ball": {
            "x": x,
            "y": y,
            "confidence": 0.95,
        },
    }


def run(shots, poses=None, balls=None):
    return analyze_shots_with_follow_through(
        str(uuid4()),
        shots,
        [] if poses is None else poses,
        [] if balls is None else balls,
    )


def test_right_handed_follow_through_integrated():
    # Follow-through frame = shot_phases' (first frame within 5 deg of the
    # max after release): 17. Release window (30 fps) = frames 10-15.
    result = run(
        [shot(1, 8, 10, 20)],
        [pose(10, elbow=130), pose(17, elbow=165), pose(18, elbow=164)],
    )
    item = result["shots"][0]
    follow = item["follow_through_2d"]

    assert follow["status"] == "observed_descriptive_only"
    assert follow["elbow_angle_release_degrees"] == 130
    assert follow["elbow_angle_follow_through_degrees"] == 165
    assert "elbow_extension_change_degrees" not in follow
    assert item["follow_through_evidence_frames"] == [10, 17]
    assert item["mechanics"]["phases"]["follow_through"] == 17
    assert item["mechanics"]["metrics"]["elbow_angle_follow_through"]["value"] == 165
    assert item["shot_outcome"] == "unknown"


def test_left_handed_follow_through_integrated():
    result = run(
        [shot(1, 8, 10, 20, "left")],
        [
            pose(10, arm="left", elbow=120),
            pose(17, arm="left", elbow=160),
            pose(18, arm="left", elbow=159),
        ],
    )
    follow = result["shots"][0]["follow_through_2d"]
    assert follow["shooting_hand"] == "left"
    assert follow["elbow_angle_follow_through_degrees"] == 160


def test_missing_pose_reports_insufficient_evidence():
    result = run([shot(1, 8, 10, 16)])
    item = result["shots"][0]

    assert (
        item["follow_through_2d"]["status"]
        == "insufficient_evidence"
    )
    assert item["follow_through_evidence_frames"] == []


def test_wrist_movement_integrated():
    result = run(
        [shot(1, 8, 10, 20)],
        [
            pose(10, elbow=None, wrist=(100, 300)),
            pose(17, elbow=160, wrist=(110, 270)),
            pose(18, elbow=158),
        ],
    )
    follow = result["shots"][0]["follow_through_2d"]
    assert follow["wrist_vertical_change_pixels"] == 30
    assert follow["elbow_angle_release_degrees"] is None


def test_arc_and_follow_through_coexist():
    result = run(
        [shot(1, 8, 10, 20)],
        [pose(10, elbow=130), pose(17, elbow=165), pose(18, elbow=164)],
        [
            ball(10, 100, 300),
            ball(11, 110, 280),
            ball(12, 120, 265),
            ball(13, 130, 255),
            ball(14, 140, 250),
        ],
    )
    item = result["shots"][0]
    assert (
        item["trajectory_2d"]["status"]
        == "observed_descriptive_only"
    )
    assert (
        item["follow_through_2d"]["status"]
        == "observed_descriptive_only"
    )
    assert item["mechanics"]["metrics"]["release_angle"]["value"] is None
    assert item["mechanics"]["metrics"]["ball_arc"]["value"] is None


def test_two_shots_have_independent_follow_through():
    result = run(
        [
            shot(1, 8, 10, 20),
            shot(2, 21, 30, 40, "left"),
        ],
        [
            pose(10, elbow=120),
            pose(17, elbow=160),
            pose(18, elbow=159),
            pose(30, arm="left", elbow=130),
            pose(37, arm="left", elbow=170),
            pose(38, arm="left", elbow=169),
        ],
    )
    assert result["shot_count"] == 2
    assert result["shots"][0]["follow_through_evidence_frames"] == [10, 17]
    assert result["shots"][1]["follow_through_evidence_frames"] == [30, 37]


def test_outside_window_not_used():
    result = run(
        [shot(1, 8, 10, 12)],
        [pose(10, elbow=120), pose(14, elbow=170)],
    )
    assert (
        result["shots"][0]["follow_through_2d"]["status"]
        == "insufficient_evidence"
    )


def test_no_hand_mechanics_fabrication():
    result = run(
        [shot(1, 8, 10, 16)],
        [pose(10, elbow=130), pose(14, elbow=165)],
    )
    metrics = result["shots"][0]["mechanics"]["metrics"]
    for name in (
        "support_thumb_thumbing",
        "shooting_finger_alignment",
        "grip_assessment",
        "landing_balance",
    ):
        assert metrics[name]["state"] == "not_assessed"


def test_unknown_shot_outcome_preserved():
    result = run(
        [shot(1, 8, 10, 16)],
        [pose(10, elbow=130), pose(14, elbow=165)],
    )
    item = result["shots"][0]
    assert item["shot_outcome"] == "unknown"
    assert item["mechanics"]["shot_outcome"] == "unknown"


def test_empty_shots():
    result = run([])
    assert result["shot_count"] == 0
    assert result["shots"] == []


def test_duplicate_shots_rejected():
    with pytest.raises(ValueError):
        run([
            shot(1, 8, 10, 14),
            shot(1, 18, 20, 24),
        ])


def test_invalid_window_rejected():
    with pytest.raises(ValueError):
        run([shot(1, 8, 20, 14)])


def test_invalid_hand_rejected():
    with pytest.raises(ValueError):
        run([shot(1, 8, 10, 14, "unknown")])


def test_duplicate_pose_frames_rejected():
    with pytest.raises(ValueError):
        run(
            [shot(1, 8, 10, 14)],
            [pose(10), pose(10), pose(14)],
        )


def test_false_pose_detection_not_used():
    first = pose(10, elbow=120)
    first["pose_detected"] = False
    result = run(
        [shot(1, 8, 10, 14)],
        [first, pose(14, elbow=170)],
    )
    assert (
        result["shots"][0]["follow_through_2d"]["status"]
        == "insufficient_evidence"
    )