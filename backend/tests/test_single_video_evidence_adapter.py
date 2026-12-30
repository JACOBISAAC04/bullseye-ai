from uuid import uuid4

import pytest

from app.analysis.single_video_evidence_adapter import (
    adapt_shot,
    adapt_shots,
)


@pytest.fixture
def job_id():
    return str(uuid4())


@pytest.fixture
def shot():
    return {
        "shot_number": 1,
        "arm": "right",
        "start_frame": 10,
        "release_frame": 20,
        "end_frame": 40,
        "trajectory": [
            {"frame": 20, "x": 100, "y": 100, "interpolated": True}
        ],
    }


def test_empty_pose_does_not_invent_metrics(job_id, shot):
    result = adapt_shot(job_id, shot, [])
    # No set point / follow-through without pose evidence (shot_phases).
    assert result["phases"]["setup"] is None
    assert result["phases"]["release"] == 20
    assert result["phases"]["follow_through"] is None
    assert result["phases"]["landing"] is None
    assert all(
        item["state"] != "observed" and item["value"] is None
        for item in result["metrics"].values()
    )
    assert result["metrics"]["elbow_angle_setup"]["state"] == "insufficient_evidence"
    assert result["metrics"]["knee_angle_follow_through"]["state"] == "insufficient_evidence"
    assert result["metrics"]["elbow_angle_release"]["state"] == "not_visible"
    assert all(item["reason"] for item in result["metrics"].values())
    assert result["shot_outcome"] == "unknown"


def _arm_pose(frame, elbow, *, wrist_up=True, hip=None, knee=None):
    pose = {
        "frame": frame, "pose_detected": True,
        "right_elbow_angle": elbow,
        "right_shoulder": {"x": 100, "y": 100, "visibility": 1.0},
        "right_wrist": {"x": 100, "y": 50 if wrist_up else 150, "visibility": 1.0},
    }
    if hip is not None:
        pose["right_hip_angle"] = hip
    if knee is not None:
        pose["right_knee_angle"] = knee
    return pose


def test_observed_elbow_setup_and_release(job_id, shot):
    # Set point = smallest elbow angle with the wrist above the shoulder
    # (frames 13-19); release elbow = largest in frames 20-25 at 30 fps.
    poses = [_arm_pose(f, a) for f, a in
             ((13, 100), (15, 92), (17, 95), (19, 120))]
    poses += [_arm_pose(20, 154, hip=150, knee=140), _arm_pose(22, 171),
              _arm_pose(26, 174)]
    result = adapt_shot(job_id, shot, poses, fps=30)
    metrics = result["metrics"]
    assert result["phases"]["setup"] == 15
    assert metrics["elbow_angle_setup"]["value"] == 92
    assert metrics["elbow_angle_setup"]["evidence_frames"] == [15]
    assert metrics["elbow_angle_release"]["value"] == 171
    assert metrics["elbow_angle_release"]["evidence_frames"] == [22]
    assert metrics["hip_angle_release"]["value"] == 150
    assert metrics["knee_angle_release"]["value"] == 140
    assert metrics["knee_angle_release"]["evidence_frames"] == [20]
    # Follow-through = first frame within 5 deg of the max after release.
    assert result["phases"]["follow_through"] == 22
    assert metrics["elbow_angle_follow_through"]["value"] == 171
    # Setup hip was not visible: reported, not invented.
    assert metrics["hip_angle_setup"]["state"] == "not_visible"
    assert "frame 15" in metrics["hip_angle_setup"]["reason"]


def test_hip_requires_explicit_angle(job_id, shot):
    poses = [{
        "frame": 20,
        "pose_detected": True,
        "left_hip": {"x": 2, "y": 3},
        "right_hip": {"x": 4, "y": 3},
    }]
    result = adapt_shot(job_id, shot, poses)
    assert result["metrics"]["hip_angle_release"]["value"] is None


def test_explicit_hip_angle_supported(job_id, shot):
    poses = [{
        "frame": 20,
        "pose_detected": True,
        "right_hip_angle": 143.5,
    }]
    result = adapt_shot(job_id, shot, poses)
    assert result["metrics"]["hip_angle_release"]["value"] == 143.5


def test_pose_not_detected_cannot_supply_angle(job_id, shot):
    poses = [{
        "frame": 20,
        "pose_detected": False,
        "right_elbow_angle": 160,
    }]
    result = adapt_shot(job_id, shot, poses)
    assert result["metrics"]["elbow_angle_release"]["value"] is None


@pytest.mark.parametrize("angle", [None, True, -1, 181, float("nan"), float("inf")])
def test_invalid_pose_angle_ignored(job_id, shot, angle):
    poses = [{
        "frame": 20,
        "pose_detected": True,
        "right_elbow_angle": angle,
    }]
    result = adapt_shot(job_id, shot, poses)
    assert result["metrics"]["elbow_angle_release"]["value"] is None


def test_left_shooting_arm_selected(job_id, shot):
    shot["arm"] = "left"
    poses = [{
        "frame": 20,
        "pose_detected": True,
        "left_elbow_angle": 147,
        "right_elbow_angle": 98,
    }]
    result = adapt_shot(job_id, shot, poses)
    assert result["metrics"]["elbow_angle_release"]["value"] == 147


def test_interpolated_ball_does_not_produce_arc(job_id, shot):
    result = adapt_shot(job_id, shot, [])
    assert result["metrics"]["ball_arc"]["state"] == "not_assessed"
    assert result["metrics"]["release_angle"]["state"] == "not_assessed"


def test_no_grip_or_landing_inference(job_id, shot):
    result = adapt_shot(job_id, shot, [])
    for name in (
        "support_thumb_thumbing",
        "shooting_finger_alignment",
        "support_hand_position",
        "grip_assessment",
        "vertical_jump",
        "landing_balance",
        "landing_forward_displacement",
    ):
        assert result["metrics"][name]["state"] == "not_assessed"


def test_duplicate_pose_frames_rejected(job_id, shot):
    poses = [
        {"frame": 20, "pose_detected": True},
        {"frame": 20, "pose_detected": True},
    ]
    with pytest.raises(ValueError):
        adapt_shot(job_id, shot, poses)


def test_invalid_shot_order_rejected(job_id, shot):
    shot["release_frame"] = 50
    with pytest.raises(ValueError):
        adapt_shot(job_id, shot, [])


def test_unknown_shooting_arm_rejected(job_id, shot):
    shot["arm"] = None
    with pytest.raises(ValueError):
        adapt_shot(job_id, shot, [])


def test_multiple_shots(job_id, shot):
    second = dict(shot, shot_number=2)
    result = adapt_shots(job_id, [shot, second], [])
    assert len(result) == 2
    assert [item["shot_number"] for item in result] == [1, 2]


def test_duplicate_shot_numbers_rejected(job_id, shot):
    with pytest.raises(ValueError):
        adapt_shots(job_id, [shot, dict(shot)], [])


def test_missing_pose_frame_not_fabricated(job_id, shot):
    poses = [{
        "frame": 19,
        "pose_detected": True,
        "right_elbow_angle": 140,
    }]
    result = adapt_shot(job_id, shot, poses)
    assert result["metrics"]["elbow_angle_release"]["value"] is None