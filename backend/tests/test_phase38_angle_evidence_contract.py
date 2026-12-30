"""Phase 38: measured elbow/hip/knee values reach shot evidence safely.

Since angle-unify the angles are the gated pixel-space values from
joint_angles (the same ones PoseAnalyzer stores on each pose frame).
"""

import uuid

from app.analysis.joint_angles import landmark_joint_angle
from app.analysis.single_video_evidence_adapter import adapt_shots


def point(x, y, visibility=0.99):
    return {"x": x, "y": y, "visibility": visibility}


def shot():
    return [{
        "shot_number": 1,
        "arm": "right",
        "start_frame": 10,
        "release_frame": 12,
        "end_frame": 15,
    }]


def frame(number, angles):
    elbow, hip, knee = angles
    return {
        "frame": number,
        "pose_detected": True,
        "right_elbow_angle": elbow,
        "right_hip_angle": hip,
        "right_knee_angle": knee,
    }


def make_angles(wrist_visibility=0.99, knee_visibility=0.99,
                ankle_visibility=0.99):
    landmarks = {
        "right_shoulder": point(100, 0),
        "right_elbow": point(100, 100),
        "right_wrist": point(200, 100, wrist_visibility),
        "right_hip": point(100, 100),
        "right_knee": point(200, 100, knee_visibility),
        "right_ankle": point(200, 200, ankle_visibility),
    }
    return tuple(
        landmark_joint_angle(landmarks, "right", joint)
        for joint in ("elbow", "hip", "knee")
    )


def _release_metrics(angles):
    reports = adapt_shots(
        str(uuid.uuid4()), shot(), [frame(12, angles)], fps=30,
    )
    return reports[0]["metrics"]


def test_visible_angles_reach_shot_mechanics():
    metrics = _release_metrics(make_angles())

    assert metrics["elbow_angle_release"]["value"] == 90
    assert metrics["hip_angle_release"]["value"] == 90
    assert metrics["knee_angle_release"]["value"] == 90
    # One pose frame cannot establish a set point (shot_phases needs 3).
    assert metrics["elbow_angle_setup"]["state"] == "insufficient_evidence"


def test_invisible_wrist_does_not_create_elbow_evidence():
    metrics = _release_metrics(make_angles(wrist_visibility=0.1))

    assert metrics["elbow_angle_release"]["value"] is None
    assert metrics["elbow_angle_release"]["state"] == "not_visible"
    assert metrics["hip_angle_release"]["value"] == 90


def test_invisible_knee_does_not_create_hip_or_knee_evidence():
    metrics = _release_metrics(make_angles(knee_visibility=0.1))

    assert metrics["hip_angle_release"]["value"] is None
    assert metrics["knee_angle_release"]["value"] is None
    assert metrics["elbow_angle_release"]["value"] == 90


def test_invisible_ankle_does_not_create_knee_evidence():
    metrics = _release_metrics(make_angles(ankle_visibility=0.1))

    assert metrics["knee_angle_release"]["value"] is None
    assert metrics["hip_angle_release"]["value"] == 90
