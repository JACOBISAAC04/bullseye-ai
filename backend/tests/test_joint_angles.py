"""joint_angles: the single angle source shared by overlay, panel and tips."""

import math
from uuid import uuid4

import pytest

from app.analysis.follow_through_evidence import analyze_follow_through
from app.analysis.joint_angles import (
    landmark_joint_angle,
    pixel_angle,
    landmark_signed_angle,
    pose_side_angles,
    release_angles,
    release_window_frames,
    stored_angles,
)
from app.analysis.shooting_metrics import ShootingMetrics
from app.analysis.single_video_evidence_adapter import adapt_shot


def _pt(x, y, visibility=1.0):
    return {"x": x, "y": y, "visibility": visibility}


def test_pixel_angle_basic_and_degenerate():
    assert pixel_angle((0, -1), (0, 0), (1, 0)) == pytest.approx(90)
    assert pixel_angle((0, -1), (0, 0), (0, 1)) == pytest.approx(180)
    assert pixel_angle((0, 0), (0, 0), (1, 0)) is None


def test_angle_is_computed_in_pixels_not_normalised_coordinates():
    # 1920x1080: a 45 deg angle in normalised units is not 45 deg in pixels.
    w, h = 1920, 1080
    norm = {"shoulder": (0.5, 0.4), "elbow": (0.5, 0.5), "wrist": (0.6, 0.4)}
    landmarks = {f"right_{k}": _pt(x * w, y * h) for k, (x, y) in norm.items()}
    angle = landmark_joint_angle(landmarks, "right", "elbow")
    expected = math.degrees(math.atan2(0.1 * w, 0.1 * h))
    assert angle == pytest.approx(expected)
    assert abs(angle - 45.0) > 10


@pytest.mark.parametrize("joint,landmark", [
    ("elbow", "wrist"), ("hip", "shoulder"), ("knee", "ankle"), ("knee", "hip"),
])
def test_low_visibility_landmark_gives_no_angle(joint, landmark):
    landmarks = {f"left_{name}": _pt(i * 10.0, i * 7.0 + (i % 2) * 30)
                 for i, name in enumerate(
                     ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"))}
    assert landmark_joint_angle(landmarks, "left", joint) is not None
    landmarks[f"left_{landmark}"]["visibility"] = 0.49
    assert landmark_joint_angle(landmarks, "left", joint) is None


def test_missing_visibility_counts_as_not_visible():
    landmarks = {"right_hip": {"x": 0, "y": 0}, "right_knee": _pt(0, 10),
                 "right_ankle": _pt(10, 10)}
    assert landmark_joint_angle(landmarks, "right", "knee") is None


def test_stored_angles_keys():
    assert set(stored_angles({})) == {
        f"{side}_{joint}_angle" for side in ("left", "right")
        for joint in ("elbow", "hip", "knee", "shoulder", "wrist")
    }


def test_shoulder_and_wrist_angles_are_gated():
    def point(x, y, visibility=0.9):
        return {"x": x, "y": y, "visibility": visibility}
    pose = {"right_hip": point(0, 100), "right_shoulder": point(0, 0), "right_elbow": point(50, 0),
            "right_wrist": point(50, -50), "right_index": point(50, -80)}
    angles = stored_angles(pose)
    assert angles["right_shoulder_angle"] == pytest.approx(90.0)
    assert angles["right_wrist_angle"] == pytest.approx(180.0)
    pose["right_index"]["visibility"] = 0.49
    assert stored_angles(pose)["right_wrist_angle"] is None


def test_signed_angle_keeps_the_bend_direction():
    def pose(index_x):
        return {"right_elbow": {"x": 0, "y": 50, "visibility": 1.0},
                "right_wrist": {"x": 0, "y": 0, "visibility": 1.0},
                "right_index": {"x": index_x, "y": -20, "visibility": 1.0}}
    back, forward = (landmark_signed_angle(pose(x), "right", "wrist") for x in (-10, 10))
    assert back == pytest.approx(-forward)
    assert abs(back) == pytest.approx(landmark_joint_angle(pose(10), "right", "wrist"))


def test_pose_side_angles_requires_detected_pose_and_valid_values():
    pose = {"pose_detected": True, "right_elbow_angle": 150.0,
            "right_hip_angle": 190.0, "right_knee_angle": float("nan")}
    assert pose_side_angles(pose, "right") == (150.0, None, None)
    assert pose_side_angles({**pose, "pose_detected": False}, "right") == (None, None, None)
    assert pose_side_angles(None, "right") == (None, None, None)


def test_release_window_frames():
    assert release_window_frames(30) == 5
    assert release_window_frames(23.976) == 4
    with pytest.raises(ValueError):
        release_window_frames(0)


def test_release_rule():
    frames = [{"pose_detected": True, "right_elbow_angle": e,
               "right_hip_angle": 160.0 + i, "right_knee_angle": 150.0 + i}
              for i, e in enumerate([90, 95, 100, 150, 170, 165, 120, 100, 179])]
    r = release_angles(frames, release_frame=3, end_frame=20, fps=30, arm="right")
    assert (r["elbow_angle"], r["angle_frame"], r["window_end"]) == (170, 5, 8)
    assert r["release_frame_elbow_angle"] == 100
    assert (r["hip_angle"], r["knee_angle"]) == (162.0, 152.0)   # release frame


def _full_pose(frame, elbow, hip, knee, wrist_up=True):
    return {
        "frame": frame, "pose_detected": True,
        "right_elbow_angle": elbow, "right_hip_angle": hip,
        "right_knee_angle": knee,
        "right_shoulder": _pt(100, 100), "right_elbow": _pt(100, 130),
        "right_wrist": _pt(100, 50 if wrist_up else 150),
        "right_hip": _pt(100, 200),
    }


def test_overlay_panel_and_tips_read_identical_values():
    """ShootingMetrics (overlay + tips) and the Phase 30 adapter (panel)
    report the same frames and values for set, release and follow-through."""
    elbows = {14: 120, 15: 100, 16: 95, 17: 110, 18: 130, 19: 150,
              20: 155, 21: 168, 22: 172, 23: 171, 24: 166, 25: 170,
              26: 172, 27: 173, 28: 171}
    poses = []
    for frame in range(1, 41):
        elbow = elbows.get(frame)
        poses.append(_full_pose(frame, elbow, 150.0 + frame / 10, 140.0 + frame / 10)
                     if elbow is not None else {"frame": frame, "pose_detected": False})
    shot = {"shot_number": 1, "arm": "right", "start_frame": 10,
            "release_frame": 20, "end_frame": 35, "trajectory": []}
    fps = 30.0

    overlay = ShootingMetrics()._analyze_shot(shot, "right", poses, [], fps, None)
    panel = adapt_shot(str(uuid4()), shot, poses, fps=fps)
    m = panel["metrics"]

    assert panel["phases"]["setup"] == overlay["set_frame"] == 16
    assert panel["phases"]["follow_through"] == overlay["follow_through_frame"]
    for joint in ("elbow", "hip", "knee"):
        assert m[f"{joint}_angle_setup"]["value"] == overlay["set"][f"{joint}_angle"]
        assert m[f"{joint}_angle_release"]["value"] == overlay["release"][f"{joint}_angle"]
        assert (m[f"{joint}_angle_follow_through"]["value"]
                == overlay["follow_through"][f"{joint}_angle"])
    assert m["elbow_angle_release"]["evidence_frames"] == [overlay["release"]["angle_frame"]]

    card = analyze_follow_through(
        poses, release_frame=20, end_frame=35, shooting_hand="right",
        follow_through_frame=panel["phases"]["follow_through"], fps=fps,
    )
    assert card["elbow_angle_release_degrees"] == pytest.approx(overlay["release"]["elbow_angle"])
    assert card["elbow_angle_follow_through_degrees"] == pytest.approx(
        overlay["follow_through"]["elbow_angle"])
