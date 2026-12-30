"""Release elbow/arm angles: max elbow angle in [release, release + 0.15 s]."""

import math

import pytest

from app.analysis.joint_angles import stored_angles
from app.analysis.shooting_metrics import ShootingMetrics


def _pose(elbow_deg, side="right", hip_knee=(160.0, 170.0)):
    """Pose whose elbow (shoulder-elbow-wrist) angle is ``elbow_deg``.

    Shoulder above the elbow; the wrist is placed at the requested interior
    angle. ``None`` -> no wrist (angle not computable). Angles are stored
    on the frame the way PoseAnalyzer does (joint_angles.stored_angles)."""
    shoulder = {"x": 100.0, "y": 100.0, "visibility": 1.0}
    elbow = {"x": 100.0, "y": 150.0, "visibility": 1.0}
    pose = {
        "pose_detected": True,
        f"{side}_shoulder": shoulder,
        f"{side}_elbow": elbow,
        f"{side}_hip": {"x": 100.0, "y": 250.0, "visibility": 1.0},
        f"{side}_knee": {"x": 110.0, "y": 330.0, "visibility": 1.0},
        f"{side}_ankle": {"x": 110.0, "y": 410.0, "visibility": 1.0},
    }
    if elbow_deg is not None:
        a = math.radians(elbow_deg)
        # Vector elbow->shoulder points up (0, -1); rotate by the angle.
        pose[f"{side}_wrist"] = {"x": 100.0 + 50 * math.sin(a), "y": 150.0 - 50 * math.cos(a),
                                 "visibility": 1.0}
    pose.update(stored_angles(pose))
    return pose


def _release(elbows, release=3, end=None, fps=30.0):
    frames = [_pose(e) for e in elbows]
    return ShootingMetrics()._calculate_release_metrics(
        release, None, None, None, frames, [], "right", fps, None, end_frame=end,
    )


def test_window_frames_from_fps():
    assert ShootingMetrics.release_angle_window_frames(30) == 5
    assert ShootingMetrics.release_angle_window_frames(30.000925) == 5
    assert ShootingMetrics.release_angle_window_frames(23.976) == 4
    assert ShootingMetrics.release_angle_window_frames(60) == 9
    for bad in (0, -1, float("nan"), float("inf"), None, "30", True):
        with pytest.raises(ValueError):
            ShootingMetrics.release_angle_window_frames(bad)


def test_uses_max_elbow_in_window_and_records_frame():
    #        frame: 1    2    3*   4    5    6    7    8    9
    r = _release([80, 85, 90, 130, 159, 165, 150, 140, 175], release=3)
    assert r["frame"] == 3                         # release frame unchanged
    assert r["angle_window"] == {"method": "max_elbow_angle", "start_frame": 3,
                                 "end_frame": 8, "seconds": 0.15}
    assert r["angle_frame"] == 6                   # 175 at frame 9 is outside
    assert r["elbow_angle"] == pytest.approx(165, abs=1e-6)
    assert r["release_frame_elbow_angle"] == pytest.approx(90, abs=1e-6)


def test_frames_before_release_are_ignored():
    r = _release([178, 178, 100, 110, 120, 105, 101, 100], release=3)
    assert r["angle_frame"] == 5
    assert r["elbow_angle"] == pytest.approx(120, abs=1e-6)


def test_ties_take_the_earliest_frame():
    r = _release([0, 0, 150, 160, 160, 120, 110, 100], release=3)
    assert r["angle_frame"] == 4


def test_window_clipped_to_shot_end_and_video_length():
    r = _release([90, 90, 90, 100, 170], release=3, end=4)
    assert r["angle_window"]["end_frame"] == 4 and r["angle_frame"] == 4
    r = _release([90, 90, 90, 100, 120], release=3)
    assert r["angle_window"]["end_frame"] == 5 and r["angle_frame"] == 5


def test_missing_angles_are_skipped_and_none_when_all_missing():
    r = _release([90, 90, None, None, 140, None, None, None], release=3)
    assert r["angle_frame"] == 5
    r = _release([90, 90, None, None, None, None, None, None], release=3)
    assert r["angle_frame"] is None
    assert r["elbow_angle"] is None
    assert r["arm_extension_ratio"] is None


def test_arm_extension_taken_at_the_angle_frame():
    r = _release([90, 90, 90, 180, 120, 100, 100, 100], release=3)
    assert r["angle_frame"] == 4
    assert r["arm_extension_ratio"] == pytest.approx(1.0, abs=1e-6)   # straight arm
    bent = _release([90, 90, 90, 90, 90, 90, 90, 90], release=3)
    assert bent["arm_extension_ratio"] == pytest.approx(math.sqrt(2) / 2, abs=1e-6)


def test_hip_and_knee_stay_at_the_release_frame():
    frames = [_pose(e) for e in (90, 90, 90, 170, 100, 100, 100, 100)]
    frames[3]["right_knee"] = {"x": 200.0, "y": 300.0, "visibility": 1.0}   # different hip/knee at frame 4
    frames[3].update(stored_angles(frames[3]))
    r = ShootingMetrics()._calculate_release_metrics(3, None, None, None, frames, [], "right", 30.0, None)
    ref = ShootingMetrics()._side_angles(frames[2], "right")
    assert r["angle_frame"] == 4
    assert r["hip_angle"] == pytest.approx(ref[1]) and r["knee_angle"] == pytest.approx(ref[2])
