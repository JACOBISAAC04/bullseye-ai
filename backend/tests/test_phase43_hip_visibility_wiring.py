"""Pose landmarks carry pixel coordinates, depth and visibility.

Since angle-unify every landmark (not only hips and wrists) exports its
visibility, and the stored angles are gated pixel-space values.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("mediapipe")

import mediapipe as mp  # noqa: E402

from app.analysis.pose_analyzer import PoseAnalyzer  # noqa: E402

JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")


def _analyzer():
    analyzer = PoseAnalyzer.__new__(PoseAnalyzer)   # no MediaPipe models
    analyzer.mp_pose = mp.solutions.pose
    return analyzer


def _landmarks(overrides=None):
    overrides = overrides or {}
    marks = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.0)
             for _ in range(33)]
    spots = {"shoulder": (0.5, 0.2), "elbow": (0.5, 0.4), "wrist": (0.6, 0.6),
             "hip": (0.5, 0.6), "knee": (0.5, 0.8), "ankle": (0.6, 0.8)}
    for side in ("LEFT", "RIGHT"):
        for joint, (x, y) in spots.items():
            index = getattr(mp.solutions.pose.PoseLandmark, f"{side}_{joint.upper()}")
            marks[index] = SimpleNamespace(
                x=x, y=y, z=0.25,
                visibility=overrides.get((side.lower(), joint), 0.9),
            )
    return marks


def test_every_landmark_exports_pixels_depth_and_visibility():
    payload = _analyzer().landmark_payload(_landmarks(), 1000, 500)
    assert payload["pose_detected"] is True
    for side in ("left", "right"):
        for joint in JOINTS:
            point = payload[f"{side}_{joint}"]
            assert set(point) == {"x", "y", "z", "visibility"}
            assert point["visibility"] == 0.9
            assert point["z"] == 0.25
    assert payload["right_hip"]["x"] == 500.0
    assert payload["right_hip"]["y"] == 300.0


def test_stored_angles_are_pixel_space():
    # 1000x500 px: elbow vectors (0, -100) and (100, 100) px -> 135 deg.
    # In normalised units ((0, -0.2), (0.1, 0.2)) it would be ~116.6 deg.
    payload = _analyzer().landmark_payload(_landmarks(), 1000, 500)
    assert payload["right_elbow_angle"] == pytest.approx(135.0)
    assert payload["left_knee_angle"] == pytest.approx(90.0)


def test_low_visibility_knee_blocks_hip_and_knee_angles():
    payload = _analyzer().landmark_payload(
        _landmarks({("right", "knee"): 0.3}), 1000, 500,
    )
    assert payload["right_hip_angle"] is None
    assert payload["right_knee_angle"] is None
    assert payload["right_elbow_angle"] is not None
    assert payload["left_knee_angle"] is not None
