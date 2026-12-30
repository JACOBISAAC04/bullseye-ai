"""B5: per-frame time is (frame - 1) / fps everywhere (frame 1 is t = 0)."""

from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
import pytest

from app.analysis.pose_analyzer import PoseAnalyzer
from app.analysis.shooter_pose_recovery import pose_from_landmarks


def _landmarks():
    return [SimpleNamespace(x=0.30 + 0.011 * i, y=0.20 + 0.017 * i, z=0.0, visibility=0.99) for i in range(33)]


def _video(path, frames=4, fps=10.0, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    writer.release()


def test_pose_analyzer_time_starts_at_zero(tmp_path, monkeypatch):
    clip = tmp_path / "clip.avi"
    _video(clip)
    analyzer = PoseAnalyzer()
    detected = SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=_landmarks()))
    monkeypatch.setattr(analyzer, "pose", SimpleNamespace(process=lambda image: detected, close=lambda: None))
    monkeypatch.setattr(analyzer.mp_drawing, "draw_landmarks", lambda *args, **kwargs: None)
    result = analyzer.analyze_video(str(clip), output_dir=tmp_path / "job")
    fps = result["fps"]
    assert [f["frame"] for f in result["frames"]] == [1, 2, 3, 4]
    assert [f["time"] for f in result["frames"]] == pytest.approx([0.0, 1 / fps, 2 / fps, 3 / fps])


@pytest.mark.parametrize("frame_number, expected", [(1, 0.0), (31, 1.0)])
def test_recovered_pose_time_matches(frame_number, expected):
    payload = pose_from_landmarks(_landmarks(), (0, 0, 100, 200), 640, 480, frame_number, 30.0,
                                  mp.solutions.pose.PoseLandmark)
    assert payload["frame"] == frame_number
    assert payload["time"] == pytest.approx(expected)
