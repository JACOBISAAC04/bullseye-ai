"""B6: the pose overlay video belongs in the job folder, not data/analyzed."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.analysis.pose_analyzer import PoseAnalyzer
from app.api import video


class _Stop(Exception):
    pass


@pytest.fixture(autouse=True)
def _no_orientation_normalisation(monkeypatch):
    """These tests use placeholder clip paths; normalisation is tested elsewhere."""
    monkeypatch.setattr(video, "normalize_analysis_video", lambda source, output_dir: Path(source))
    # Placeholder clips cannot be probed; the input-quality gate is tested elsewhere.
    monkeypatch.setattr(video.input_quality, "probe_video",
                        lambda path: {"width": 1280, "height": 720, "fps": 30.0, "frame_count": 10})
    monkeypatch.setattr(video.input_quality, "sample_rim_presence",
                        lambda *args, **kwargs: {"sampled_frames": 10, "rim_found_frames": 10, "rim_fraction": 1.0})


def test_pipeline_passes_job_folder_to_pose(tmp_path, monkeypatch):
    monkeypatch.delenv("BULLSEYE_PARALLEL_DETECTION", raising=False)
    monkeypatch.setattr(video, "detect_video", lambda *args, **kwargs: None)
    seen = {}

    class FakePose:
        def analyze_video(self, video_path, **kwargs):
            seen.update(kwargs)
            raise _Stop()

    monkeypatch.setattr(video, "PoseAnalyzer", FakePose)
    with pytest.raises(_Stop):
        video.run_full_analysis(tmp_path / "clip.mp4", "video3", output_root=tmp_path / "runs")
    assert Path(seen["output_dir"]) == tmp_path / "runs" / "video3"


def _blank_video(path, frames=5, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, size)
    for _ in range(frames):
        writer.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    writer.release()


def test_pose_overlay_written_to_given_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clip = tmp_path / "clip.avi"
    _blank_video(clip)
    job = tmp_path / "job"
    with pytest.raises(ValueError, match="No pose detected"):
        PoseAnalyzer().analyze_video(str(clip), output_dir=job)
    assert (job / "clip_pose.mp4").is_file()
    assert not (tmp_path / "data").exists()


def test_pose_overlay_default_folder_unchanged(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clip = tmp_path / "clip.avi"
    _blank_video(clip)
    with pytest.raises(ValueError, match="No pose detected"):
        PoseAnalyzer().analyze_video(str(clip))
    assert (tmp_path / "data" / "analyzed" / "clip_pose.mp4").is_file()
