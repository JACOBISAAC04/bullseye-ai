"""run_full_analysis(output_root=...) must leave the API default unchanged.

The first pipeline stage (YOLO26 person boxes) is replaced by a stub that
records where it was asked to write and then stops the run, so no model runs.
"""

from pathlib import Path

import pytest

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


@pytest.fixture
def first_stage(monkeypatch):
    calls = []

    def fake_detect_video(video_path, output_path, *args, **kwargs):
        calls.append(Path(output_path))
        raise _Stop()

    monkeypatch.setattr(video, "detect_video", fake_detect_video)
    return calls


def test_default_root_is_analyzed_dir(tmp_path, monkeypatch, first_stage):
    monkeypatch.setattr(video, "ANALYZED_DIR", tmp_path / "analyzed")
    with pytest.raises(_Stop):
        video.run_full_analysis(tmp_path / "clip.mp4", "job-a")
    assert first_stage == [tmp_path / "analyzed" / "job-a" / "detections.json"]
    # The default path still tolerates an existing job folder, as before.
    with pytest.raises(_Stop):
        video.run_full_analysis(tmp_path / "clip.mp4", "job-a")


def test_output_root_redirects_job_folder(tmp_path, monkeypatch, first_stage):
    monkeypatch.setattr(video, "ANALYZED_DIR", tmp_path / "analyzed")
    root = tmp_path / "eval" / "runs" / "run1"
    with pytest.raises(_Stop):
        video.run_full_analysis(tmp_path / "clip.mp4", "video3", output_root=root)
    assert first_stage == [root / "video3" / "detections.json"]
    assert not (tmp_path / "analyzed").exists()


def test_output_root_refuses_existing_job_folder(tmp_path, first_stage):
    (tmp_path / "video3").mkdir()
    with pytest.raises(FileExistsError):
        video.run_full_analysis(tmp_path / "clip.mp4", "video3", output_root=tmp_path)
    assert first_stage == []


@pytest.mark.parametrize("job_id", ["", ".", "..", "a/b", "a\\b", "C:x", 7])
def test_output_root_rejects_unsafe_job_id(tmp_path, first_stage, job_id):
    with pytest.raises(ValueError, match="plain folder name"):
        video.run_full_analysis(tmp_path / "clip.mp4", job_id, output_root=tmp_path)
    assert first_stage == [] and list(tmp_path.iterdir()) == []
