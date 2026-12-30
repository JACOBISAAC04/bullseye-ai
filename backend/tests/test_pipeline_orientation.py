"""run_full_analysis analyses the orientation-normalised video in every stage."""

from pathlib import Path

import pytest

from app.api import video


class _Stop(Exception):
    pass


def test_stages_receive_normalised_video(tmp_path, monkeypatch):
    calls = {}
    upright = tmp_path / "runs" / "clip" / "orientation_normalized.mp4"

    def fake_normalise(source, output_dir):
        calls["normalise"] = (Path(source), Path(output_dir))
        return upright

    def fake_detect(video_path, output_path, *args, **kwargs):
        calls["detect"] = Path(video_path)
        raise _Stop()

    def fake_probe(video_path):
        calls["probe"] = Path(video_path)
        return {"width": 1280, "height": 720, "fps": 30.0, "frame_count": 10}

    def fake_sample(video_path, detect_frame, *args, **kwargs):
        calls["rim_precheck"] = Path(video_path)
        return {"sampled_frames": 10, "rim_found_frames": 10, "rim_fraction": 1.0}

    class FakeHoopDetector:
        def __init__(self, *args, **kwargs):
            pass

        def detect_frame(self, frame):
            return None

    monkeypatch.setattr(video, "normalize_analysis_video", fake_normalise)
    monkeypatch.setattr(video, "detect_video", fake_detect)
    monkeypatch.setattr(video.input_quality, "probe_video", fake_probe)
    monkeypatch.setattr(video.input_quality, "sample_rim_presence", fake_sample)
    monkeypatch.setattr(video, "HoopDetector", FakeHoopDetector)
    with pytest.raises(_Stop):
        video.run_full_analysis(tmp_path / "upload.mp4", "clip", output_root=tmp_path / "runs")
    assert calls["normalise"] == (tmp_path / "upload.mp4", tmp_path / "runs" / "clip")
    assert calls["probe"] == upright
    assert calls["rim_precheck"] == upright
    assert calls["detect"] == upright


def test_input_quality_rejection_stops_before_detection(tmp_path, monkeypatch):
    upright = tmp_path / "upright.mp4"

    def must_not_run(*args, **kwargs):
        raise AssertionError("detection ran on a rejected video")

    monkeypatch.setattr(video, "normalize_analysis_video", lambda source, output_dir: upright)
    monkeypatch.setattr(video, "detect_video", must_not_run)
    monkeypatch.setattr(video.input_quality, "probe_video",
                        lambda path: {"width": 320, "height": 240, "fps": 7.5, "frame_count": 10})
    with pytest.raises(video.VideoQualityError) as caught:
        video.run_full_analysis(tmp_path / "upload.mp4", "clip", output_root=tmp_path / "runs")
    assert caught.value.code == "resolution_too_low"


def test_normalisation_failure_fails_the_analysis(tmp_path, monkeypatch):
    def broken(source, output_dir):
        raise RuntimeError("Unsupported video rotation: 45.0 degrees")

    def must_not_run(*args, **kwargs):
        raise AssertionError("detection ran on an unnormalised video")

    monkeypatch.setattr(video, "normalize_analysis_video", broken)
    monkeypatch.setattr(video, "detect_video", must_not_run)
    with pytest.raises(RuntimeError, match="Unsupported video rotation"):
        video.run_full_analysis(tmp_path / "upload.mp4", "clip", output_root=tmp_path / "runs")


def test_every_frame_reader_uses_the_same_video_variable():
    """All stages read ``video_path``; normalisation must rebind it before the first stage."""
    source = Path(video.__file__).read_text(encoding="utf-8")
    body = source[source.index("def run_full_analysis("):source.index("def _apply_phase30_mechanics(")]
    rebind = body.index("video_path = normalize_analysis_video(")
    first_stage = body.index("detect_video(")
    assert rebind < first_stage
