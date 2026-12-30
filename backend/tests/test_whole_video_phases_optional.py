"""The whole-video phase detector is optional: it must not fail an analysis."""

from pathlib import Path

from app.analysis.shooting_phase_detector import ShootingPhaseDetector
from app.api import video


def test_failure_is_reported_unavailable(monkeypatch):
    def boom(self, frames):
        raise ValueError("Not enough pose data")

    monkeypatch.setattr(ShootingPhaseDetector, "detect", boom)
    assert video._whole_video_phases([]) == {"status": "unavailable"}


def test_too_few_pose_frames_is_unavailable():
    frames = [{"frame": n, "pose_detected": True} for n in range(1, 6)]
    assert video._whole_video_phases(frames) == {"status": "unavailable"}


def test_success_is_marked_available(monkeypatch):
    monkeypatch.setattr(ShootingPhaseDetector, "detect", lambda self, frames: {"shooting_arm": "right"})
    assert video._whole_video_phases([]) == {"shooting_arm": "right", "status": "available"}


def test_pipeline_never_calls_the_detector_directly():
    source = Path(video.__file__).read_text(encoding="utf-8")
    body = source[source.index("def run_full_analysis("):source.index("def _apply_phase30_mechanics(")]
    assert "ShootingPhaseDetector()" not in body
    assert body.count("_whole_video_phases(") == 2
