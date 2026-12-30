"""Coaching and rendering must accept set_frame / follow_through_frame = null (B3)."""

import copy

from app.analysis.shooting_analysis_renderer import ShootingAnalysisRenderer
from app.coaching.coaching_pipeline import CoachingReportPipeline
from app.coaching.form_comparison import FormComparisonAnalyzer


def _point(x, y):
    return {"x": x, "y": y}


def _frame(number):
    return {
        "frame": number, "time": (number - 1) / 30.0, "pose_detected": True,
        "right_shoulder": _point(0, 0), "right_elbow": _point(0, 1), "right_wrist": _point(1, 1),
        "right_hip": _point(0, 2), "right_knee": _point(0, 3), "right_ankle": _point(0, 4),
    }


def _payload(null_set=True, null_follow=True):
    shot = {
        "shot_number": 1, "arm": "right", "start_frame": 1, "release_frame": 7, "end_frame": 13,
        "set_frame": None if null_set else 5,
        "follow_through_frame": None if null_follow else 9,
        "set": ({"frame": None, "status": "insufficient_pose_evidence"} if null_set else
                {"frame": 5, "elbow_angle": 90.0, "hip_angle": 175.0, "knee_angle": 160.0,
                 "body_alignment": {"torso_lean_angle": 8.0}}),
        "release": {"elbow_angle": 110.0, "hip_angle": 170.0, "knee_angle": 165.0,
                    "ball_velocity_meters_per_second": None},
        "follow_through": ({"frame": None, "status": "insufficient_pose_evidence"} if null_follow else
                           {"frame": 9, "elbow_angle": 155.0, "hip_angle": 175.0, "knee_angle": 170.0,
                            "balance": {"normalized_offset": 0.1}}),
    }
    return {"metrics": {"shot_count": 1, "shots": [shot]},
            "analysis": {"frames": [_frame(n) for n in range(1, 14)]}}


def test_form_comparison_reports_none_for_missing_phases():
    report = FormComparisonAnalyzer().analyze(_payload())
    shot = report["observed_shots"][0] if "observed_shots" in report else None
    text = repr(report)
    assert "nan" not in text.lower()
    if shot is not None:
        assert all(value is None for value in shot["angles_degrees"]["set"].values())
        assert all(value is None for value in shot["angles_degrees"]["follow_through"].values())
        assert shot["set_torso_lean_degrees"] is None
        assert shot["follow_through_balance_offset_normalized"] is None


def test_coaching_pipeline_runs_with_null_phases():
    for null_set, null_follow in ((True, True), (True, False), (False, True)):
        report = CoachingReportPipeline().analyze(copy.deepcopy(_payload(null_set, null_follow)))
        assert report["shot_count"] == 1
        assert report.get("corrections_generated", 0) == 0


def test_coaching_pipeline_unchanged_when_phases_present():
    report = CoachingReportPipeline().analyze(_payload(null_set=False, null_follow=False))
    assert report["shot_count"] == 1


def test_renderer_text_skips_missing_phase_values():
    data = _payload()["metrics"]["shots"][0]
    assert ShootingAnalysisRenderer._metric_lines(data, "SET") == []
    assert ShootingAnalysisRenderer._metric_lines(data, "FOLLOW-THROUGH") == []
    present = _payload(null_set=False, null_follow=False)["metrics"]["shots"][0]
    assert any(line.startswith("Elbow") for line in ShootingAnalysisRenderer._metric_lines(present, "SET"))
