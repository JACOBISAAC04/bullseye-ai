"""Missing shot start frame must not crash movement evidence."""

from copy import deepcopy

import app.analysis.single_video_follow_through_report as report_module


def test_missing_start_frame_is_unknown_without_crashing(monkeypatch):
    shot = {
        "shot_number": 1,
        "release_frame": 10,
        "end_frame": 14,
        "arm": "right",
    }

    mechanics = {
        "phases": {"follow_through": None},
        "metrics": {
            "vertical_jump": {"status": "not_assessed", "value": None},
            "landing_balance": {"status": "not_assessed", "value": None},
        }
    }

    original = deepcopy(shot)

    monkeypatch.setattr(
        report_module,
        "analyze_single_video_shots",
        lambda *args, **kwargs: {
            "shots": [{
                "shot_number": 1,
                "shot_outcome": "unknown",
                "mechanics": deepcopy(mechanics),
            }],
            "limitations": [],
        },
    )

    result = report_module.analyze_shots_with_follow_through(
        job_id="test-job",
        shots=[shot],
        pose_frames=[],
        ball_frames=[],
    )

    evidence = result["shots"][0]

    assert evidence["setup_to_release_body_2d"]["status"] == (
        "insufficient_evidence"
    )
    assert evidence["setup_to_release_body_2d"]["distance_2d_pixels"] is None

    assert evidence["release_to_end_body_2d"]["status"] == (
        "insufficient_evidence"
    )

    assert evidence["mechanics"]["metrics"]["vertical_jump"] == (
        mechanics["metrics"]["vertical_jump"]
    )
    assert evidence["mechanics"]["metrics"]["landing_balance"] == (
        mechanics["metrics"]["landing_balance"]
    )

    assert shot == original