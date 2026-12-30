import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from app.coaching.evidence_tips import (
    MIN_DEVIATION_DEGREES,
    MIN_VALID_SHOTS,
    NOT_ENOUGH_SHOTS_MESSAGE,
    build_tips,
)

BACKEND = Path(__file__).resolve().parents[1]


def shot(number, elbow=None, knee=None, arm="right", set_elbow=None, set_knee=None):
    return {
        "shot_number": number,
        "arm": arm,
        "set": {"frame": None, "elbow_angle": set_elbow, "knee_angle": set_knee},
        "release": {"frame": 10 * number, "elbow_angle": elbow, "knee_angle": knee},
    }


def metrics(*shots):
    return {"shot_count": len(shots), "shots": list(shots)}


# --- gate 1: fewer than 3 valid shots -> no tips, "not enough shots" ---

@pytest.mark.parametrize("count", [0, 1, 2])
def test_fewer_than_three_valid_shots_gives_no_tips(count):
    shots = [shot(i + 1, elbow=100.0 + 40 * i) for i in range(count)]
    report = build_tips(metrics(*shots))
    assert report["status"] == "not_enough_shots"
    assert report["message"] == NOT_ENOUGH_SHOTS_MESSAGE
    assert report["tips"] == []
    assert report["tip_count"] == 0
    assert report["corrections_generated"] == 0


def test_shots_without_observed_angles_do_not_count_as_valid():
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=150.0),
        shot(3), shot(4, elbow=float("nan")), shot(5, elbow=True),
    ))
    assert report["valid_shot_count"] == 2
    assert report["status"] == "not_enough_shots"
    assert report["tips"] == []


def test_arms_are_not_pooled_to_reach_three_shots():
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=170.0), shot(3, elbow=100.0, arm="left"),
    ))
    assert report["status"] == "not_enough_shots"
    assert report["tips"] == []


def test_three_valid_shots_is_enough():
    assert MIN_VALID_SHOTS == 3
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=170.0), shot(3, elbow=170.0),
    ))
    assert report["status"] == "available"
    assert report["message"] is None
    assert report["tips"] == []


def test_metric_with_fewer_than_three_observations_is_skipped():
    report = build_tips(metrics(
        shot(1, elbow=170.0, knee=100.0), shot(2, elbow=170.0, knee=160.0),
        shot(3, elbow=170.0),
    ))
    assert report["status"] == "available"
    assert all(t["metric"] != "release_knee_angle" for t in report["tips"])
    assert {"arm": "right", "metric": "release_knee_angle", "observed_shots": 2,
            "reason": "fewer_than_min_valid_shots"} in report["skipped_metrics"]


# --- gate 2: deviation from own average must be > 5 degrees ---

def test_deviation_of_exactly_five_degrees_gives_no_tip():
    assert MIN_DEVIATION_DEGREES == 5.0
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=170.0), shot(3, elbow=165.0),
    ))
    assert report["tips"] == []


def test_deviation_within_linux_windows_noise_gives_no_tip():
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=170.0), shot(3, elbow=165.2),
    ))
    assert report["tips"] == []


def test_deviation_just_over_five_degrees_gives_tip():
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=170.0), shot(3, elbow=164.9),
    ))
    assert len(report["tips"]) == 1
    tip = report["tips"][0]
    assert tip["shot_number"] == 3
    assert tip["metric"] == "release_elbow_angle"
    assert tip["own_median_degrees"] == 170.0
    assert tip["deviation_degrees"] == -5.1
    assert tip["compared_shot_numbers"] == [1, 2]
    assert report["corrections_generated"] == 1


def test_median_so_one_outlier_does_not_flag_the_other_shots():
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=168.0), shot(3, elbow=100.0),
    ))
    assert [t["shot_number"] for t in report["tips"]] == [3]


# --- wording, confidence and contract ---

def test_tip_is_a_suggestion_with_confidence_and_no_ideal_claim():
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=170.0), shot(3, elbow=150.0),
    ))
    tip = report["tips"][0]
    assert "You could" in tip["suggestion"]
    assert "your other shots" in tip["suggestion"]
    for word in ("ideal", "correct", "should", "must", "wrong"):
        assert word not in tip["suggestion"].lower()
    assert tip["confidence"] == "low"
    assert tip["confidence_reason"]
    assert tip["evidence"] == "observed_pose_angle"


def test_moderate_confidence_needs_five_shots_large_deviation_and_low_spread():
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=171.0), shot(3, elbow=169.0),
        shot(4, elbow=170.0), shot(5, elbow=150.0),
    ))
    assert [(t["shot_number"], t["confidence"]) for t in report["tips"]] == [(5, "moderate")]


def test_set_metrics_are_used_when_observed():
    report = build_tips(metrics(
        shot(1, set_knee=120.0), shot(2, set_knee=121.0), shot(3, set_knee=140.0),
    ))
    assert [(t["shot_number"], t["metric"]) for t in report["tips"]] == [(3, "set_knee_angle")]


def test_report_keeps_evidence_contract_fields():
    report = build_tips(metrics(), job_id="job-1")
    assert report["schema_version"] == "1.1"
    assert report["job_id"] == "job-1"
    assert report["official_endorsement"] is False
    assert report["intended_form_match"] == "not_assessed"
    assert report["shot_outcome_used"] is False
    assert report["limitations"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("bad", [
    None, [], {"shots": None},
    {"shots": [shot(1), shot(1)]},
    {"shots": [{"shot_number": True}]},
    {"shots": [{"shot_number": 0}]},
    {"shots": ["x"]},
])
def test_invalid_metrics_raise_value_error(bad):
    with pytest.raises(ValueError):
        build_tips(bad)


def test_out_of_range_angles_are_ignored():
    report = build_tips(metrics(
        shot(1, elbow=170.0), shot(2, elbow=170.0), shot(3, elbow=181.0),
        shot(4, elbow=-1.0), shot(5, elbow=math.inf),
    ))
    assert report["valid_shot_count"] == 2
    assert report["status"] == "not_enough_shots"


def test_cli_writes_report_and_refuses_overwrite(tmp_path):
    source = tmp_path / "shooting_metrics.json"
    source.write_text(json.dumps(metrics(
        shot(1, elbow=170.0), shot(2, elbow=170.0), shot(3, elbow=150.0),
    )), encoding="utf-8")
    output = tmp_path / "shot_tips.json"
    command = [sys.executable, "-m", "app.coaching.evidence_tips",
               "--input", str(source), "--output", str(output)]
    first = subprocess.run(command, cwd=BACKEND, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert json.loads(output.read_text(encoding="utf-8"))["tip_count"] == 1
    second = subprocess.run(command, cwd=BACKEND, capture_output=True, text=True)
    assert second.returncode != 0
    assert "already exists" in second.stderr


# --- pipeline wiring (optional stage) and result route ---

import ast
import uuid

from fastapi import HTTPException

from app.api import video as video_api

VIDEO_SOURCE = BACKEND / "app" / "api" / "video.py"


def _run_full_analysis():
    tree = ast.parse(VIDEO_SOURCE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_full_analysis":
            return node
    raise AssertionError("run_full_analysis not found")


def test_pipeline_guards_tips_and_reports_unavailable():
    guarded = []
    for node in ast.walk(_run_full_analysis()):
        if not isinstance(node, ast.Try):
            continue
        calls = [
            item for statement in node.body for item in ast.walk(statement)
            if isinstance(item, ast.Call) and isinstance(item.func, ast.Name)
            and item.func.id == "build_tips"
        ]
        handler_strings = {
            item.value for handler in node.handlers for item in ast.walk(handler)
            if isinstance(item, ast.Constant) and isinstance(item.value, str)
        }
        if calls and "unavailable" in handler_strings:
            guarded.append(node)
    assert len(guarded) == 1


def test_response_reports_tips_status():
    strings = {
        node.value for node in ast.walk(_run_full_analysis())
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "tips_status" in strings
    assert "shot_tips.json" in strings


def test_tips_route_serves_saved_report_and_404s_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(video_api, "ANALYZED_DIR", tmp_path)
    job_id = uuid.uuid4()
    with pytest.raises(HTTPException) as missing:
        video_api.download_shot_tips(job_id)
    assert missing.value.status_code == 404
    (tmp_path / str(job_id)).mkdir()
    (tmp_path / str(job_id) / "shot_tips.json").write_text("{}", encoding="utf-8")
    response = video_api.download_shot_tips(job_id)
    assert Path(response.path) == tmp_path / str(job_id) / "shot_tips.json"
    assert response.media_type == "application/json"


def test_tips_route_is_behind_the_ownership_guard():
    from app.api.result_access import result_routes
    from app.main import app

    paths = {route.path for route in result_routes(app)}
    assert "/video/results/{job_id}/tips" in paths


def test_every_tip_has_neutral_third_person_wording_for_coaches():
    report = build_tips(metrics(
        shot(1, elbow=170.0, knee=150.0, set_elbow=80.0, set_knee=120.0),
        shot(2, elbow=170.0, knee=150.0, set_elbow=80.0, set_knee=120.0),
        shot(3, elbow=150.0, knee=170.0, set_elbow=95.0, set_knee=105.0),
        shot(4, elbow=180.0, knee=135.0, set_elbow=65.0, set_knee=135.0),
    ))
    assert len(report["tips"]) == 8   # both directions of all four metrics
    for tip in report["tips"]:
        text = tip["suggestion_neutral"]
        assert text.startswith(f"Shot {tip['shot_number']}: ")
        assert "the player's usual" in text
        for word in (" you ", " your ", "You ", "Your "):
            assert word not in f" {text} "
        for word in ("ideal", "correct", "should", "must", "wrong"):
            assert word not in text.lower()
