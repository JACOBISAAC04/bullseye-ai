"""Stage 2G: read-only shot-evidence HTTP endpoint tests."""

import json
from copy import deepcopy
from uuid import uuid4

import pytest
from legacy_auth_client import LegacyAuthClient as TestClient
from app.main import app
from app.api import video


client = TestClient(app)


def make_reports():
    positions = [
        {
            "frame": frame,
            "x": 120.0,
            "y": y,
            "confidence": 0.95,
            "source": "BallAnalyzer",
            "provenance": "direct_detector_output",
            "accepted_by_existing_outlier_filter": True,
            "interpolated": False,
        }
        for frame, y in enumerate(
            [180.0, 190.0, 210.0, 220.0, 230.0],
            start=1,
        )
    ]

    ball = {
        "schema_version": "1.0",
        "total_frames": 5,
        "ball_positions": positions,
        "shots": [
            {
                "shot_number": 1,
                "start_frame": 1,
                "release_frame": 1,
                "end_frame": 5,
                "ball_positions": deepcopy(positions),
            }
        ],
    }

    hoop = {
        "schema_version": "1.0",
        "total_frames": 5,
        "rim_frames": [
            {"x": 100, "y": 200, "w": 40, "h": 10}
            for _ in range(5)
        ],
        "scene_cuts": [False] * 5,
    }

    return ball, hoop


def write_reports(tmp_path, job_id, ball=None, hoop=None):
    directory = tmp_path / str(job_id)
    directory.mkdir()

    if ball is not None:
        (directory / "ball_observations.json").write_text(
            json.dumps(ball), encoding="utf-8"
        )

    if hoop is not None:
        (directory / "hoop_observations.json").write_text(
            json.dumps(hoop), encoding="utf-8"
        )

    return directory


@pytest.fixture
def isolated_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ANALYZED_DIR", tmp_path)
    return tmp_path


def test_endpoint_returns_unknown_and_crossing(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    directory = write_reports(isolated_reports, job_id, ball, hoop)

    ball_before = (directory / "ball_observations.json").read_bytes()
    hoop_before = (directory / "hoop_observations.json").read_bytes()

    response = client.get(f"/video/results/{job_id}/shot-evidence")

    assert response.status_code == 200
    result = response.json()
    assert result["shot_count"] == 1
    assert result["shots"][0]["outcome"] == "unknown"
    assert len(
        result["shots"][0]["scene_segments"][0]["rim_crossings"]
    ) == 1

    assert (
        directory / "ball_observations.json"
    ).read_bytes() == ball_before
    assert (
        directory / "hoop_observations.json"
    ).read_bytes() == hoop_before


def test_missing_reports_return_404(isolated_reports):
    job_id = uuid4()

    response = client.get(f"/video/results/{job_id}/shot-evidence")
    assert response.status_code == 404


def test_missing_hoop_report_returns_404(isolated_reports):
    job_id = uuid4()
    ball, _ = make_reports()
    write_reports(isolated_reports, job_id, ball=ball)

    response = client.get(f"/video/results/{job_id}/shot-evidence")
    assert response.status_code == 404


def test_malformed_json_returns_422(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    directory = write_reports(isolated_reports, job_id, ball, hoop)

    (directory / "ball_observations.json").write_text(
        "{invalid json", encoding="utf-8"
    )

    response = client.get(f"/video/results/{job_id}/shot-evidence")
    assert response.status_code == 422


def test_tampered_observations_return_422(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    ball["shots"][0]["ball_positions"][2]["y"] = 999.0
    write_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(f"/video/results/{job_id}/shot-evidence")
    assert response.status_code == 422


def test_invalid_uuid_is_rejected(isolated_reports):
    response = client.get("/video/results/not-a-uuid/shot-evidence")
    assert response.status_code == 422


def test_scene_cut_prevents_crossing(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    hoop["scene_cuts"][2] = True
    write_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(f"/video/results/{job_id}/shot-evidence")

    assert response.status_code == 200
    segments = response.json()["shots"][0]["scene_segments"]
    assert all(not segment["rim_crossings"] for segment in segments)
    assert all(segment["outcome"] == "unknown" for segment in segments)
