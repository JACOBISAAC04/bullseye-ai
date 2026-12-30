"""Stage 2I: read-only post-window evidence endpoint tests."""

import json
from uuid import uuid4

import pytest
from legacy_auth_client import LegacyAuthClient as TestClient
from app.main import app
from app.api import video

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


def observation(frame, x, confidence=0.9):
    return {
        "frame": frame,
        "x": float(x),
        "y": 100.0,
        "confidence": confidence,
        "source": "BallAnalyzer",
        "provenance": "direct_detector_output",
        "accepted_by_existing_outlier_filter": True,
        "interpolated": False,
    }


def reports(
    positions,
    *,
    end=10,
    total=50,
    cuts=(),
    next_shot_start=None,
):
    shots = [
        {
            "shot_number": 1,
            "start_frame": 5,
            "release_frame": 7,
            "end_frame": end,
        }
    ]

    if next_shot_start is not None:
        shots.append(
            {
                "shot_number": 2,
                "start_frame": next_shot_start,
                "release_frame": next_shot_start,
                "end_frame": min(
                    next_shot_start + 3,
                    total,
                ),
            }
        )

    ball = {
        "schema_version": "1.0",
        "total_frames": total,
        "ball_positions": positions,
        "shots": shots,
    }

    scene_cuts = [False] * total

    for frame in cuts:
        scene_cuts[frame - 1] = True

    hoop = {
        "schema_version": "1.0",
        "total_frames": total,
        "scene_cuts": scene_cuts,
    }

    return ball, hoop



client = TestClient(app)


@pytest.fixture
def isolated_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ANALYZED_DIR", tmp_path)
    return tmp_path


def endpoint(job_id, shot_number=1):
    return (
        f"/video/results/{job_id}/shots/"
        f"{shot_number}/post-window-evidence"
    )


def valid_reports():
    return reports([
        observation(10, 0),
        observation(11, 10),
        observation(12, 20),
    ])


def test_returns_unknown_and_preserves_files(isolated_reports):
    job_id = uuid4()
    ball, hoop = valid_reports()
    directory = write_reports(
        isolated_reports, job_id, ball, hoop
    )

    ball_path = directory / "ball_observations.json"
    hoop_path = directory / "hoop_observations.json"

    before = (
        ball_path.read_bytes(),
        hoop_path.read_bytes(),
    )

    response = client.get(endpoint(job_id))

    assert response.status_code == 200
    result = response.json()
    assert result["shot_number"] == 1
    assert result["original_end_frame"] == 10
    assert result["continuation_frames"] == [11, 12]
    assert result["outcome"] == "unknown"

    assert (
        ball_path.read_bytes(),
        hoop_path.read_bytes(),
    ) == before


def test_missing_reports_return_404(isolated_reports):
    response = client.get(endpoint(uuid4()))
    assert response.status_code == 404


def test_missing_hoop_report_returns_404(isolated_reports):
    job_id = uuid4()
    ball, _ = valid_reports()
    write_reports(isolated_reports, job_id, ball=ball)

    response = client.get(endpoint(job_id))
    assert response.status_code == 404


def test_missing_shot_returns_404(isolated_reports):
    job_id = uuid4()
    ball, hoop = valid_reports()
    write_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(endpoint(job_id, 99))
    assert response.status_code == 404


def test_malformed_json_returns_422(isolated_reports):
    job_id = uuid4()
    ball, hoop = valid_reports()
    directory = write_reports(
        isolated_reports, job_id, ball, hoop
    )

    (directory / "ball_observations.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    response = client.get(endpoint(job_id))
    assert response.status_code == 422


def test_invalid_provenance_returns_422(isolated_reports):
    job_id = uuid4()
    ball, hoop = valid_reports()
    ball["ball_positions"][0]["interpolated"] = True
    write_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(endpoint(job_id))
    assert response.status_code == 422


def test_invalid_uuid_returns_422(isolated_reports):
    response = client.get(
        endpoint("not-a-uuid")
    )
    assert response.status_code == 422


def test_invalid_shot_number_returns_422(isolated_reports):
    response = client.get(
        endpoint(uuid4(), "not-an-integer")
    )
    assert response.status_code == 422


def test_scene_cut_stops_continuation(isolated_reports):
    job_id = uuid4()
    ball, hoop = valid_reports()
    hoop["scene_cuts"][10] = True
    write_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(endpoint(job_id))

    assert response.status_code == 200
    result = response.json()
    assert result["continuation_frames"] == []
    assert result["stop_reason"] == "scene_cut"
    assert result["outcome"] == "unknown"


def test_low_confidence_stops_continuation(isolated_reports):
    job_id = uuid4()
    ball, hoop = valid_reports()
    ball["ball_positions"][1]["confidence"] = 0.2
    write_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(endpoint(job_id))

    assert response.status_code == 200
    result = response.json()
    assert result["continuation_frames"] == []
    assert result["stop_reason"] == "low_confidence"
    assert result["outcome"] == "unknown"


def test_stage_2j_zero_and_negative_shot_numbers(
    isolated_reports,
):
    job_id = uuid4()
    ball, hoop = valid_reports()
    write_reports(isolated_reports, job_id, ball, hoop)

    for number in (0, -1):
        response = client.get(endpoint(job_id, number))
        assert response.status_code == 422


def test_stage_2j_malformed_report_with_missing_shot(
    isolated_reports,
):
    job_id = uuid4()
    ball, hoop = valid_reports()

    ball["schema_version"] = "unsupported"
    write_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(endpoint(job_id, 99))
    assert response.status_code == 422


def test_stage_2j_existing_endpoint_unaffected(
    isolated_reports,
):
    job_id = uuid4()
    ball, hoop = valid_reports()
    write_reports(isolated_reports, job_id, ball, hoop)

    before = client.get(
        f"/video/results/{job_id}/shot-evidence"
    )

    post = client.get(endpoint(job_id))

    after = client.get(
        f"/video/results/{job_id}/shot-evidence"
    )

    assert post.status_code == 200
    assert before.status_code == after.status_code
    assert before.json() == after.json()
