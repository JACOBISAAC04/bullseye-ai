import json
from copy import deepcopy
from uuid import uuid4

import pytest
from legacy_auth_client import LegacyAuthClient as TestClient
from app.main import app
from app.api import video


client = TestClient(app)


@pytest.fixture
def isolated_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ANALYZED_DIR", tmp_path)
    return tmp_path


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


def test_shot_review_combines_evidence_without_writing(
    isolated_reports,
):
    job_id = uuid4()
    directory = isolated_reports / str(job_id)
    directory.mkdir()

    ball, hoop = make_reports()

    ball_path = directory / "ball_observations.json"
    hoop_path = directory / "hoop_observations.json"

    ball_path.write_text(json.dumps(ball), encoding="utf-8")
    hoop_path.write_text(json.dumps(hoop), encoding="utf-8")

    before_ball = ball_path.read_bytes()
    before_hoop = hoop_path.read_bytes()

    response = client.get(
        f"/video/results/{job_id}/shots/1/review"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["schema_version"] == "1.0"
    assert result["shot_number"] == 1
    assert result["outcome"] == "unknown"

    original = result["original_evidence"]
    continuation = result["post_window_evidence"]

    assert original["shot_number"] == 1
    assert original["start_frame"] == 1
    assert original["end_frame"] == 5
    assert original["outcome"] == "unknown"

    assert continuation["shot_number"] == 1
    assert continuation["original_end_frame"] == 5
    assert continuation["continuation_frames"] == []
    assert continuation["outcome"] == "unknown"

    assert ball_path.read_bytes() == before_ball
    assert hoop_path.read_bytes() == before_hoop


def review_url(job_id, shot_number=1):
    return (
        f"/video/results/{job_id}/shots/"
        f"{shot_number}/review"
    )


def save_reports(root, job_id, ball=None, hoop=None):
    directory = root / str(job_id)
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


def test_phase11_missing_reports(isolated_reports):
    response = client.get(review_url(uuid4()))
    assert response.status_code == 404


def test_phase11_missing_hoop_report(isolated_reports):
    job_id = uuid4()
    ball, _ = make_reports()
    save_reports(isolated_reports, job_id, ball=ball)

    response = client.get(review_url(job_id))
    assert response.status_code == 404


def test_phase11_nonexistent_shot(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    save_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(review_url(job_id, 99))
    assert response.status_code == 404


@pytest.mark.parametrize("number", [0, -1, -10])
def test_phase11_invalid_shot_numbers(
    isolated_reports, number
):
    job_id = uuid4()
    ball, hoop = make_reports()
    save_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(review_url(job_id, number))
    assert response.status_code == 422


def test_phase11_invalid_uuid(isolated_reports):
    response = client.get(
        "/video/results/not-a-uuid/shots/1/review"
    )
    assert response.status_code == 422


def test_phase11_malformed_json(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    directory = save_reports(
        isolated_reports, job_id, ball, hoop
    )

    (directory / "ball_observations.json").write_text(
        "{invalid-json",
        encoding="utf-8",
    )

    response = client.get(review_url(job_id))
    assert response.status_code == 422


def test_phase11_invalid_schema(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    ball["schema_version"] = "unsupported"
    save_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(review_url(job_id))
    assert response.status_code == 422


def test_phase11_interpolated_observation_rejected(
    isolated_reports,
):
    job_id = uuid4()
    ball, hoop = make_reports()

    ball["ball_positions"][0]["interpolated"] = True
    ball["shots"][0]["ball_positions"][0]["interpolated"] = True

    save_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(review_url(job_id))
    assert response.status_code == 422


def test_phase11_tampered_per_shot_observation_rejected(
    isolated_reports,
):
    job_id = uuid4()
    ball, hoop = make_reports()

    ball["shots"][0]["ball_positions"][0]["x"] += 100

    save_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(review_url(job_id))
    assert response.status_code == 422


def test_phase11_invalid_report_with_missing_shot(
    isolated_reports,
):
    job_id = uuid4()
    ball, hoop = make_reports()

    ball["schema_version"] = "unsupported"
    save_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(review_url(job_id, 99))
    assert response.status_code == 422


def test_phase11_scene_cut_preserved(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()

    hoop["scene_cuts"][3] = True
    save_reports(isolated_reports, job_id, ball, hoop)

    response = client.get(review_url(job_id))

    assert response.status_code == 200
    result = response.json()

    assert result["outcome"] == "unknown"
    assert (
        result["post_window_evidence"]["outcome"]
        == "unknown"
    )


def test_phase11_existing_endpoints_unchanged(
    isolated_reports,
):
    job_id = uuid4()
    ball, hoop = make_reports()
    save_reports(isolated_reports, job_id, ball, hoop)

    original_url = (
        f"/video/results/{job_id}/shot-evidence"
    )
    continuation_url = (
        f"/video/results/{job_id}/shots/"
        "1/post-window-evidence"
    )

    before_original = client.get(original_url)
    before_continuation = client.get(
        continuation_url
    )

    review = client.get(review_url(job_id))

    after_original = client.get(original_url)
    after_continuation = client.get(
        continuation_url
    )

    assert review.status_code == 200
    assert before_original.status_code == 200
    assert before_continuation.status_code == 200

    assert before_original.json() == after_original.json()
    assert (
        before_continuation.json()
        == after_continuation.json()
    )

    result = review.json()

    assert result["original_evidence"] == (
        before_original.json()["shots"][0]
    )
    assert result["post_window_evidence"] == (
        before_continuation.json()
    )
