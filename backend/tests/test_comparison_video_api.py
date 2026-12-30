
from pathlib import Path
from uuid import uuid4

import pytest
from legacy_auth_client import LegacyAuthClient as TestClient
from app.main import app
from app.api import video


ROUTE = (
    "/video/results/{player}/shots/{shot}/"
    "comparison-video"
)


@pytest.fixture
def client():
    return TestClient(app)


def url(player, shot=1):
    return ROUTE.format(
        player=player,
        shot=shot,
    )


def test_endpoint_in_main_openapi():
    paths = app.openapi()["paths"]

    assert (
        "/video/results/{player_job_id}/shots/"
        "{player_shot_number}/comparison-video"
    ) in paths


def test_requires_approval(client):
    response = client.get(
        url(uuid4()),
        params={
            "reference_job_id": str(uuid4()),
            "reference_shot_number": 1,
        },
    )

    assert response.status_code == 422


def test_same_job_rejected(client):
    job = uuid4()

    response = client.get(
        url(job),
        params={
            "reference_job_id": str(job),
            "coach_approved": "true",
        },
    )

    assert response.status_code == 422


def test_invalid_shot_rejected(client):
    response = client.get(
        url(uuid4(), shot=0),
        params={
            "reference_job_id": str(uuid4()),
            "coach_approved": "true",
        },
    )

    assert response.status_code == 422


def test_missing_metrics_returns_404(
    client,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        video,
        "ANALYZED_DIR",
        tmp_path / "analyzed",
    )

    response = client.get(
        url(uuid4()),
        params={
            "reference_job_id": str(uuid4()),
            "coach_approved": "true",
        },
    )

    assert response.status_code == 404


def test_successful_download(
    client,
    monkeypatch,
    tmp_path,
):
    from app.analysis import job_comparison_video

    output = tmp_path / "comparison.mp4"
    output.write_bytes(b"fake-mp4-test-payload")

    def fake_create(*args, **kwargs):
        assert kwargs["coach_approved"] is True

        return {
            "video_path": str(output),
            "video_filename": "comparison.mp4",
        }

    monkeypatch.setattr(
        job_comparison_video,
        "create_job_comparison_video",
        fake_create,
    )

    response = client.get(
        url(uuid4()),
        params={
            "reference_job_id": str(uuid4()),
            "coach_approved": "true",
        },
    )

    assert response.status_code == 200
    assert response.content == b"fake-mp4-test-payload"
    assert response.headers["content-type"].startswith(
        "video/mp4"
    )
