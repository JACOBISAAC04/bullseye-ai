import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.analysis.leased_job_queue import LeasedJobQueue
from app.api.background_job_status import router


TOKEN = "test-only-token-" + "x" * 40


def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def configure(tmp_path, monkeypatch):
    path = tmp_path / "jobs.db"
    queue = LeasedJobQueue(path)
    monkeypatch.setenv("BULLSEYE_JOB_STATUS_TOKEN", TOKEN)
    monkeypatch.setenv("BULLSEYE_LEASED_JOB_DB", str(path))
    return queue


def auth():
    return {"Authorization": f"Bearer {TOKEN}"}


def test_missing_configuration_fails_closed(monkeypatch):
    monkeypatch.delenv("BULLSEYE_JOB_STATUS_TOKEN", raising=False)
    response = client().get(
        f"/api/background-jobs/{uuid.uuid4()}/status"
    )
    assert response.status_code == 503


def test_missing_authorization(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch)
    response = client().get(
        f"/api/background-jobs/{uuid.uuid4()}/status"
    )
    assert response.status_code == 401


def test_wrong_token(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch)
    response = client().get(
        f"/api/background-jobs/{uuid.uuid4()}/status",
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code == 401


def test_queued_status(tmp_path, monkeypatch):
    queue = configure(tmp_path, monkeypatch)
    job_id = queue.enqueue({"video_path": "PRIVATE"})
    response = client().get(
        f"/api/background-jobs/{job_id}/status",
        headers=auth(),
    )
    assert response.status_code == 200
    assert response.json() == {
        "job_id": job_id,
        "status": "queued",
        "attempts": 0,
    }
    assert "PRIVATE" not in response.text


def test_running_status_does_not_expose_owner(tmp_path, monkeypatch):
    queue = configure(tmp_path, monkeypatch)
    job_id = queue.enqueue({"secret": "PRIVATE"})
    claimed = queue.claim_next()
    response = client().get(
        f"/api/background-jobs/{job_id}/status",
        headers=auth(),
    )
    assert response.status_code == 200
    assert response.json()["status"] == "running"
    assert response.json()["attempts"] == 1
    assert claimed["owner_token"] not in response.text
    assert "PRIVATE" not in response.text


def test_completed_status(tmp_path, monkeypatch):
    queue = configure(tmp_path, monkeypatch)
    job_id = queue.enqueue({})
    claimed = queue.claim_next()
    queue.complete(job_id, claimed["owner_token"], {"secret": "PRIVATE"})
    response = client().get(
        f"/api/background-jobs/{job_id}/status",
        headers=auth(),
    )
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert "PRIVATE" not in response.text


def test_failed_status_does_not_expose_error(tmp_path, monkeypatch):
    queue = configure(tmp_path, monkeypatch)
    job_id = queue.enqueue({})
    claimed = queue.claim_next()
    queue.fail(job_id, claimed["owner_token"], "PRIVATE_ERROR")
    response = client().get(
        f"/api/background-jobs/{job_id}/status",
        headers=auth(),
    )
    assert response.status_code == 200
    assert response.json()["status"] == "failed"
    assert "PRIVATE_ERROR" not in response.text


def test_invalid_job_id(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch)
    response = client().get(
        "/api/background-jobs/not-a-uuid/status",
        headers=auth(),
    )
    assert response.status_code == 422


def test_unknown_job(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch)
    response = client().get(
        f"/api/background-jobs/{uuid.uuid4()}/status",
        headers=auth(),
    )
    assert response.status_code == 404


def test_missing_database(tmp_path, monkeypatch):
    monkeypatch.setenv("BULLSEYE_JOB_STATUS_TOKEN", TOKEN)
    monkeypatch.setenv(
        "BULLSEYE_LEASED_JOB_DB",
        str(tmp_path / "missing.db"),
    )
    response = client().get(
        f"/api/background-jobs/{uuid.uuid4()}/status",
        headers=auth(),
    )
    assert response.status_code == 503
    assert not (tmp_path / "missing.db").exists()