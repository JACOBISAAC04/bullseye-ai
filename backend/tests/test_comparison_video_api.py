
from pathlib import Path
from uuid import uuid4

import pytest
from legacy_auth_client import LegacyAuthClient as TestClient
from app.analysis import analysis_jobs as aj
from app.analysis import job_comparison_video
from app.api import video
from app.api.accounts import _csrf_for_session
from app.main import app
from test_job_comparison_video import jobs  # noqa: F401 (fixture)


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


SHOT = {"coach_approved": "true", "reference_shot_number": 1}


@pytest.fixture
def site(monkeypatch, tmp_path, jobs):
    """Two real (tiny) analyses and a queue whose worker the test steps by hand."""
    analyzed, output, player, reference = jobs
    service = aj.AnalysisJobService(
        aj.AnalysisJobStore(tmp_path / "jobs.sqlite3", queue_limit=1),
        video._run_queued_job, start_worker=False)
    monkeypatch.setattr(video, "ANALYZED_DIR", analyzed)
    monkeypatch.setattr(video, "COMPARISON_DIR", output)
    monkeypatch.setattr(video, "_analysis_jobs", lambda: service)
    client = TestClient(app)
    token = _csrf_for_session(client.cookies["bullseye_session"])
    client.cookies.set("bullseye_csrf", token)
    client.headers["x-bullseye-csrf"] = token
    return client, service, url(player), {**SHOT, "reference_job_id": str(reference)}, output


def test_comparison_is_queued_then_served(site):
    client, service, route, params, output = site
    status = lambda: client.get(f"{route}/status", params=params).json()
    assert status()["state"] == "not_requested"
    assert client.get(route, params=params).status_code == 404    # GET never renders
    response = client.post(route, params=params)
    assert response.status_code == 202
    assert (response.json()["state"], response.json()["queue_position"]) == ("queued", 1)
    assert client.post(route, params=params).json()["queue_position"] == 1
    assert list(output.iterdir()) == []
    assert service.worker.run_one()["kind"] == "comparison"
    assert service.worker.run_one() is None
    assert status()["state"] == "completed"
    served = client.get(route, params=params)
    assert served.status_code == 200 and served.headers["content-type"] == "video/mp4"
    assert [p.read_bytes() for p in output.iterdir()] == [served.content]
    assert client.post(route, params=params).json()["state"] == "completed"
    assert service.worker.run_one() is None                       # not made twice


def test_comparison_waits_for_the_jobs_before_it(site, monkeypatch):
    client, service, route, params, _ = site
    seen = []
    status = lambda: client.get(f"{route}/status", params=params).json()["state"]
    monkeypatch.setattr(video, "_run_analysis_job", lambda job: seen.append(status()))
    monkeypatch.setattr(video.vertical_export, "create_vertical_video",
                        lambda *args: seen.append(status()))
    service.submit(str(uuid4()), "u1", "x.mp4")
    service.submit_export(str(uuid4()))
    assert client.post(route, params=params).json()["queue_position"] == 3
    kinds = [service.worker.run_one()["kind"] for _ in range(3)]
    assert sorted(kinds[:2]) == ["analysis", "export"] and kinds[2] == "comparison"
    assert seen == ["queued", "queued"]
    assert status() == "completed"


def test_failed_comparison_is_reported_and_can_be_retried(site, monkeypatch):
    client, service, route, params, output = site
    real = job_comparison_video.render_synchronized_comparison

    def fail(player, reference, a, b, path, **kwargs):
        path.write_bytes(b"half")
        raise RuntimeError("secret /path")

    monkeypatch.setattr(job_comparison_video, "render_synchronized_comparison", fail)
    client.post(route, params=params)
    service.worker.run_one()
    error = client.get(f"{route}/status", params=params).json()["error"]
    assert error["code"] == "comparison_failed" and "secret" not in error["message"]
    assert list(output.iterdir()) == []                           # no half-written file
    monkeypatch.setattr(job_comparison_video, "render_synchronized_comparison", real)
    assert client.post(route, params=params).json()["state"] == "queued"
    service.worker.run_one()
    assert client.get(route, params=params).status_code == 200


def test_comparison_refusals(site):
    client, service, route, params, _ = site
    refused = lambda **kw: client.post(route, params={**params, **kw}).status_code
    assert client.post(route, params=params, headers={"x-bullseye-csrf": "wrong"}).status_code == 403
    assert refused(reference_job_id=str(uuid4())) == 404          # metrics missing
    assert refused(reference_shot_number=9) == 422                # no such shot
    assert refused(coach_approved="false") == 422
    assert service.worker.run_one() is None                       # nothing was queued
    service.store.submit_comparison(str(uuid4()), str(uuid4()), 1, str(uuid4()), 1)
    response = client.post(route, params=params)                  # queue_limit is 1
    assert response.status_code == 503 and response.json()["detail"]["code"] == "queue_full"


def test_interrupted_comparison_fails_with_its_own_message(tmp_path):
    path, job = tmp_path / "jobs.sqlite3", str(uuid4())
    store = aj.AnalysisJobStore(path)
    store.submit_comparison(job, str(uuid4()), 1, str(uuid4()), 2)
    assert store.claim_next()["reference_shot_number"] == 2
    assert store.fail_interrupted() == 1
    assert "comparison" in store.status(job, kind="comparison")["error"]["message"]


def test_each_pair_of_shots_has_its_own_file():
    a, b = uuid4(), uuid4()
    make = job_comparison_video.comparison_id
    assert make(a, 1, b, 2) == make(str(a).upper(), 1, b, 2)
    assert len({make(a, 1, b, 2), make(a, 2, b, 1), make(b, 1, a, 2), make(a, 1, b, 1)}) == 4
