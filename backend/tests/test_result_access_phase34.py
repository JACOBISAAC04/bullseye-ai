"""Security regression tests for private analysis results."""

import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api.accounts import _store
from app.api.result_access import result_routes
from app.auth_storage import AuthStorage
from app.main import app


@pytest.fixture
def accounts():
    with tempfile.TemporaryDirectory() as folder:
        store = AuthStorage(Path(folder) / "auth.sqlite3")
        store.initialize()

        player = store.register(
            "owner@example.test",
            "OwnerPassword123!",
            "player",
        )
        other = store.register(
            "other@example.test",
            "OtherPassword123!",
            "player",
        )
        coach = store.register(
            "coach@example.test",
            "CoachPassword123!",
            "coach",
        )

        previous = app.dependency_overrides.get(_store)
        app.dependency_overrides[_store] = lambda: store

        try:
            with (
                TestClient(app) as owner,
                TestClient(app) as foreign,
                TestClient(app) as coach_client,
            ):
                for client, user in (
                    (owner, player),
                    (foreign, other),
                    (coach_client, coach),
                ):
                    client.cookies.set(
                        "bullseye_session",
                        store.create_session(user["id"]),
                    )

                yield store, player, other, coach, owner, foreign, coach_client
        finally:
            if previous is None:
                app.dependency_overrides.pop(_store, None)
            else:
                app.dependency_overrides[_store] = previous


def test_all_result_routes_discovered():
    routes = result_routes(app)
    assert len(routes) == 31  # + comparison-video POST and /status (2026-12-31), /vertical-video (GET 2026-12-30; POST and /status 2026-12-31), + /status (2026-12-02), /tips (2026-12-16), outcome PUT (2026-12-19)
    assert all(
        "{job_id}" in route.path
        or "{player_job_id}" in route.path
        for route in routes
    )


def test_anonymous_and_foreign_access_denied(accounts):
    store, player, other, coach, owner, foreign, coach_client = accounts
    job = str(uuid4())
    store.assign_job(job, player["id"])
    url = f"/video/results/{job}/metrics"

    with TestClient(app) as anonymous:
        assert anonymous.get(url).status_code == 401

    assert foreign.get(url).status_code == 404
    assert coach_client.get(url).status_code == 404
    assert owner.get(url).status_code not in (401, 403)


def test_unowned_job_is_not_public(accounts):
    store, player, other, coach, owner, foreign, coach_client = accounts
    job = str(uuid4())

    assert owner.get(
        f"/api/jobs/{job}/shot-statistics"
    ).status_code == 404


def test_reference_job_requires_separate_ownership(accounts):
    store, player, other, coach, owner, foreign, coach_client = accounts
    first = str(uuid4())
    second = str(uuid4())

    store.assign_job(first, player["id"])
    store.assign_job(second, other["id"])

    for method, suffix in (("GET", ""), ("POST", ""), ("GET", "/status")):
        response = owner.request(
            method,
            f"/video/results/{first}/shots/1/comparison-video{suffix}",
            params={
                "reference_job_id": second,
                "coach_approved": "true",
            },
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "Analysis not found"


def test_coach_denied_personalized_feedback(accounts):
    store, player, other, coach, owner, foreign, coach_client = accounts
    job = str(uuid4())
    profile = store.create_player(coach["id"], "Test Athlete")
    store.assign_job(job, coach["id"], profile["id"])

    assert coach_client.get(
        f"/video/results/{job}/coaching"
    ).status_code == 403

    assert coach_client.get(
        f"/video/results/{job}/shot-evidence"
    ).status_code not in (401, 403)