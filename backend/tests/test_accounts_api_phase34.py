"""HTTP regression tests for Bullseye account endpoints."""

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.accounts import _store
from app.auth_storage import AuthStorage
from app.main import app


@pytest.fixture
def clients():
    with tempfile.TemporaryDirectory(prefix="bullseye_accounts_") as tmp:
        store = AuthStorage(Path(tmp) / "auth.sqlite3")
        store.initialize()

        app.dependency_overrides[_store] = lambda: store

        try:
            with (
                TestClient(app) as coach,
                TestClient(app) as player,
                TestClient(app) as other,
            ):
                yield coach, player, other, store
        finally:
            app.dependency_overrides.pop(_store, None)


def signup(client, email, role):
    response = client.post(
        "/auth/register",
        json={
            "email": email,
            "password": "SecureTestPassword123!",
            "role": role,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def csrf(client):
    return {"x-bullseye-csrf": client.cookies["bullseye_csrf"]}


def test_coach_roster_is_private(clients):
    coach, player, other, store = clients

    owner = signup(coach, "coach@example.test", "coach")
    signup(player, "player@example.test", "player")
    signup(other, "other@example.test", "coach")

    created = coach.post(
        "/coach/players",
        json={"name": "Player One"},
        headers=csrf(coach),
    )
    assert created.status_code == 201, created.text
    profile = created.json()

    assert coach.get("/coach/players").json() == [profile]
    assert other.get("/coach/players").json() == []

    assert player.post(
        "/coach/players",
        json={"name": "Not Allowed"},
        headers=csrf(player),
    ).status_code == 403

    assert other.get(
        f"/coach/players/{profile['id']}/jobs"
    ).status_code == 404

    store.assign_job("test-job-1", owner["id"], profile["id"])

    jobs = coach.get(f"/coach/players/{profile['id']}/jobs")
    assert jobs.status_code == 200
    assert [job["job_id"] for job in jobs.json()] == ["test-job-1"]

    assert other.get(
        f"/coach/players/{profile['id']}/jobs"
    ).status_code == 404


def test_login_rejects_oversized_password_before_hashing(clients, monkeypatch):
    coach, _, _, store = clients
    signup(coach, "big@example.test", "coach")

    def must_not_authenticate(*args, **kwargs):
        raise AssertionError("oversized password reached authentication")

    monkeypatch.setattr(store, "authenticate", must_not_authenticate)
    response = coach.post(
        "/auth/login",
        json={"email": "big@example.test", "password": "x" * 1025},
    )
    assert response.status_code == 422


def test_unknown_email_still_runs_password_verification(clients, monkeypatch):
    _, _, _, store = clients
    import app.auth_storage as auth_storage

    calls = []
    real = auth_storage._HASHER

    class CountingHasher:
        def hash(self, password):
            return real.hash(password)

        def verify(self, hash_, password):
            calls.append(hash_)
            return real.verify(hash_, password)

    monkeypatch.setattr(auth_storage, "_HASHER", CountingHasher())
    assert store.authenticate("nobody@example.test", "SecureTestPassword123!") is None
    assert len(calls) == 1 and calls[0].startswith("$argon2")


def test_login_logout_and_csrf(clients):
    coach, _, _, _ = clients

    user = signup(coach, "login@example.test", "coach")

    assert coach.get("/auth/me").json() == user

    assert coach.post(
        "/coach/players",
        json={"name": "Blocked"},
    ).status_code == 403

    assert coach.post(
        "/coach/players",
        json={"name": "Blocked"},
        headers={
            **csrf(coach),
            "origin": "https://untrusted.example",
        },
    ).status_code == 403

    assert coach.post(
        "/coach/players",
        json={"name": "Allowed"},
        headers=csrf(coach),
    ).status_code == 201

    assert coach.post("/auth/logout").status_code == 403

    assert coach.post(
        "/auth/logout", headers=csrf(coach)
    ).status_code == 200

    assert coach.get("/auth/me").status_code == 401

    wrong = coach.post(
        "/auth/login",
        json={
            "email": "login@example.test",
            "password": "IncorrectPassword123!",
        },
    )
    assert wrong.status_code == 401

    correct = coach.post(
        "/auth/login",
        json={
            "email": "login@example.test",
            "password": "SecureTestPassword123!",
        },
    )
    assert correct.status_code == 200
    assert coach.get("/auth/me").json() == user


def test_anonymous_and_duplicate(clients):
    coach, player, _, _ = clients

    assert coach.get("/auth/me").status_code == 401
    assert coach.get("/coach/players").status_code == 401

    signup(player, "duplicate@example.test", "player")

    duplicate = coach.post(
        "/auth/register",
        json={
            "email": "duplicate@example.test",
            "password": "SecureTestPassword123!",
            "role": "coach",
        },
    )
    assert duplicate.status_code == 400


def test_invalid_role_and_origin(clients):
    coach, _, _, _ = clients

    invalid = coach.post(
        "/auth/register",
        json={
            "email": "invalid@example.test",
            "password": "SecureTestPassword123!",
            "role": "admin",
        },
    )
    assert invalid.status_code == 400

    rejected = coach.post(
        "/auth/register",
        json={
            "email": "origin@example.test",
            "password": "SecureTestPassword123!",
            "role": "player",
        },
        headers={"origin": "https://untrusted.example"},
    )
    assert rejected.status_code == 403