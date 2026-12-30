"""Authenticated single-video upload security checks."""

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.accounts import _store
from app.auth_storage import AuthStorage
from app.main import app


@pytest.fixture
def clients():
    with tempfile.TemporaryDirectory(prefix="bullseye_upload_auth_") as folder:
        store = AuthStorage(Path(folder) / "auth.sqlite3")
        store.initialize()

        player = store.register(
            "upload-player@example.test",
            "UploadPlayerPassword123!",
            "player",
        )
        coach = store.register(
            "upload-coach@example.test",
            "UploadCoachPassword123!",
            "coach",
        )
        other = store.register(
            "upload-other@example.test",
            "UploadOtherPassword123!",
            "coach",
        )

        previous = app.dependency_overrides.get(_store)
        app.dependency_overrides[_store] = lambda: store

        try:
            with (
                TestClient(app) as anonymous,
                TestClient(app) as player_client,
                TestClient(app) as coach_client,
            ):
                for client, user in (
                    (player_client, player),
                    (coach_client, coach),
                ):
                    token = store.create_session(user["id"])
                    client.cookies.set("bullseye_session", token)
                    from app.api.accounts import _csrf_for_session
                    client.cookies.set(
                        "bullseye_csrf",
                        _csrf_for_session(token),
                    )

                profile = store.create_player(coach["id"], "Athlete One")
                foreign = store.create_player(other["id"], "Other Athlete")

                yield (
                    anonymous,
                    player_client,
                    coach_client,
                    profile,
                    foreign,
                )
        finally:
            if previous is None:
                app.dependency_overrides.pop(_store, None)
            else:
                app.dependency_overrides[_store] = previous


def upload(client, data=None, csrf=True):
    headers = (
        {"x-bullseye-csrf": client.cookies.get("bullseye_csrf", "")}
        if csrf else {}
    )
    return client.post(
        "/video/analyze",
        files={"file": ("invalid.txt", b"not a video", "text/plain")},
        data=data or {},
        headers=headers,
    )


def test_anonymous_upload_rejected(clients):
    anonymous, player, coach, profile, foreign = clients
    assert upload(anonymous).status_code == 401


def test_player_upload_requires_csrf(clients):
    anonymous, player, coach, profile, foreign = clients
    assert upload(player, csrf=False).status_code == 403


def test_player_cannot_select_coach_profile(clients):
    anonymous, player, coach, profile, foreign = clients
    assert upload(
        player, {"player_id": profile["id"]}
    ).status_code == 403


def test_coach_must_select_profile(clients):
    anonymous, player, coach, profile, foreign = clients
    assert upload(coach).status_code == 400


def test_coach_cannot_use_foreign_profile(clients):
    anonymous, player, coach, profile, foreign = clients
    assert upload(
        coach, {"player_id": foreign["id"]}
    ).status_code == 404


def test_valid_identity_reaches_file_validation(clients):
    anonymous, player, coach, profile, foreign = clients
    assert upload(player).status_code == 400
    assert upload(
        coach, {"player_id": profile["id"]}
    ).status_code == 400