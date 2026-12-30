"""Security tests for session-bound CSRF protection."""

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.accounts import _csrf_for_session, _store
from app.auth_storage import AuthStorage
from app.main import app


@pytest.fixture
def session_client():
    with tempfile.TemporaryDirectory(
        prefix="bullseye_csrf_"
    ) as directory:

        store = AuthStorage(
            Path(directory) / "auth.sqlite3"
        )

        store.initialize()

        user = store.register(
            "csrf-session@example.test",
            "SessionCsrfPassword123!",
            "player",
        )

        previous = app.dependency_overrides.get(_store)
        app.dependency_overrides[_store] = lambda: store

        try:
            with TestClient(app) as client:
                yield client, store, user
        finally:
            if previous is None:
                app.dependency_overrides.pop(_store, None)
            else:
                app.dependency_overrides[_store] = previous


def upload(client, csrf):
    return client.post(
        "/video/analyze",
        content=b"invalid multipart body",
        headers={
            "content-type": (
                "multipart/form-data; boundary=broken"
            ),
            "x-bullseye-csrf": csrf,
        },
    )


def test_csrf_tokens_differ_across_sessions(session_client):
    client, store, user = session_client

    first = store.create_session(user["id"])
    second = store.create_session(user["id"])

    assert first != second
    assert _csrf_for_session(first) != _csrf_for_session(second)


def test_cross_session_csrf_rejected_even_when_header_matches_cookie(
    session_client,
):
    client, store, user = session_client

    first = store.create_session(user["id"])
    second = store.create_session(user["id"])

    first_csrf = _csrf_for_session(first)

    client.cookies.set(
        "bullseye_session",
        second,
    )

    client.cookies.set(
        "bullseye_csrf",
        first_csrf,
    )

    response = upload(
        client,
        first_csrf,
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "CSRF validation failed"


def test_current_session_csrf_reaches_multipart_parser(
    session_client,
):
    client, store, user = session_client

    token = store.create_session(user["id"])
    csrf = _csrf_for_session(token)

    client.cookies.set(
        "bullseye_session",
        token,
    )

    client.cookies.set(
        "bullseye_csrf",
        csrf,
    )

    response = upload(
        client,
        csrf,
    )

    assert response.status_code == 400


def test_revoked_session_cannot_use_its_csrf_token(
    session_client,
):
    client, store, user = session_client

    token = store.create_session(user["id"])
    csrf = _csrf_for_session(token)

    store.revoke_session(token)

    client.cookies.set(
        "bullseye_session",
        token,
    )

    client.cookies.set(
        "bullseye_csrf",
        csrf,
    )

    response = upload(
        client,
        csrf,
    )

    assert response.status_code == 401