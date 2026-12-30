"""Verify upload authorization runs before multipart parsing."""

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.accounts import _store, _csrf_for_session
from app.auth_storage import AuthStorage
from app.main import app


@pytest.fixture
def client():
    with tempfile.TemporaryDirectory() as directory:
        store = AuthStorage(Path(directory) / "auth.sqlite3")
        store.initialize()
        user = store.register(
            "boundary@example.test",
            "BoundaryPassword123!",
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


def malformed_upload(client, headers=None):
    supplied = {
        "content-type": "multipart/form-data; boundary=broken"
    }
    supplied.update(headers or {})
    return client.post(
        "/video/analyze",
        content=b"not a valid multipart request",
        headers=supplied,
    )


def test_anonymous_is_rejected_before_parsing(client):
    browser, store, user = client
    response = malformed_upload(browser)
    assert response.status_code == 401
    assert response.json()["detail"] == "Sign in required"


def test_invalid_session_is_rejected_before_parsing(client):
    browser, store, user = client
    browser.cookies.set("bullseye_session", "invalid")
    response = malformed_upload(browser)
    assert response.status_code == 401


def test_authenticated_without_csrf_rejected_before_parsing(client):
    browser, store, user = client
    browser.cookies.set(
        "bullseye_session",
        store.create_session(user["id"]),
    )
    response = malformed_upload(browser)
    assert response.status_code == 403
    assert response.json()["detail"] == "CSRF validation failed"


def test_authenticated_wrong_csrf_rejected_before_parsing(client):
    browser, store, user = client
    browser.cookies.set(
        "bullseye_session",
        store.create_session(user["id"]),
    )
    browser.cookies.set("bullseye_csrf", "correct")
    response = malformed_upload(
        browser,
        {"x-bullseye-csrf": "incorrect"},
    )
    assert response.status_code == 403


def test_authenticated_matching_csrf_reaches_parser(client):
    browser, store, user = client
    browser.cookies.set(
        "bullseye_session",
        store.create_session(user["id"]),
    )
    browser.cookies.set(
        "bullseye_csrf",
        _csrf_for_session(browser.cookies["bullseye_session"]),
    )
    response = malformed_upload(
        browser,
        {"x-bullseye-csrf": browser.cookies["bullseye_csrf"]},
    )
    assert response.status_code == 400


def test_foreign_origin_rejected_before_parsing(client):
    browser, store, user = client
    browser.cookies.set(
        "bullseye_session",
        store.create_session(user["id"]),
    )
    browser.cookies.set(
        "bullseye_csrf",
        _csrf_for_session(browser.cookies["bullseye_session"]),
    )
    response = malformed_upload(
        browser,
        {
            "x-bullseye-csrf": browser.cookies["bullseye_csrf"],
            "origin": "https://untrusted.example",
        },
    )
    assert response.status_code == 403