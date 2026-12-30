"""HTTP tests for persistent login throttling."""

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.accounts import _store
from app.auth_storage import AuthStorage
from app.login_rate_limit import LoginRateLimiter
from app.main import app


@pytest.fixture
def environment(monkeypatch):
    with tempfile.TemporaryDirectory(
        prefix="bullseye_login_limit_"
    ) as directory:
        directory = Path(directory)

        store = AuthStorage(directory / "auth.sqlite3")
        store.initialize()

        user = store.register(
            "rate-limit@example.test",
            "SecureRateLimitPassword123!",
            "player",
        )

        limiter_path = directory / "limits.sqlite3"
        monkeypatch.setenv(
            "BULLSEYE_LOGIN_LIMIT_DB",
            str(limiter_path),
        )

        previous = app.dependency_overrides.get(_store)
        app.dependency_overrides[_store] = lambda: store

        try:
            with TestClient(app) as client:
                yield client, store, user, limiter_path
        finally:
            if previous is None:
                app.dependency_overrides.pop(_store, None)
            else:
                app.dependency_overrides[_store] = previous


def login(client, email, password, headers=None):
    return client.post(
        "/auth/login",
        json={
            "email": email,
            "password": password,
        },
        headers=headers or {},
    )


def test_five_failures_trigger_rate_limit(environment):
    client, _, _, _ = environment

    for attempt in range(4):
        response = login(
            client,
            "rate-limit@example.test",
            "WrongPassword123!",
        )
        assert response.status_code == 401, attempt

    fifth = login(
        client,
        "rate-limit@example.test",
        "WrongPassword123!",
    )

    assert fifth.status_code == 429
    assert int(fifth.headers["retry-after"]) > 0

    blocked = login(
        client,
        "rate-limit@example.test",
        "SecureRateLimitPassword123!",
    )

    assert blocked.status_code == 429


def test_success_clears_pair_failures(environment):
    client, _, _, _ = environment

    for _ in range(3):
        assert login(
            client,
            "rate-limit@example.test",
            "WrongPassword123!",
        ).status_code == 401

    correct = login(
        client,
        "rate-limit@example.test",
        "SecureRateLimitPassword123!",
    )

    assert correct.status_code == 200

    assert login(
        client,
        "rate-limit@example.test",
        "WrongPassword123!",
    ).status_code == 401


def test_unknown_email_uses_generic_error(environment):
    client, _, _, _ = environment

    response = login(
        client,
        "unknown@example.test",
        "WrongPassword123!",
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid credentials"


def test_limiter_survives_new_instance(environment):
    _, _, _, limiter_path = environment

    first = LoginRateLimiter(limiter_path)
    first.initialize()

    for _ in range(5):
        first.record_failure(
            "persist@example.test",
            "127.0.0.1",
        )

    second = LoginRateLimiter(limiter_path)
    second.initialize()

    assert second.check(
        "persist@example.test",
        "127.0.0.1",
    ) > 0


def test_ip_wide_limit(environment):
    _, _, _, limiter_path = environment

    limiter = LoginRateLimiter(limiter_path)
    limiter.initialize()

    for number in range(30):
        limiter.record_failure(
            f"unknown{number}@example.test",
            "192.0.2.25",
        )

    assert limiter.check(
        "different@example.test",
        "192.0.2.25",
    ) > 0

    assert limiter.check(
        "different@example.test",
        "192.0.2.26",
    ) == 0


def test_untrusted_forwarding_header_does_not_bypass_limit(
    environment,
):
    client, _, _, _ = environment

    for number in range(5):
        response = login(
            client,
            "rate-limit@example.test",
            "WrongPassword123!",
            headers={
                "x-forwarded-for": f"198.51.100.{number + 1}"
            },
        )

    assert response.status_code == 429