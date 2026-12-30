"""Phase 35C-R registration throttling tests."""

import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.accounts import _store
from app.auth_storage import AuthStorage
from app.main import app
from app.registration_rate_limit import RegistrationRateLimiter


@pytest.fixture
def environment(monkeypatch):
    with tempfile.TemporaryDirectory(
        prefix="bullseye_registration_"
    ) as tmp:
        directory = Path(tmp)

        store = AuthStorage(directory / "auth.sqlite3")
        store.initialize()

        limits = directory / "limits.sqlite3"

        monkeypatch.setenv(
            "BULLSEYE_REGISTRATION_LIMIT_DB",
            str(limits),
        )

        previous = app.dependency_overrides.get(_store)
        app.dependency_overrides[_store] = lambda: store

        try:
            with TestClient(app) as client:
                yield client, store, limits
        finally:
            if previous is None:
                app.dependency_overrides.pop(_store, None)
            else:
                app.dependency_overrides[_store] = previous


def signup(client, number, role="player", headers=None):
    return client.post(
        "/auth/register",
        json={
            "email": f"signup{number}@example.test",
            "password": "SecureRegistrationPassword123!",
            "role": role,
        },
        headers=headers or {},
    )


def test_ten_attempts_allowed_eleventh_blocked(environment):
    client, _, _ = environment

    for number in range(10):
        response = signup(client, number)
        assert response.status_code == 201, response.text

    response = signup(client, 10)

    assert response.status_code == 429
    assert int(response.headers["retry-after"]) > 0


def test_invalid_role_counts(environment):
    client, _, _ = environment

    assert signup(
        client,
        100,
        role="administrator",
    ).status_code == 400

    for number in range(9):
        assert signup(client, number).status_code == 201

    assert signup(client, 200).status_code == 429


def test_invalid_origin_does_not_count(environment):
    client, _, limits = environment

    response = signup(
        client,
        0,
        headers={"origin": "https://untrusted.example"},
    )

    assert response.status_code == 403
    assert not limits.exists()


def test_persistent_counter(environment):
    _, _, limits = environment

    first = RegistrationRateLimiter(limits)
    first.initialize()

    for _ in range(10):
        assert first.attempt("192.0.2.10", "database-a") == 0

    second = RegistrationRateLimiter(limits)
    second.initialize()

    assert second.attempt("192.0.2.10", "database-a") > 0


def test_different_ips_and_stores_isolated(environment):
    _, _, limits = environment

    limiter = RegistrationRateLimiter(limits)
    limiter.initialize()

    for _ in range(10):
        assert limiter.attempt(
            "192.0.2.10",
            "database-a",
        ) == 0

    assert limiter.attempt("192.0.2.10", "database-a") > 0
    assert limiter.attempt("192.0.2.11", "database-a") == 0
    assert limiter.attempt("192.0.2.10", "database-b") == 0


def test_forwarded_header_not_trusted(environment):
    client, _, _ = environment

    for number in range(10):
        response = signup(
            client,
            number,
            headers={
                "x-forwarded-for": f"198.51.100.{number + 1}"
            },
        )
        assert response.status_code == 201

    response = signup(
        client,
        10,
        headers={"x-forwarded-for": "203.0.113.200"},
    )

    assert response.status_code == 429


def test_duplicate_registration_counts(environment):
    client, _, _ = environment

    assert signup(client, 0).status_code == 201
    assert signup(client, 0).status_code == 400

    for number in range(1, 9):
        assert signup(client, number).status_code == 201

    assert signup(client, 9).status_code == 429