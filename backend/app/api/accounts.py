"""Bullseye account authentication and coach roster endpoints."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.auth_storage import AuthStorage
from app.login_rate_limit import default_limiter
from app.registration_rate_limit import default_registration_limiter

router = APIRouter(tags=["Accounts"])

SESSION_COOKIE = "bullseye_session"
CSRF_COOKIE = "bullseye_csrf"
SESSION_SECONDS = 604800


def _store() -> AuthStorage:
    path = Path(
        os.environ.get(
            "BULLSEYE_AUTH_DB",
            str(Path(__file__).resolve().parents[2] / "data" / "auth.sqlite3"),
        )
    )
    store = AuthStorage(path)
    store.initialize()
    return store


def _require_user(request: Request, store: AuthStorage = Depends(_store)):
    token = request.cookies.get(SESSION_COOKIE, "")
    user = store.get_session_user(token)

    if user is None:
        raise HTTPException(status_code=401, detail="Sign in required")

    return user


# Accounts allowed to enter made/missed labels (owner, 2026-12-21: the buttons
# are for owner/admin labelling, not for normal users). Comma-separated
# emails; empty or unset means nobody. Read on every call so a change to .env
# takes effect after a container restart without code changes.
OUTCOME_LABELLERS_ENV = "BULLSEYE_OUTCOME_LABELLERS"


def outcome_labeller_emails() -> frozenset:
    raw = os.environ.get(OUTCOME_LABELLERS_ENV, "")
    return frozenset(
        item.strip().lower() for item in raw.split(",") if item.strip()
    )


def can_label_outcomes(user) -> bool:
    email = user.get("email") if isinstance(user, dict) else None
    if not isinstance(email, str) or not email.strip():
        return False
    return email.strip().lower() in outcome_labeller_emails()


def _public_user(user):
    return {**user, "can_label_outcomes": can_label_outcomes(user)}


def _require_coach(user=Depends(_require_user)):
    if user["role"] != "coach":
        raise HTTPException(status_code=403, detail="Coach account required")
    return user


def _check_origin(request: Request):
    origin = request.headers.get("origin")
    if origin is None:
        return

    parsed = urlsplit(origin)

    if (
        parsed.scheme not in ("http", "https")
        or parsed.netloc != request.headers.get("host", "")
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise HTTPException(status_code=403, detail="Invalid origin")


def _csrf_for_session(session_token: str) -> str:
    """Generate a CSRF token bound to the current login session."""
    if not session_token:
        raise ValueError("Session token required")

    return hmac.new(
        session_token.encode("utf-8"),
        b"bullseye:csrf:v1",
        hashlib.sha256,
    ).hexdigest()


def _require_csrf(request: Request):
    _check_origin(request)

    cookie = request.cookies.get(CSRF_COOKIE, "")
    header = request.headers.get("x-bullseye-csrf", "")

    session = request.cookies.get(SESSION_COOKIE, "")
    expected = _csrf_for_session(session) if session else ""

    if (
        not cookie
        or not header
        or not expected
        or not secrets.compare_digest(cookie, header)
        or not secrets.compare_digest(cookie, expected)
    ):
        raise HTTPException(status_code=403, detail="CSRF validation failed")


class Registration(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=12, max_length=1024)
    role: str


class Login(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    # Same cap as registration: no oversized input reaches argon2 (review R2).
    password: str = Field(max_length=1024)


class PlayerCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)


def _set_session(response: Response, store: AuthStorage, user_id: str):
    session = store.create_session(user_id, SESSION_SECONDS)
    csrf = _csrf_for_session(session)
    secure = os.environ.get("BULLSEYE_SECURE_COOKIES") == "1"

    response.set_cookie(
        SESSION_COOKIE,
        session,
        max_age=SESSION_SECONDS,
        httponly=True,
        secure=secure,
        samesite="lax",
        path="/",
    )
    response.set_cookie(
        CSRF_COOKIE,
        csrf,
        max_age=SESSION_SECONDS,
        httponly=False,
        secure=secure,
        samesite="lax",
        path="/",
    )


@router.post("/auth/register", status_code=201)
def register(
    payload: Registration,
    response: Response,
    request: Request,
    store: AuthStorage = Depends(_store),
):
    _check_origin(request)


    client_ip = (
        request.client.host
        if request.client is not None
        else "unknown-client"
    )

    # Isolate independent account stores during testing.
    # The production account store has one stable scope.
    store_scope = str(Path(store.database).resolve())

    retry_after = default_registration_limiter().attempt(
        client_ip,
        store_scope,
    )

    if retry_after:
        raise HTTPException(
            status_code=429,
            detail="Too many registration attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    try:
        user = store.register(payload.email, payload.password, payload.role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _set_session(response, store, user["id"])
    return _public_user(user)


@router.post("/auth/login")
def login(
    payload: Login,
    response: Response,
    request: Request,
    store: AuthStorage = Depends(_store),
):
    _check_origin(request)

    limiter = default_limiter()
    client_ip = (
        request.client.host
        if request.client is not None
        else "unknown-client"
    )

    retry_after = limiter.check(payload.email, client_ip)

    if retry_after:
        raise HTTPException(
            status_code=429,
            detail="Too many login attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    user = store.authenticate(payload.email, payload.password)

    if user is None:
        retry_after = limiter.record_failure(
            payload.email,
            client_ip,
        )

        if retry_after:
            raise HTTPException(
                status_code=429,
                detail="Too many login attempts. Try again later.",
                headers={"Retry-After": str(retry_after)},
            )

        raise HTTPException(
            status_code=401,
            detail="Invalid credentials",
        )

    limiter.clear_success(payload.email, client_ip)

    _set_session(response, store, user["id"])
    return _public_user(user)


@router.get("/auth/me")
def me(user=Depends(_require_user)):
    return _public_user(user)


@router.post("/auth/logout")
def logout(
    request: Request,
    response: Response,
    store: AuthStorage = Depends(_store),
    _csrf=Depends(_require_csrf),
    user=Depends(_require_user),
):
    store.revoke_session(request.cookies[SESSION_COOKIE])
    response.delete_cookie(SESSION_COOKIE, path="/")
    response.delete_cookie(CSRF_COOKIE, path="/")
    return {"ok": True}


@router.post("/coach/players", status_code=201)
def create_player(
    payload: PlayerCreate,
    coach=Depends(_require_coach),
    store: AuthStorage = Depends(_store),
    _csrf=Depends(_require_csrf),
):
    try:
        return store.create_player(coach["id"], payload.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/coach/players")
def list_players(
    coach=Depends(_require_coach),
    store: AuthStorage = Depends(_store),
):
    return store.list_players(coach["id"])


@router.get("/coach/players/{player_id}/jobs")
def player_jobs(
    player_id: str,
    coach=Depends(_require_coach),
    store: AuthStorage = Depends(_store),
):
    profiles = store.list_players(coach["id"])

    if not any(profile["id"] == player_id for profile in profiles):
        raise HTTPException(status_code=404, detail="Player not found")

    return store.list_player_jobs(coach["id"], player_id)