"""Authenticate video uploads before multipart request parsing."""

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.accounts import (
    SESSION_COOKIE,
    _require_csrf,
    _store,
)


def install_upload_boundary(app):
    @app.middleware("http")
    async def authenticate_upload_before_parsing(
        request: Request,
        call_next,
    ):
        if (
            request.scope.get("path") != "/video/analyze"
            or request.method != "POST"
        ):
            return await call_next(request)

        try:
            factory = app.dependency_overrides.get(_store, _store)
            store = factory()
            token = request.cookies.get(SESSION_COOKIE, "")

            if store.get_session_user(token) is None:
                raise HTTPException(
                    status_code=401,
                    detail="Sign in required",
                )

            _require_csrf(request)

        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
            )

        return await call_next(request)