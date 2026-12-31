"""Enforce account ownership of private basketball analysis results."""

from uuid import UUID

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.routing import Match

from app.api.accounts import SESSION_COOKIE, _require_csrf, _store


def result_routes(app):
    found = []
    for entry in app.routes:
        router = getattr(entry, "original_router", None)
        if router is None:
            continue
        for route in router.routes:
            path = getattr(route, "path", "")
            if (
                path.startswith("/video/results/")
                or path.startswith("/api/jobs/")
            ):
                found.append(route)
    return found


def install_result_access_guard(app):
    routes = result_routes(app)

    # 24 since 2026-12-02: /video/results/{job_id}/status (queued analysis).
    # 25 since 2026-12-16: /video/results/{job_id}/tips (evidence tips, D4).
    # 26 since 2026-12-19: PUT /api/jobs/{job_id}/shots/{n}/outcome (labels).
    # 27 since 2026-12-30: /video/results/{job_id}/vertical-video (9:16 export).
    # 29 since 2026-12-31: POST vertical-video (queue it) and vertical-video/status.
    # 31 since 2026-12-31: POST comparison-video (queue it) and comparison-video/status.
    if len(routes) != 31:
        raise RuntimeError(
            f"Expected 31 result routes, found {len(routes)}"
        )

    for route in routes:
        if not (
            "{job_id}" in route.path
            or "{player_job_id}" in route.path
        ):
            raise RuntimeError(
                f"Missing job parameter: {route.path}"
            )

    @app.middleware("http")
    async def enforce_result_ownership(request: Request, call_next):
        matched = None
        params = {}

        for route in routes:
            match, scope = route.matches(request.scope)
            if (
                match == Match.FULL
                and request.method in route.methods
            ):
                matched = route
                params = scope.get("path_params", {})
                break

        if matched is None:
            return await call_next(request)

        try:
            # Dependency overrides are used by isolated test fixtures.
            # With no override, production uses its real auth database.
            factory = app.dependency_overrides.get(_store, _store)
            store = factory()

            user = store.get_session_user(
                request.cookies.get(SESSION_COOKIE, "")
            )

            if user is None:
                raise HTTPException(
                    status_code=401,
                    detail="Sign in required",
                )

            value = (
                params.get("job_id")
                or params.get("player_job_id")
            )

            try:
                job_id = str(UUID(str(value)))
            except (ValueError, TypeError, AttributeError):
                # Preserve endpoint validation for signed-in callers.
                return await call_next(request)

            if not store.owns_job(user["id"], job_id):
                raise HTTPException(
                    status_code=404,
                    detail="Analysis not found",
                )

            references = request.query_params.getlist(
                "reference_job_id"
            )

            if len(references) > 1:
                raise HTTPException(
                    status_code=400,
                    detail="Duplicate reference job",
                )

            if references:
                try:
                    reference_id = str(UUID(references[0]))
                except (ValueError, TypeError, AttributeError):
                    return await call_next(request)

                if not store.owns_job(
                    user["id"], reference_id
                ):
                    raise HTTPException(
                        status_code=404,
                        detail="Analysis not found",
                    )

            player_only_suffixes = (
                "/coaching",
                "/measured-coaching",
                "/player-summary",
                "/player-feedback",
                "/player",
            )

            if (
                user["role"] == "coach"
                and any(
                    matched.path.endswith(suffix)
                    for suffix in player_only_suffixes
                )
            ):
                raise HTTPException(
                    status_code=403,
                    detail="Player coaching feedback is unavailable to coaches",
                )

            if request.method not in ("GET", "HEAD", "OPTIONS"):
                _require_csrf(request)

        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
            )

        return await call_next(request)

    return len(routes)