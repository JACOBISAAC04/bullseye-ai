"""Test-only authenticated client for legacy endpoint regression tests."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from fastapi.testclient import TestClient as _TestClient

from app.api.accounts import _store
from app.auth_storage import AuthStorage


_JOB_PATTERN = re.compile(
    r"/(?:video/results|api/jobs)/([^/?#]+)"
)


class LegacyAuthClient(_TestClient):
    """Authenticated client for isolated legacy regression fixtures."""

    def __init__(self, app, *args, **kwargs):
        super().__init__(app, *args, **kwargs)

        self._legacy_tmp = tempfile.TemporaryDirectory(
            prefix="bullseye_legacy_http_"
        )

        self._legacy_store = AuthStorage(
            Path(self._legacy_tmp.name) / "auth.sqlite3"
        )
        self._legacy_store.initialize()

        user = self._legacy_store.register(
            "legacy@example.test",
            "LegacyTestPassword123!",
            "player",
        )

        self._legacy_user_id = user["id"]

        self.cookies.set(
            "bullseye_session",
            self._legacy_store.create_session(
                self._legacy_user_id
            ),
        )

    def request(self, method, url, *args, **kwargs):
        from app.main import app

        previous = app.dependency_overrides.get(_store)

        app.dependency_overrides[_store] = (
            lambda: self._legacy_store
        )

        try:
            match = _JOB_PATTERN.search(str(url))

            if match:
                candidates = [match.group(1)]

                # Some legacy tests put reference_job_id directly
                # inside the URL rather than passing params=.
                query = parse_qs(
                    urlsplit(str(url)).query,
                    keep_blank_values=True,
                )
                candidates.extend(
                    query.get("reference_job_id", [])
                )

                params = kwargs.get("params") or {}

                if hasattr(params, "getlist"):
                    candidates.extend(
                        params.getlist("reference_job_id")
                    )
                elif isinstance(params, dict):
                    value = params.get("reference_job_id")

                    if value is not None:
                        candidates.append(value)

                for candidate in candidates:
                    try:
                        job_id = str(UUID(str(candidate)))
                    except (
                        ValueError,
                        TypeError,
                        AttributeError,
                    ):
                        continue

                    if not self._legacy_store.owns_job(
                        self._legacy_user_id,
                        job_id,
                    ):
                        self._legacy_store.assign_job(
                            job_id,
                            self._legacy_user_id,
                        )

            return super().request(
                method, url, *args, **kwargs
            )

        finally:
            if previous is None:
                app.dependency_overrides.pop(_store, None)
            else:
                app.dependency_overrides[_store] = previous

    def close(self):
        try:
            super().close()
        finally:
            self._legacy_tmp.cleanup()