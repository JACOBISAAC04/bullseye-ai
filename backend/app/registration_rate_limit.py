"""Persistent registration throttling scoped to an account store.

Each database's test accounts have an independent scope. Production
accounts share their production database scope.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path

WINDOW_SECONDS = 900
REGISTRATION_LIMIT = 10


class RegistrationRateLimiter:
    def __init__(self, database: str | Path):
        self.database = Path(database)

    def _connect(self):
        conn = sqlite3.connect(
            str(self.database),
            timeout=30,
            isolation_level=None,
        )
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def initialize(self):
        self.database.parent.mkdir(parents=True, exist_ok=True)

        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS registration_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope_ip_hash TEXT NOT NULL,
                    occurred_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS
                idx_registration_attempts_scope_time
                ON registration_attempts(scope_ip_hash, occurred_at)
                """
            )

    @staticmethod
    def _key(ip: str, scope: str):
        material = scope + "\x00" + ip.strip()

        return hashlib.sha256(
            material.encode("utf-8")
        ).hexdigest()

    def attempt(self, ip: str, scope: str) -> int:
        """Reserve one attempt atomically; return retry seconds if blocked."""
        now = int(time.time())
        key = self._key(ip, scope)

        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")

            try:
                conn.execute(
                    """
                    DELETE FROM registration_attempts
                    WHERE occurred_at <= ?
                    """,
                    (now - WINDOW_SECONDS,),
                )

                count, oldest = conn.execute(
                    """
                    SELECT COUNT(*), MIN(occurred_at)
                    FROM registration_attempts
                    WHERE scope_ip_hash = ?
                      AND occurred_at > ?
                    """,
                    (key, now - WINDOW_SECONDS),
                ).fetchone()

                if count >= REGISTRATION_LIMIT:
                    retry = max(
                        1,
                        oldest + WINDOW_SECONDS + 1 - now,
                    )
                    conn.commit()
                    return retry

                conn.execute(
                    """
                    INSERT INTO registration_attempts
                    (scope_ip_hash, occurred_at)
                    VALUES (?, ?)
                    """,
                    (key, now),
                )

                conn.commit()
                return 0

            except BaseException:
                conn.rollback()
                raise


def default_registration_limiter():
    path = Path(
        os.environ.get(
            "BULLSEYE_REGISTRATION_LIMIT_DB",
            str(
                Path(__file__).resolve().parents[1]
                / "data"
                / "registration_rate_limits.sqlite3"
            ),
        )
    )

    limiter = RegistrationRateLimiter(path)
    limiter.initialize()
    return limiter