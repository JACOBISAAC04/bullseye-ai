"""Persistent login throttling for Bullseye.

Uses a separate SQLite database to avoid modifying account storage.
Do not use untrusted forwarding headers for client identity.
"""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from threading import Lock

WINDOW_SECONDS = 900
EMAIL_IP_LIMIT = 5
IP_LIMIT = 30

_SCHEMA_LOCK = Lock()


class LoginRateLimiter:
    def __init__(self, database: str | Path):
        self.database = Path(database)

    def initialize(self):
        with _SCHEMA_LOCK:
            self.database.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS login_failures (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ip_hash TEXT NOT NULL,
                        email_ip_hash TEXT NOT NULL,
                        occurred_at INTEGER NOT NULL
                    )
                    """
                )

                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                    idx_login_failures_ip_time
                    ON login_failures(ip_hash, occurred_at)
                    """
                )

                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS
                    idx_login_failures_email_ip_time
                    ON login_failures(email_ip_hash, occurred_at)
                    """
                )

                conn.commit()

    def _connect(self):
        conn = sqlite3.connect(
            str(self.database),
            timeout=30,
            isolation_level=None,
        )
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    @staticmethod
    def _keys(email: str, ip: str):
        normalized_email = email.strip().lower()
        normalized_ip = ip.strip()

        ip_hash = hashlib.sha256(
            normalized_ip.encode("utf-8")
        ).hexdigest()

        email_ip_hash = hashlib.sha256(
            (normalized_ip + "\x00" + normalized_email).encode(
                "utf-8"
            )
        ).hexdigest()

        return ip_hash, email_ip_hash

    @staticmethod
    def _prune(conn, now):
        conn.execute(
            "DELETE FROM login_failures WHERE occurred_at <= ?",
            (now - WINDOW_SECONDS,),
        )

    @staticmethod
    def _counts(conn, ip_hash, email_ip_hash, now):
        ip_rows = conn.execute(
            """
            SELECT COUNT(*), MIN(occurred_at)
            FROM login_failures
            WHERE ip_hash = ?
              AND occurred_at > ?
            """,
            (ip_hash, now - WINDOW_SECONDS),
        ).fetchone()

        pair_rows = conn.execute(
            """
            SELECT COUNT(*), MIN(occurred_at)
            FROM login_failures
            WHERE email_ip_hash = ?
              AND occurred_at > ?
            """,
            (email_ip_hash, now - WINDOW_SECONDS),
        ).fetchone()

        return ip_rows, pair_rows

    @staticmethod
    def _retry_after(ip_rows, pair_rows, now):
        deadlines = []

        if ip_rows[0] >= IP_LIMIT and ip_rows[1] is not None:
            deadlines.append(
                ip_rows[1] + WINDOW_SECONDS + 1
            )

        if (
            pair_rows[0] >= EMAIL_IP_LIMIT
            and pair_rows[1] is not None
        ):
            deadlines.append(
                pair_rows[1] + WINDOW_SECONDS + 1
            )

        return max(1, min(deadlines) - now) if deadlines else 0

    def check(self, email: str, ip: str) -> int:
        """Return Retry-After seconds, or zero when allowed."""
        now = int(time.time())
        ip_hash, pair_hash = self._keys(email, ip)

        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")

            try:
                self._prune(conn, now)

                ip_rows, pair_rows = self._counts(
                    conn, ip_hash, pair_hash, now
                )

                retry = self._retry_after(
                    ip_rows, pair_rows, now
                )

                conn.commit()
                return retry
            except BaseException:
                conn.rollback()
                raise

    def record_failure(self, email: str, ip: str) -> int:
        """Record failure atomically and return block duration."""
        now = int(time.time())
        ip_hash, pair_hash = self._keys(email, ip)

        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")

            try:
                self._prune(conn, now)

                conn.execute(
                    """
                    INSERT INTO login_failures
                    (ip_hash, email_ip_hash, occurred_at)
                    VALUES (?, ?, ?)
                    """,
                    (ip_hash, pair_hash, now),
                )

                ip_rows, pair_rows = self._counts(
                    conn, ip_hash, pair_hash, now
                )

                retry = self._retry_after(
                    ip_rows, pair_rows, now
                )

                conn.commit()
                return retry
            except BaseException:
                conn.rollback()
                raise

    def clear_success(self, email: str, ip: str):
        """Clear only this email/IP pair, not the entire IP history."""
        _, pair_hash = self._keys(email, ip)

        with closing(self._connect()) as conn:
            conn.execute(
                "DELETE FROM login_failures WHERE email_ip_hash = ?",
                (pair_hash,),
            )


def default_limiter() -> LoginRateLimiter:
    path = Path(
        os.environ.get(
            "BULLSEYE_LOGIN_LIMIT_DB",
            str(
                Path(__file__).resolve().parents[1]
                / "data"
                / "login_rate_limits.sqlite3"
            ),
        )
    )

    limiter = LoginRateLimiter(path)
    limiter.initialize()
    return limiter