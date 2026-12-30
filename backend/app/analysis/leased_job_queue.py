"""Isolated lease-aware SQLite queue prototype.

Workers must heartbeat while processing. Expired jobs can be
reclaimed, so actual video execution must be idempotent.
"""

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


class LeasedJobQueue:
    def __init__(self, database_path, clock=None):
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock if clock is not None else time.time
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(str(self.path), timeout=30)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout = 30000")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self):
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS leased_jobs (
                    job_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL CHECK (
                        state IN ('queued', 'running', 'completed', 'failed')
                    ),
                    payload TEXT NOT NULL,
                    result TEXT,
                    error TEXT,
                    owner_token TEXT,
                    lease_until REAL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_leased_jobs_state
                ON leased_jobs(state, created_at)
            """)

    def enqueue(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a dictionary")

        serialized = json.dumps(payload, allow_nan=False)

        if len(serialized.encode("utf-8")) > 65536:
            raise ValueError("Payload exceeds 64 KiB")

        job_id = str(uuid.uuid4())
        timestamp = float(self.clock())

        with self._connect() as connection:
            connection.execute("""
                INSERT INTO leased_jobs (
                    job_id, state, payload, created_at, updated_at
                ) VALUES (?, 'queued', ?, ?, ?)
            """, (job_id, serialized, timestamp, timestamp))

        return job_id

    def get(self, job_id):
        try:
            if str(uuid.UUID(job_id)) != job_id:
                return None
        except (ValueError, TypeError, AttributeError):
            return None

        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM leased_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()

        if row is None:
            return None

        return {
            "job_id": row["job_id"],
            "state": row["state"],
            "payload": json.loads(row["payload"]),
            "result": (
                json.loads(row["result"])
                if row["result"] is not None else None
            ),
            "error": row["error"],
            "owner_token": row["owner_token"],
            "lease_until": row["lease_until"],
            "attempts": row["attempts"],
        }

    def claim_next(self, lease_seconds=300):
        if type(lease_seconds) not in (int, float):
            raise ValueError("Invalid lease duration")
        if not 1 <= lease_seconds <= 86400:
            raise ValueError("Lease duration out of range")

        timestamp = float(self.clock())
        owner_token = str(uuid.uuid4())

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")

            row = connection.execute("""
                SELECT job_id FROM leased_jobs
                WHERE state = 'queued'
                   OR (state = 'running' AND lease_until <= ?)
                ORDER BY created_at, rowid
                LIMIT 1
            """, (timestamp,)).fetchone()

            if row is None:
                return None

            job_id = row["job_id"]

            cursor = connection.execute("""
                UPDATE leased_jobs
                SET state = 'running',
                    owner_token = ?,
                    lease_until = ?,
                    attempts = attempts + 1,
                    updated_at = ?
                WHERE job_id = ?
                  AND (
                    state = 'queued'
                    OR (state = 'running' AND lease_until <= ?)
                  )
            """, (
                owner_token,
                timestamp + lease_seconds,
                timestamp,
                job_id,
                timestamp,
            ))

            if cursor.rowcount != 1:
                raise RuntimeError("Atomic lease claim failed")

        return self.get(job_id)

    def heartbeat(self, job_id, owner_token, lease_seconds=300):
        if type(lease_seconds) not in (int, float):
            raise ValueError("Invalid lease duration")
        if not 1 <= lease_seconds <= 86400:
            raise ValueError("Lease duration out of range")

        timestamp = float(self.clock())

        with self._connect() as connection:
            cursor = connection.execute("""
                UPDATE leased_jobs
                SET lease_until = ?,
                    updated_at = ?
                WHERE job_id = ?
                  AND owner_token = ?
                  AND state = 'running'
                  AND lease_until > ?
            """, (
                timestamp + lease_seconds,
                timestamp,
                job_id,
                owner_token,
                timestamp,
            ))

            if cursor.rowcount != 1:
                raise ValueError("Lease ownership lost")

    def complete(self, job_id, owner_token, result):
        if not isinstance(result, dict):
            raise ValueError("Result must be a dictionary")

        serialized = json.dumps(result, allow_nan=False)
        timestamp = float(self.clock())

        with self._connect() as connection:
            cursor = connection.execute("""
                UPDATE leased_jobs
                SET state = 'completed',
                    result = ?,
                    owner_token = NULL,
                    lease_until = NULL,
                    updated_at = ?
                WHERE job_id = ?
                  AND owner_token = ?
                  AND state = 'running'
                  AND lease_until > ?
            """, (
                serialized,
                timestamp,
                job_id,
                owner_token,
                timestamp,
            ))

            if cursor.rowcount != 1:
                raise ValueError("Lease ownership lost")

    def fail(self, job_id, owner_token, error):
        timestamp = float(self.clock())
        error_code = str(error)[:100]

        with self._connect() as connection:
            cursor = connection.execute("""
                UPDATE leased_jobs
                SET state = 'failed',
                    error = ?,
                    owner_token = NULL,
                    lease_until = NULL,
                    updated_at = ?
                WHERE job_id = ?
                  AND owner_token = ?
                  AND state = 'running'
                  AND lease_until > ?
            """, (
                error_code,
                timestamp,
                job_id,
                owner_token,
                timestamp,
            ))

            if cursor.rowcount != 1:
                raise ValueError("Lease ownership lost")