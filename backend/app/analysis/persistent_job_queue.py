"""Durable SQLite queue foundation. No automatic video execution."""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


class PersistentJobQueue:
    def __init__(self, database_path):
        self.path = Path(database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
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
                CREATE TABLE IF NOT EXISTS analysis_jobs (
                    job_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL CHECK (
                        state IN ('queued', 'running', 'completed', 'failed')
                    ),
                    payload TEXT NOT NULL,
                    result TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0
                )
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_analysis_jobs_state_created
                ON analysis_jobs(state, created_at)
            """)

    def enqueue(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a dictionary")
        serialized = json.dumps(payload, allow_nan=False)
        if len(serialized.encode("utf-8")) > 65536:
            raise ValueError("Payload exceeds 64 KiB")
        job_id = str(uuid.uuid4())
        timestamp = now()
        with self._connect() as connection:
            connection.execute("""
                INSERT INTO analysis_jobs
                    (job_id, state, payload, created_at, updated_at)
                VALUES (?, 'queued', ?, ?, ?)
            """, (job_id, serialized, timestamp, timestamp))
        return job_id

    def get(self, job_id):
        try:
            if str(uuid.UUID(job_id)) != job_id:
                return None
        except (ValueError, AttributeError, TypeError):
            return None

        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM analysis_jobs WHERE job_id = ?",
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
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "attempts": row["attempts"],
        }

    def claim_next(self):
        """Atomically claim a queued job among competing workers."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("""
                SELECT job_id FROM analysis_jobs
                WHERE state = 'queued'
                ORDER BY created_at, rowid
                LIMIT 1
            """).fetchone()

            if row is None:
                return None

            job_id = row["job_id"]
            cursor = connection.execute("""
                UPDATE analysis_jobs
                SET state = 'running',
                    updated_at = ?,
                    attempts = attempts + 1
                WHERE job_id = ? AND state = 'queued'
            """, (now(), job_id))
            if cursor.rowcount != 1:
                raise RuntimeError("Atomic claim failed")

        return self.get(job_id)

    def complete(self, job_id, result):
        if not isinstance(result, dict):
            raise ValueError("Result must be a dictionary")
        serialized = json.dumps(result, allow_nan=False)
        with self._connect() as connection:
            cursor = connection.execute("""
                UPDATE analysis_jobs
                SET state = 'completed',
                    result = ?,
                    error = NULL,
                    updated_at = ?
                WHERE job_id = ? AND state = 'running'
            """, (serialized, now(), job_id))
            if cursor.rowcount != 1:
                raise ValueError("Job is not running")

    def fail(self, job_id, error):
        message = str(error)[:500]
        with self._connect() as connection:
            cursor = connection.execute("""
                UPDATE analysis_jobs
                SET state = 'failed',
                    error = ?,
                    updated_at = ?
                WHERE job_id = ? AND state = 'running'
            """, (message, now(), job_id))
            if cursor.rowcount != 1:
                raise ValueError("Job is not running")