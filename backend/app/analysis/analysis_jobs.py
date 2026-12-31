"""Queued video analysis for the deployed site (security review R1, 2026-12-02).

One in-process worker thread runs one analysis at a time, in upload order.
Job state lives in SQLite on the data volume so status survives a restart.
A job that was running when the process stopped is marked failed
(``interrupted``) instead of re-run, because the pipeline refuses to overwrite
partial outputs (CLAUDE.md section 4); the user uploads again.

Limits, checked atomically when a job is queued:
- one active (queued or running) job per user  -> ActiveJobLimit
- at most N jobs per user in any 24 hours       -> DailyJobLimit
- at most M jobs waiting in the queue           -> QueueFull

9:16 exports (2026-12-31) wait in their own table, ``export_jobs``, and run on
the same worker, so an export never runs next to an analysis or another
export. Coach comparison videos do the same in ``comparison_jobs``. All kinds
share one first-come, first-served order. Exports and comparisons are each
capped at M waiting jobs and do not count towards the per-user limits.

Why not ``leased_job_queue``: leases and reclaiming exist for separate worker
processes; here the worker is in-process and a reclaimed job could not be
re-run safely, while per-user limits need indexed user columns.

Requires a single uvicorn worker process (``--workers 1``).
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"
STATES = ("queued", "running", "completed", "failed")
DEFAULT_DAILY_LIMIT = 10
DEFAULT_QUEUE_LIMIT = 5
DAY_SECONDS = 86400
MAX_MESSAGE_CHARS = 500
GENERIC_FAILURE = ("analysis_failed", "Analysis failed. Please try again later.")
INTERRUPTED = (
    "interrupted",
    "The server restarted while this video was being analysed. Please upload it again.",
)
ANALYSIS, EXPORT, COMPARISON = "analysis", "export", "comparison"
_TABLES = {ANALYSIS: "analysis_jobs", EXPORT: "export_jobs", COMPARISON: "comparison_jobs"}
_WAITING = " UNION ALL ".join(
    f"SELECT '{kind}' AS kind, job_id, created_at, rowid AS seq FROM {table} WHERE state = 'queued'"
    for kind, table in _TABLES.items()
)
_QUEUE_ORDER = "created_at, kind, seq"
EXPORT_FAILURE = ("export_failed", "The 9:16 video could not be created. Please try again later.")
EXPORT_INTERRUPTED = (
    "interrupted",
    "The server restarted while the 9:16 video was being made. Please try again.",
)
COMPARISON_FAILURE = (
    "comparison_failed", "The comparison video could not be created. Please try again later.")
COMPARISON_INTERRUPTED = (
    "interrupted",
    "The server restarted while the comparison video was being made. Please try again.",
)
_FAILURES = {ANALYSIS: GENERIC_FAILURE, EXPORT: EXPORT_FAILURE, COMPARISON: COMPARISON_FAILURE}
_INTERRUPTIONS = {
    ANALYSIS: INTERRUPTED, EXPORT: EXPORT_INTERRUPTED, COMPARISON: COMPARISON_INTERRUPTED}


class JobLimitError(Exception):
    """A per-user or queue limit refused the job; ``user_message`` is safe to show."""

    status_code = 429
    code = "job_limit"

    def __init__(self, user_message: str):
        super().__init__(self.code)
        self.user_message = user_message


class ActiveJobLimit(JobLimitError):
    status_code = 409
    code = "job_in_progress"


class DailyJobLimit(JobLimitError):
    status_code = 429
    code = "daily_limit"


class QueueFull(JobLimitError):
    status_code = 503
    code = "queue_full"


def _check_uuid(value, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a UUID string")
    try:
        if str(uuid.UUID(value)) != value:
            raise ValueError
    except (ValueError, AttributeError):
        raise ValueError(f"{name} must be a canonical UUID string") from None
    return value


def _check_limit(value, name: str) -> int:
    if type(value) is not int or not 1 <= value <= 1000:
        raise ValueError(f"{name} must be an int between 1 and 1000")
    return value


def limits_from_env(environ) -> tuple[int, int]:
    """(daily per-user limit, queue limit) from BULLSEYE_DAILY_JOB_LIMIT and
    BULLSEYE_QUEUE_LIMIT."""
    out = []
    for name, default in (
        ("BULLSEYE_DAILY_JOB_LIMIT", DEFAULT_DAILY_LIMIT),
        ("BULLSEYE_QUEUE_LIMIT", DEFAULT_QUEUE_LIMIT),
    ):
        raw = environ.get(name)
        if raw is None or raw == "":
            out.append(default)
            continue
        try:
            value = int(raw)
        except ValueError:
            raise ValueError(f"{name} must be an integer") from None
        out.append(_check_limit(value, name))
    return out[0], out[1]


class AnalysisJobStore:
    def __init__(self, database, clock: Callable[[], float] | None = None,
                 daily_limit: int = DEFAULT_DAILY_LIMIT,
                 queue_limit: int = DEFAULT_QUEUE_LIMIT):
        self.database = Path(database)
        self.clock = clock if clock is not None else time.time
        self.daily_limit = _check_limit(daily_limit, "daily_limit")
        self.queue_limit = _check_limit(queue_limit, "queue_limit")
        self._initialize()

    def _connect(self):
        conn = sqlite3.connect(str(self.database), timeout=30, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def _initialize(self):
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS analysis_jobs (
                    job_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    state TEXT NOT NULL
                        CHECK (state IN ('queued', 'running', 'completed', 'failed')),
                    video_path TEXT NOT NULL,
                    request_id TEXT,
                    error_code TEXT,
                    error_message TEXT,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_analysis_jobs_state
                    ON analysis_jobs(state, created_at);
                CREATE INDEX IF NOT EXISTS idx_analysis_jobs_user
                    ON analysis_jobs(user_id, created_at);
                CREATE TABLE IF NOT EXISTS export_jobs (
                    job_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL
                        CHECK (state IN ('queued', 'running', 'completed', 'failed')),
                    error_code TEXT,
                    error_message TEXT,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_export_jobs_state
                    ON export_jobs(state, created_at);
                CREATE TABLE IF NOT EXISTS comparison_jobs (
                    job_id TEXT PRIMARY KEY,
                    player_job_id TEXT NOT NULL,
                    player_shot_number INTEGER NOT NULL,
                    reference_job_id TEXT NOT NULL,
                    reference_shot_number INTEGER NOT NULL,
                    state TEXT NOT NULL
                        CHECK (state IN ('queued', 'running', 'completed', 'failed')),
                    error_code TEXT,
                    error_message TEXT,
                    created_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_comparison_jobs_state
                    ON comparison_jobs(state, created_at);
                """
            )
            # 2026-12-16: declared shooting hand. Added in place so existing
            # databases (the deployed VM) keep their jobs; NULL = not declared.
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(analysis_jobs)")}
            if "shooting_hand" not in columns:
                conn.execute("ALTER TABLE analysis_jobs ADD COLUMN shooting_hand TEXT")

    def _limit_error(self, conn, user_id: str, now: float):
        active = conn.execute(
            "SELECT COUNT(*) FROM analysis_jobs WHERE user_id = ? "
            "AND state IN ('queued', 'running')",
            (user_id,),
        ).fetchone()[0]
        if active:
            return ActiveJobLimit(
                "You already have a video being analysed. Wait for it to finish, then upload the next one."
            )
        today = conn.execute(
            "SELECT COUNT(*) FROM analysis_jobs WHERE user_id = ? AND created_at > ?",
            (user_id, now - DAY_SECONDS),
        ).fetchone()[0]
        if today >= self.daily_limit:
            return DailyJobLimit(
                f"You can analyse up to {self.daily_limit} videos per day. Please try again tomorrow."
            )
        waiting = conn.execute(
            "SELECT COUNT(*) FROM analysis_jobs WHERE state = 'queued'"
        ).fetchone()[0]
        if waiting >= self.queue_limit:
            return QueueFull("The server is busy right now. Please try again in a few minutes.")
        return None

    def check_can_submit(self, user_id: str):
        """Advisory check before the upload is received; ``submit`` re-checks."""
        if not isinstance(user_id, str) or not user_id:
            raise ValueError("user_id required")
        with closing(self._connect()) as conn:
            error = self._limit_error(conn, user_id, float(self.clock()))
        if error is not None:
            raise error

    def submit(self, job_id: str, user_id: str, video_path, request_id: str | None = None,
               shooting_hand: str | None = None):
        _check_uuid(job_id, "job_id")
        if request_id is not None:
            _check_uuid(request_id, "request_id")
        if shooting_hand is not None and shooting_hand not in ("right", "left"):
            raise ValueError("shooting_hand must be 'right' or 'left'")
        if not isinstance(user_id, str) or not user_id:
            raise ValueError("user_id required")
        now = float(self.clock())
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                error = self._limit_error(conn, user_id, now)
                if error is not None:
                    conn.execute("ROLLBACK")
                    raise error
                conn.execute(
                    "INSERT INTO analysis_jobs (job_id, user_id, state, video_path, "
                    "request_id, created_at, shooting_hand) "
                    "VALUES (?, ?, 'queued', ?, ?, ?, ?)",
                    (job_id, user_id, str(video_path), request_id, now, shooting_hand),
                )
                conn.execute("COMMIT")
            except JobLimitError:
                raise
            except BaseException:
                conn.execute("ROLLBACK")
                raise

    def claim_next(self) -> dict | None:
        """Claim the oldest waiting job of any kind. ``kind`` in the returned
        job says which; the single worker runs them all, one at a time."""
        now = float(self.clock())
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    f"SELECT kind, job_id FROM ({_WAITING}) ORDER BY {_QUEUE_ORDER} LIMIT 1"
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                table = _TABLES[row["kind"]]
                conn.execute(
                    f"UPDATE {table} SET state = 'running', started_at = ? "
                    "WHERE job_id = ? AND state = 'queued'",
                    (now, row["job_id"]),
                )
                job = conn.execute(
                    f"SELECT * FROM {table} WHERE job_id = ?", (row["job_id"],)
                ).fetchone()
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return {**dict(job), "kind": row["kind"]}

    def _finish(self, job_id: str, state: str, code=None, message=None, kind: str = ANALYSIS):
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                f"UPDATE {_TABLES[kind]} SET state = ?, error_code = ?, error_message = ?, "
                "finished_at = ? WHERE job_id = ? AND state = 'running'",
                (state, code, message, float(self.clock()), job_id),
            )
        if cursor.rowcount != 1:
            raise ValueError("Job is not running")

    def complete(self, job_id: str, kind: str = ANALYSIS):
        self._finish(job_id, "completed", kind=kind)

    def fail(self, job_id: str, code: str, message: str, kind: str = ANALYSIS):
        if not isinstance(code, str) or not code or not isinstance(message, str):
            raise ValueError("code and message must be strings")
        self._finish(job_id, "failed", code[:100], message[:MAX_MESSAGE_CHARS], kind=kind)

    def submit_export(self, job_id: str) -> dict:
        """Queue the 9:16 export of a finished analysis and return its status.

        Asking again while it waits or runs changes nothing. A finished or
        failed export is queued again: the caller asks only when the file is
        missing. Exports do not count towards the per-user analysis limits."""
        return self._queue_render(EXPORT, job_id)

    def submit_comparison(self, comparison_id: str, player_job_id: str, player_shot_number: int,
                          reference_job_id: str, reference_shot_number: int) -> dict:
        """Queue a coach comparison video; same rules as ``submit_export``.

        ``comparison_id`` names this pair of shots
        (``job_comparison_video.comparison_id``)."""
        _check_uuid(player_job_id, "player_job_id")
        _check_uuid(reference_job_id, "reference_job_id")
        for number in (player_shot_number, reference_shot_number):
            if type(number) is not int or number < 1:
                raise ValueError("shot numbers must be positive ints")
        return self._queue_render(
            COMPARISON, comparison_id, player_job_id=player_job_id,
            player_shot_number=player_shot_number, reference_job_id=reference_job_id,
            reference_shot_number=reference_shot_number)

    def _queue_render(self, kind: str, job_id: str, **values) -> dict:
        """``values`` are extra columns; their names come from this module only."""
        _check_uuid(job_id, "job_id")
        table = _TABLES[kind]
        row_values = {"job_id": job_id, **values, "state": "queued",
                      "created_at": float(self.clock())}
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    f"SELECT state FROM {table} WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row is None or row["state"] not in ("queued", "running"):
                    waiting = conn.execute(
                        f"SELECT COUNT(*) FROM {table} WHERE state = 'queued'"
                    ).fetchone()[0]
                    if waiting >= self.queue_limit:
                        raise QueueFull(
                            "The server is busy right now. Please try again in a few minutes.")
                    conn.execute(
                        f"INSERT OR REPLACE INTO {table} ({', '.join(row_values)}) "
                        f"VALUES ({', '.join('?' * len(row_values))})",
                        tuple(row_values.values()),
                    )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return self.status(job_id, kind=kind)

    def fail_interrupted(self) -> int:
        """Mark jobs left 'running' by a stopped process as failed. Renders
        too: one that brought the process down must not run again by itself."""
        now = float(self.clock())
        count = 0
        with closing(self._connect()) as conn:
            for kind, table in _TABLES.items():
                count += conn.execute(
                    f"UPDATE {table} SET state = 'failed', error_code = ?, "
                    "error_message = ?, finished_at = ? WHERE state = 'running'",
                    (*_INTERRUPTIONS[kind], now),
                ).rowcount
        return count

    def get(self, job_id: str) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def status(self, job_id: str, kind: str = ANALYSIS) -> dict | None:
        """Public status for the owner (no paths or internals). The queue
        position counts waiting jobs of every kind."""
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")          # one snapshot for state and position
            row = conn.execute(
                f"SELECT * FROM {_TABLES[kind]} WHERE job_id = ?", (job_id,)
            ).fetchone()
            position = None
            if row is not None and row["state"] == "queued":
                order = [tuple(item) for item in conn.execute(
                    f"SELECT kind, job_id FROM ({_WAITING}) ORDER BY {_QUEUE_ORDER}")]
                position = order.index((kind, job_id)) + 1
            conn.execute("COMMIT")
        if row is None:
            return None
        error = None
        if row["state"] == "failed":
            error = {"code": row["error_code"], "message": row["error_message"]}
        status = {
            "schema_version": SCHEMA_VERSION,
            "job_id": row["job_id"],
            "state": row["state"],
            "queue_position": position,
            "error": error,
        }
        if kind == ANALYSIS:
            status["shooting_hand"] = row["shooting_hand"]
        return status


class AnalysisWorker:
    """Single background thread that drains the queue with ``runner(job)``.

    ``runner`` returns normally on success and raises on failure. A raised
    exception with a ``code`` and ``user_message`` (e.g. VideoQualityError)
    is shown to the user; anything else becomes a generic failure.
    """

    def __init__(self, store: AnalysisJobStore, runner: Callable[[dict], None],
                 idle_seconds: float = 5.0):
        self.store = store
        self.runner = runner
        self.idle_seconds = idle_seconds
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def run_one(self) -> dict | None:
        """Claim and run one queued job; return the claimed job or None."""
        job = self.store.claim_next()
        if job is None:
            return None
        kind = job["kind"]
        try:
            self.runner(job)
        except Exception as exc:
            code = getattr(exc, "code", None)
            message = getattr(exc, "user_message", None)
            if isinstance(code, str) and isinstance(message, str):
                logger.info("%s job %s rejected: %s", kind, job["job_id"], code)
                self.store.fail(job["job_id"], code, message, kind=kind)
            else:
                logger.exception("%s job %s failed", kind, job["job_id"])
                self.store.fail(job["job_id"], *_FAILURES[kind], kind=kind)
        else:
            self.store.complete(job["job_id"], kind=kind)
        return job

    def _loop(self):
        while True:
            try:
                while self.run_one() is not None:
                    pass
            except Exception:
                logger.exception("Analysis worker error; retrying")
            self._wake.wait(self.idle_seconds)
            self._wake.clear()

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._loop, name="bullseye-analysis-worker", daemon=True
            )
            self._thread.start()

    def notify(self):
        self.start()
        self._wake.set()


class AnalysisJobService:
    """Store + worker for one process. Creating it marks jobs left 'running'
    by a previous process as failed, then starts the worker thread."""

    def __init__(self, store: AnalysisJobStore, runner: Callable[[dict], None],
                 idle_seconds: float = 5.0, start_worker: bool = True):
        self.store = store
        interrupted = store.fail_interrupted()
        if interrupted:
            logger.warning("Marked %d interrupted job(s) as failed", interrupted)
        self.worker = AnalysisWorker(store, runner, idle_seconds=idle_seconds)
        self.start_worker = start_worker
        if start_worker:
            self.worker.start()

    def submit(self, job_id: str, user_id: str, video_path, request_id: str | None = None,
               shooting_hand: str | None = None):
        self.store.submit(job_id, user_id, video_path, request_id, shooting_hand)
        if self.start_worker:
            self.worker.notify()

    def submit_export(self, job_id: str) -> dict:
        status = self.store.submit_export(job_id)
        if self.start_worker:
            self.worker.notify()
        return status

    def submit_comparison(self, *args) -> dict:
        status = self.store.submit_comparison(*args)
        if self.start_worker:
            self.worker.notify()
        return status
