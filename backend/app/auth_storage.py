"""SQLite storage for Bullseye accounts, sessions and coach players."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

_HASHER = PasswordHasher()
_ROLES = {"player", "coach"}
_DUMMY_HASH: str | None = None


def _dummy_hash() -> str:
    """Hash of a random secret, verified for unknown emails so that login
    takes about as long whether or not the account exists (review R4)."""
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = _HASHER.hash(secrets.token_urlsafe(32))
    return _DUMMY_HASH


class AuthStorage:
    def __init__(self, database: str | Path):
        self.database = Path(database)

    def _connect(self):
        conn = sqlite3.connect(str(self.database), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def initialize(self):
        self.database.parent.mkdir(parents=True, exist_ok=True)

        with closing(self._connect()) as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('player', 'coach')),
                    created_at INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL
                        REFERENCES users(id) ON DELETE CASCADE,
                    expires_at INTEGER NOT NULL,
                    created_at INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_user
                    ON sessions(user_id);

                CREATE TABLE IF NOT EXISTS player_profiles (
                    id TEXT PRIMARY KEY,
                    coach_id TEXT NOT NULL
                        REFERENCES users(id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_profiles_coach
                    ON player_profiles(coach_id);

                CREATE TABLE IF NOT EXISTS analysis_ownership (
                    job_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL
                        REFERENCES users(id) ON DELETE CASCADE,
                    player_profile_id TEXT
                        REFERENCES player_profiles(id),
                    created_at INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_user
                    ON analysis_ownership(user_id);

                -- Human-verified shot outcomes, entered by the job's owner
                -- (made-missed, 2026-12-19). "unknown" is stored as no row.
                CREATE TABLE IF NOT EXISTS shot_outcome_labels (
                    job_id TEXT NOT NULL
                        REFERENCES analysis_ownership(job_id)
                        ON DELETE CASCADE,
                    shot_number INTEGER NOT NULL
                        CHECK (shot_number >= 1),
                    outcome TEXT NOT NULL
                        CHECK (outcome IN ('made', 'missed')),
                    reviewer_id TEXT NOT NULL
                        REFERENCES users(id) ON DELETE CASCADE,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (job_id, shot_number)
                );
                """
            )
            conn.commit()

    def register(self, email: str, password: str, role: str):
        email = email.strip().lower()

        if not email or len(email) > 254 or "@" not in email:
            raise ValueError("Invalid email")

        if role not in _ROLES:
            raise ValueError("Invalid account role")

        if not 12 <= len(password) <= 1024:
            raise ValueError("Password must be 12-1024 characters")

        user_id = str(uuid.uuid4())
        password_hash = _HASHER.hash(password)
        now = int(time.time())

        with closing(self._connect()) as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO users
                    (id, email, password_hash, role, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (user_id, email, password_hash, role, now),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError("Email already registered") from exc

        return {"id": user_id, "email": email, "role": role}

    def authenticate(self, email: str, password: str):
        email = email.strip().lower()

        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT id, email, role, password_hash
                FROM users WHERE email = ?
                """,
                (email,),
            ).fetchone()

        if row is None:
            try:
                _HASHER.verify(_dummy_hash(), password)
            except VerificationError:
                pass
            return None

        try:
            valid = _HASHER.verify(row["password_hash"], password)
        except VerificationError:
            return None

        if not valid:
            return None

        return {
            "id": row["id"],
            "email": row["email"],
            "role": row["role"],
        }

    def create_session(self, user_id: str, lifetime_seconds=604800):
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        now = int(time.time())

        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO sessions
                (token_hash, user_id, expires_at, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (token_hash, user_id, now + lifetime_seconds, now),
            )
            conn.commit()

        return token

    def get_session_user(self, token: str):
        if not token:
            return None

        token_hash = hashlib.sha256(token.encode()).hexdigest()

        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT u.id, u.email, u.role
                FROM sessions AS s
                JOIN users AS u ON u.id = s.user_id
                WHERE s.token_hash = ?
                  AND s.expires_at > ?
                """,
                (token_hash, int(time.time())),
            ).fetchone()

        return dict(row) if row else None

    def revoke_session(self, token: str):
        token_hash = hashlib.sha256(token.encode()).hexdigest()

        with closing(self._connect()) as conn:
            conn.execute(
                "DELETE FROM sessions WHERE token_hash = ?",
                (token_hash,),
            )
            conn.commit()

    def create_player(self, coach_id: str, name: str):
        name = name.strip()

        if not 1 <= len(name) <= 100:
            raise ValueError("Player name must be 1-100 characters")

        player_id = str(uuid.uuid4())
        now = int(time.time())

        with closing(self._connect()) as conn:
            coach = conn.execute(
                "SELECT role FROM users WHERE id = ?",
                (coach_id,),
            ).fetchone()

            if coach is None or coach["role"] != "coach":
                raise PermissionError("Coach account required")

            conn.execute(
                """
                INSERT INTO player_profiles
                (id, coach_id, name, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (player_id, coach_id, name, now),
            )
            conn.commit()

        return {"id": player_id, "name": name}

    def list_players(self, coach_id: str):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT p.id, p.name
                FROM player_profiles AS p
                JOIN users AS u ON u.id = p.coach_id
                WHERE p.coach_id = ? AND u.role = 'coach'
                ORDER BY p.created_at, p.id
                """,
                (coach_id,),
            ).fetchall()

        return [dict(row) for row in rows]

    def assign_job(self, job_id: str, user_id: str, player_id=None):
        with closing(self._connect()) as conn:
            user = conn.execute(
                "SELECT role FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()

            if user is None:
                raise PermissionError("Unknown account")

            if user["role"] == "coach":
                if player_id is None:
                    raise ValueError("Coach must select a player")

                profile = conn.execute(
                    """
                    SELECT id FROM player_profiles
                    WHERE id = ? AND coach_id = ?
                    """,
                    (player_id, user_id),
                ).fetchone()

                if profile is None:
                    raise PermissionError("Player does not belong to coach")

            elif player_id is not None:
                raise PermissionError("Player accounts cannot assign coach profiles")

            conn.execute(
                """
                INSERT INTO analysis_ownership
                (job_id, user_id, player_profile_id, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (job_id, user_id, player_id, int(time.time())),
            )
            conn.commit()

    def owns_job(self, user_id: str, job_id: str):
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT 1 FROM analysis_ownership
                WHERE user_id = ? AND job_id = ?
                """,
                (user_id, job_id),
            ).fetchone()

        return row is not None

    def set_shot_outcome(
        self, job_id: str, user_id: str, shot_number: int, outcome: str
    ):
        """Save the owner's verified outcome for one shot.

        ``outcome`` is ``made``, ``missed`` or ``unknown``; ``unknown``
        removes the label. Only the account that owns the job may label it.
        """
        if type(shot_number) is not int or shot_number < 1:
            raise ValueError("invalid shot number")
        if outcome not in ("made", "missed", "unknown"):
            raise ValueError("invalid shot outcome")

        with closing(self._connect()) as conn:
            owner = conn.execute(
                """
                SELECT 1 FROM analysis_ownership
                WHERE user_id = ? AND job_id = ?
                """,
                (user_id, job_id),
            ).fetchone()

            if owner is None:
                raise PermissionError("Only the job owner can label shots")

            if outcome == "unknown":
                conn.execute(
                    """
                    DELETE FROM shot_outcome_labels
                    WHERE job_id = ? AND shot_number = ?
                    """,
                    (job_id, shot_number),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO shot_outcome_labels
                    (job_id, shot_number, outcome, reviewer_id, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (job_id, shot_number) DO UPDATE SET
                        outcome = excluded.outcome,
                        reviewer_id = excluded.reviewer_id,
                        updated_at = excluded.updated_at
                    """,
                    (job_id, shot_number, outcome, user_id, int(time.time())),
                )
            conn.commit()

    def list_shot_outcomes(self, job_id: str):
        """Verified labels of a job, keyed by shot number."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT shot_number, outcome, reviewer_id, updated_at
                FROM shot_outcome_labels
                WHERE job_id = ?
                ORDER BY shot_number
                """,
                (job_id,),
            ).fetchall()

        return {row["shot_number"]: dict(row) for row in rows}

    def list_user_jobs(self, user_id: str, limit: int = 50):
        """The account's own analyses, newest first, with the player
        profile name for coach uploads."""
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValueError("limit must be an integer from 1 to 200")
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT j.job_id, j.created_at,
                       j.player_profile_id AS player_id,
                       p.name AS player_name
                FROM analysis_ownership AS j
                LEFT JOIN player_profiles AS p
                  ON p.id = j.player_profile_id
                WHERE j.user_id = ?
                ORDER BY j.created_at DESC, j.job_id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()

        return [dict(row) for row in rows]

    def list_player_jobs(self, coach_id: str, player_id: str):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT j.job_id, j.created_at
                FROM analysis_ownership AS j
                JOIN player_profiles AS p
                  ON p.id = j.player_profile_id
                WHERE j.user_id = ?
                  AND p.coach_id = ?
                  AND p.id = ?
                ORDER BY j.created_at DESC, j.job_id DESC
                """,
                (coach_id, coach_id, player_id),
            ).fetchall()

        return [dict(row) for row in rows]