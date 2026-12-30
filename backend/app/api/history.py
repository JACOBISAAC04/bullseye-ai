"""Per-user analysis history (block B, 2026-12-16).

``GET /video/history`` lists the signed-in account's own analyses, newest
first, with a small summary read from saved job files (shot count, tips
status and tip count). It never re-runs a detector, lists only jobs owned by
the session user (``analysis_ownership``), and uses no new database.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends

from app.api.accounts import _require_user, _store
from app.auth_storage import AuthStorage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/video", tags=["History"])

SCHEMA_VERSION = "1.0"
HISTORY_LIMIT = 50
MAX_SUMMARY_BYTES = 5 * 1024 * 1024
TIPS_STATUSES = ("available", "not_enough_shots", "unavailable")


def _read_json(path: Path):
    try:
        if not path.is_file() or path.stat().st_size > MAX_SUMMARY_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.exception("Could not read history summary file %s", path)
        return None
    return data if isinstance(data, dict) else None


def summarize_job(job_dir: Path) -> dict:
    """Shot count and tips summary from a job folder's saved JSON."""
    metrics = _read_json(job_dir / "shooting_metrics.json")
    tips = _read_json(job_dir / "shot_tips.json")

    shot_count = None
    if metrics is not None:
        shots = metrics.get("shots")
        if isinstance(shots, list):
            shot_count = len(shots)

    tips_status = "unavailable"
    tip_count = None
    if tips is not None and tips.get("status") in TIPS_STATUSES:
        tips_status = tips["status"]
        count = tips.get("tip_count")
        if type(count) is int and count >= 0:
            tip_count = count
        elif tips_status == "available":
            tips_status = "unavailable"

    return {
        "results_available": metrics is not None,
        "shot_count": shot_count,
        "tips_status": tips_status,
        "tip_count": tip_count if tips_status == "available" else None,
    }


def build_history(rows: list[dict], analyzed_dir: Path, job_state) -> dict:
    """``job_state(job_id)`` returns the queue state or None (jobs analysed
    before the queue existed have no queue row)."""
    entries = []
    for row in rows:
        job_id = str(row["job_id"])
        summary = summarize_job(Path(analyzed_dir) / job_id)
        state = job_state(job_id)
        if state is None:
            state = "completed" if summary["results_available"] else "unknown"
        if state != "completed":
            summary.update(shot_count=None, tips_status="unavailable", tip_count=None)
        entries.append({
            "job_id": job_id,
            "created_at": row["created_at"],
            "player_id": row.get("player_id"),
            "player_name": row.get("player_name"),
            "state": state,
            **summary,
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "count": len(entries),
        "limit": HISTORY_LIMIT,
        "jobs": entries,
        "limitations": [
            "Lists the newest analyses of this account only.",
            "Shot counts and tips come from the saved results of each "
            "analysis; made/missed is not shown (experimental).",
        ],
    }


@router.get("/history")
def analysis_history(
    user=Depends(_require_user),
    store: AuthStorage = Depends(_store),
):
    from app.api import video as video_api

    queue = video_api._analysis_jobs().store

    def job_state(job_id: str):
        status = queue.status(job_id)
        return status["state"] if status else None

    rows = store.list_user_jobs(user["id"], limit=HISTORY_LIMIT)
    return build_history(rows, video_api.ANALYZED_DIR, job_state)
