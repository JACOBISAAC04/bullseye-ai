"""Protected, read-only background-job status API.

This router is not registered in the production application yet.
A shared bearer token is an interim safeguard, not user-level auth.
"""

import hmac
import os
import uuid
from pathlib import Path

from fastapi import APIRouter, Header, HTTPException

from app.analysis.leased_job_queue import LeasedJobQueue


router = APIRouter()


def _authorize(authorization):
    configured = os.environ.get("BULLSEYE_JOB_STATUS_TOKEN", "")

    # Fail closed if not explicitly configured.
    if not configured or len(configured) < 32:
        raise HTTPException(
            status_code=503,
            detail="Job status authentication is not configured",
        )

    prefix = "Bearer "
    if not authorization or not authorization.startswith(prefix):
        raise HTTPException(status_code=401, detail="Unauthorized")

    supplied = authorization[len(prefix):]

    if not hmac.compare_digest(supplied, configured):
        raise HTTPException(status_code=401, detail="Unauthorized")


def _database_path():
    configured = os.environ.get("BULLSEYE_LEASED_JOB_DB")
    if not configured:
        raise HTTPException(
            status_code=503,
            detail="Job status database is not configured",
        )

    path = Path(configured).expanduser()

    # Status reads must not create a new database.
    if not path.is_file():
        raise HTTPException(status_code=503, detail="Job database unavailable")

    return path


@router.get("/api/background-jobs/{job_id}/status")
def get_background_job_status(
    job_id: str,
    authorization: str | None = Header(default=None),
):
    _authorize(authorization)

    try:
        canonical = str(uuid.UUID(job_id))
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(status_code=422, detail="Invalid job ID")

    if canonical != job_id:
        raise HTTPException(status_code=422, detail="Invalid job ID")

    queue = LeasedJobQueue(_database_path())
    record = queue.get(canonical)

    if record is None:
        raise HTTPException(status_code=404, detail="Job not found")

    # Deliberately omit payload, result, error details,
    # owner_token, and lease_until.
    return {
        "job_id": record["job_id"],
        "status": record["state"],
        "attempts": record["attempts"],
    }