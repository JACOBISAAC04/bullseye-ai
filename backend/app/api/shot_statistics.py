"""Conservative shot statistics, made/missed only from human review.

``GET /api/jobs/{job_id}/shot-statistics`` returns the totals for an analysed
video. A shot counts as made or missed only when the job's owner has labelled
it with ``PUT /api/jobs/{job_id}/shots/{shot_number}/outcome`` (D3: the
detector itself still returns "unknown"). Both routes sit behind the result
ownership guard (``result_access.py``), which also checks CSRF on the PUT.
"""

import json
import logging
import uuid
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Path as PathParam
from pydantic import BaseModel, ConfigDict

from app.analysis.verified_shot_statistics import summarize_verified_shots
from app.api.accounts import _require_user, _store, can_label_outcomes
from app.auth_storage import AuthStorage


logger = logging.getLogger(__name__)

router = APIRouter()
ANALYZED_ROOT = Path(__file__).resolve().parents[2] / "data" / "analyzed"
MAX_SHOT_NUMBER = 10_000


class OutcomeLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["made", "missed", "unknown"]


def _canonical_job_id(job_id: str) -> str:
    try:
        canonical_id = str(uuid.UUID(job_id))
    except (ValueError, AttributeError):
        raise HTTPException(status_code=422, detail="Invalid job ID")

    if canonical_id != job_id:
        raise HTTPException(status_code=422, detail="Noncanonical job ID")

    return canonical_id


def _load_shots(job_id: str) -> list:
    """Shot records from the saved report, validated: ``[{shot_number,
    start_frame, end_frame}]`` (frames are ``None`` when not valid)."""
    report_path = ANALYZED_ROOT / job_id / "shooting_metrics.json"

    if not report_path.is_file():
        raise HTTPException(status_code=404, detail="Analysis report not found")

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(status_code=500, detail="Invalid analysis report")

    if not isinstance(report, dict):
        raise HTTPException(status_code=500, detail="Invalid analysis report")

    shots = report.get("shots")
    count = report.get("shot_count")

    if (
        not isinstance(shots, list)
        or type(count) is not int
        or count != len(shots)
    ):
        raise HTTPException(status_code=500, detail="Invalid shot report")

    records = []

    for index, shot in enumerate(shots, 1):
        if not isinstance(shot, dict):
            raise HTTPException(status_code=500, detail="Invalid shot entry")

        number = shot.get("shot_number", index)

        if type(number) is not int or number < 1:
            raise HTTPException(status_code=500, detail="Invalid shot number")

        start = shot.get("start_frame")
        end = shot.get("end_frame")
        frames_valid = (
            type(start) is int and type(end) is int and 1 <= start <= end
        )

        records.append({
            "shot_number": number,
            "start_frame": start if frames_valid else None,
            "end_frame": end if frames_valid else None,
        })

    return records


def _statistics(job_id: str, store: AuthStorage) -> dict:
    shots = _load_shots(job_id)
    labels = store.list_shot_outcomes(job_id)

    entries = []
    for shot in shots:
        entry = {"shot_number": shot["shot_number"]}
        label = labels.get(shot["shot_number"])

        # A label counts only for a shot with valid evidence frames; labels
        # for shot numbers no longer in the report are ignored.
        if label is not None and shot["start_frame"] is not None:
            entry["outcome"] = label["outcome"]
            entry["verification"] = {
                "status": "verified",
                "source": "human_review",
                "reviewer": label["reviewer_id"],
                "evidence_start_frame": shot["start_frame"],
                "evidence_end_frame": shot["end_frame"],
            }
        entries.append(entry)

    try:
        summary = summarize_verified_shots(entries)
    except ValueError:
        raise HTTPException(status_code=500, detail="Invalid shot numbering")

    return {
        "job_id": job_id,
        **summary,
        "outcome_policy": "human_review_only",
        "verification_available": True,
    }


@router.get("/api/jobs/{job_id}/shot-statistics")
def get_shot_statistics(job_id: str, store: AuthStorage = Depends(_store)):
    return _statistics(_canonical_job_id(job_id), store)


@router.put("/api/jobs/{job_id}/shots/{shot_number}/outcome")
def set_shot_outcome(
    job_id: str,
    label: OutcomeLabel,
    shot_number: int = PathParam(ge=1, le=MAX_SHOT_NUMBER),
    user=Depends(_require_user),
    store: AuthStorage = Depends(_store),
):
    """Save the owner's made/missed label for one shot ("unknown" clears it).

    The ownership guard has already checked the session, ownership and CSRF;
    the store checks ownership again before writing. Only accounts listed in
    BULLSEYE_OUTCOME_LABELLERS may label (owner/admin labelling, 2026-12-21).
    """
    if not can_label_outcomes(user):
        raise HTTPException(
            status_code=403, detail="Outcome labelling is not enabled for this account"
        )

    canonical_id = _canonical_job_id(job_id)
    shot = next(
        (s for s in _load_shots(canonical_id) if s["shot_number"] == shot_number),
        None,
    )

    if shot is None:
        raise HTTPException(status_code=404, detail="Shot not found")

    if shot["start_frame"] is None and label.outcome != "unknown":
        raise HTTPException(
            status_code=422, detail="Shot has no evidence frames to verify"
        )

    try:
        store.set_shot_outcome(
            canonical_id, user["id"], shot_number, label.outcome
        )
    except PermissionError:
        raise HTTPException(status_code=404, detail="Analysis not found")
    except Exception:
        logger.exception("Could not save shot outcome for job %s", canonical_id)
        raise HTTPException(status_code=500, detail="Could not save outcome")

    return _statistics(canonical_id, store)
