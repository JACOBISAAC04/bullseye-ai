"""Exclusive per-job output guard for local, single-host deployments.

The guard is intentionally not auto-recovered after a process crash.
Do not use this as a distributed lock across cloud instances.
"""

import os
import uuid
from contextlib import contextmanager
from pathlib import Path


class OutputAlreadyLocked(RuntimeError):
    pass


def _canonical_job_id(job_id):
    if not isinstance(job_id, str):
        raise ValueError("Invalid job ID")
    try:
        parsed = uuid.UUID(job_id)
    except (ValueError, AttributeError) as exc:
        raise ValueError("Invalid job ID") from exc
    if parsed.version != 4 or str(parsed) != job_id:
        raise ValueError("Expected canonical UUIDv4")
    return job_id


@contextmanager
def exclusive_video_output(root, job_id):
    """Allow one local writer per job; preserve crash-left guards."""
    job_id = _canonical_job_id(job_id)
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError("Output root must already exist")

    guard = root / (".bullseye-writing-" + job_id)
    try:
        guard.mkdir()
    except FileExistsError as exc:
        raise OutputAlreadyLocked(
            "Video output already locked; manual recovery required"
        ) from exc

    try:
        yield root / job_id
    finally:
        # Only the process that created this guard removes it.
        # A hard crash leaves it in place for manual investigation.
        guard.rmdir()