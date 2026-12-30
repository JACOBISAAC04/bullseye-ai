"""Opt-in identity-bound leased queue.

Queue-generated job IDs are authoritative. The user payload cannot
choose an analysis output identity.
"""

from app.analysis.leased_job_queue import LeasedJobQueue


class IdentityBoundLeasedJobQueue(LeasedJobQueue):
    def enqueue(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a dictionary")
        if "job_id" in payload:
            raise ValueError("Job ID is assigned by the queue")
        if "video_path" not in payload:
            raise ValueError("Missing video path")
        if set(payload) != {"video_path"}:
            raise ValueError("Unexpected payload fields")
        if not isinstance(payload["video_path"], str):
            raise ValueError("Video path must be a string")
        if not payload["video_path"].strip():
            raise ValueError("Video path must not be empty")
        return super().enqueue(dict(payload))

    def claim_next(self, lease_seconds=300):
        job = super().claim_next(lease_seconds=lease_seconds)
        if job is None:
            return None

        payload = job["payload"]
        if (
            not isinstance(payload, dict)
            or set(payload) != {"video_path"}
            or not isinstance(payload["video_path"], str)
            or not payload["video_path"].strip()
        ):
            # Fail closed. Existing worker records this as a failed
            # job if the validation is performed in its callback.
            # Never silently accept a caller-selected job ID.
            job["payload"] = {
                "_invalid_identity_payload": True,
                "job_id": job["job_id"],
            }
            return job

        job["payload"] = {
            "video_path": payload["video_path"],
            "job_id": job["job_id"],
        }
        return job


def make_identity_bound_worker(analysis_callback):
    """Wrap a trusted callback; reject malformed claimed payloads."""
    if not callable(analysis_callback):
        raise TypeError("Trusted analysis callback required")

    def worker(payload):
        if not isinstance(payload, dict):
            raise ValueError("Invalid claimed payload")
        if set(payload) != {"video_path", "job_id"}:
            raise ValueError("Invalid claimed payload fields")

        from app.analysis.isolated_subprocess_probe import (
            canonical_job_id,
        )

        canonical_job_id(payload["job_id"])
        if not isinstance(payload["video_path"], str):
            raise ValueError("Invalid video path")
        if not payload["video_path"].strip():
            raise ValueError("Invalid video path")

        return analysis_callback(dict(payload))

    return worker