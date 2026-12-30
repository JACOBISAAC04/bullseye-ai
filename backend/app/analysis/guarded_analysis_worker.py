"""Opt-in guarded analysis adapter; never starts a worker automatically.

Designed for a trusted caller with a validated payload. No public
endpoint or live background inference is enabled by this module.
"""

from pathlib import Path

from app.analysis.worker_adapter import (
    execute_worker_analysis,
    validate_worker_inputs,
)
from app.analysis.video_output_guard import exclusive_video_output


def make_guarded_analysis_worker(
    output_root,
    *,
    analysis_function,
    allowed_video_root=None,
):
    """Return a synchronous callback compatible with process_one_leased.

    analysis_function must be supplied explicitly. The output root
    must exist. Existing output directories are never overwritten.
    """
    if not callable(analysis_function):
        raise TypeError("An explicit trusted analysis function is required")

    output_root = Path(output_root).resolve(strict=True)
    if not output_root.is_dir():
        raise ValueError("Output root must be a directory")

    if allowed_video_root is not None:
        allowed_video_root = Path(allowed_video_root).resolve(strict=True)
        if not allowed_video_root.is_dir():
            raise ValueError("Video root must be a directory")

    def worker(payload):
        if not isinstance(payload, dict):
            raise ValueError("Worker payload must be a dictionary")
        if set(payload) != {"video_path", "job_id"}:
            raise ValueError("Unexpected worker payload fields")

        video_path, job_id = validate_worker_inputs(
            payload["video_path"],
            payload["job_id"],
        )

        # Enforce canonical UUIDv4 and avoid path aliases.
        if job_id != payload["job_id"]:
            raise ValueError("Job ID must be canonical")

        video_path = video_path.resolve(strict=True)

        if allowed_video_root is not None:
            if not video_path.is_relative_to(allowed_video_root):
                raise ValueError("Video outside allowed upload directory")

        with exclusive_video_output(output_root, job_id) as output_dir:
            if output_dir.exists() or output_dir.is_symlink():
                raise FileExistsError("Existing analysis output is protected")

            result = execute_worker_analysis(
                video_path,
                job_id,
                analysis_function=analysis_function,
            )

            if not isinstance(result, dict):
                raise ValueError("Analysis must return a dictionary")

            return result

    return worker