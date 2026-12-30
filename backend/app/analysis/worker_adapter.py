"""Isolated foundation for future Bullseye analysis workers."""

from pathlib import Path
from uuid import UUID


def validate_worker_inputs(video_path: str | Path, job_id: str) -> tuple[Path, str]:
    """Validate worker inputs without starting video analysis."""
    path = Path(video_path)

    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")

    if path.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise ValueError("Unsupported video extension")

    if not isinstance(job_id, str):
        raise ValueError("job_id must be a UUID string")

    try:
        parsed_id = UUID(job_id)
    except (ValueError, AttributeError) as exc:
        raise ValueError("job_id must be a valid UUID") from exc

    if parsed_id.version != 4:
        raise ValueError("job_id must be a UUIDv4")

    return path, str(parsed_id)


def execute_worker_analysis(
    video_path: str | Path,
    job_id: str,
    analysis_function=None,
):
    """Validate inputs, then execute the selected analysis function.

    Passing analysis_function allows tests to avoid real inference.
    """
    path, normalized_id = validate_worker_inputs(video_path, job_id)

    if analysis_function is None:
        from app.api.video import run_full_analysis
        analysis_function = run_full_analysis

    return analysis_function(path, normalized_id)