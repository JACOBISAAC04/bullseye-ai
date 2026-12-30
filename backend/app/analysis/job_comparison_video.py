
"""Create release-aligned video from existing analyzed jobs."""

from pathlib import Path
from uuid import UUID, uuid4
import os

from app.analysis.side_by_side_review import (
    _read_metrics,
    _find_shot,
    _release_frame,
)
from app.analysis.synchronized_comparison_video import (
    _video_info,
    render_synchronized_comparison,
)
from app.coaching.coach_reference_comparison import (
    compare_coach_reference,
)


VIDEO_NAME = "shooting_analysis.mp4"


def create_job_comparison_video(
    analyzed_root,
    comparison_root,
    player_job_id,
    player_shot_number,
    reference_job_id,
    reference_shot_number,
    *,
    coach_approved=False,
    seconds_before=1.0,
    seconds_after=1.5,
):
    """Read two analyzed jobs and write a new comparison MP4.

    Existing analysis artifacts are never modified.
    """

    if coach_approved is not True:
        raise ValueError(
            "Explicit coach approval is required"
        )

    player_id = UUID(str(player_job_id))
    reference_id = UUID(str(reference_job_id))

    if player_id == reference_id:
        raise ValueError(
            "Player and reference jobs must differ"
        )

    for number in (
        player_shot_number,
        reference_shot_number,
    ):
        if (
            isinstance(number, bool)
            or not isinstance(number, int)
            or number < 1
        ):
            raise ValueError("Invalid shot number")

    root = Path(analyzed_root)
    player_dir = root / str(player_id)
    reference_dir = root / str(reference_id)

    player_metrics, player_shots = _read_metrics(
        player_dir
    )
    reference_metrics, reference_shots = _read_metrics(
        reference_dir
    )

    player_shot = _find_shot(
        player_shots, player_shot_number
    )
    reference_shot = _find_shot(
        reference_shots, reference_shot_number
    )

    player_release = _release_frame(player_shot)
    reference_release = _release_frame(reference_shot)

    comparison = compare_coach_reference(
        player_metrics,
        reference_metrics,
        reference_shot_number,
        reference_approved=True,
    )

    player_video = player_dir / VIDEO_NAME
    reference_video = reference_dir / VIDEO_NAME

    if not player_video.is_file():
        raise FileNotFoundError(
            "Player annotated video is missing"
        )

    if not reference_video.is_file():
        raise FileNotFoundError(
            "Reference annotated video is missing"
        )

    player_info = _video_info(player_video)
    reference_info = _video_info(reference_video)

    if player_release >= player_info["frames"]:
        raise ValueError(
            "Player release frame exceeds video length"
        )

    if reference_release >= reference_info["frames"]:
        raise ValueError(
            "Reference release frame exceeds video length"
        )

    output_dir = Path(comparison_root)

    if not output_dir.is_dir():
        raise FileNotFoundError(
            "Comparison output directory is missing"
        )

    if output_dir.resolve() == root.resolve():
        raise ValueError(
            "Comparison output must be separate from analyses"
        )

    # A unique filename avoids overwriting prior comparisons.
    output = output_dir / (
        "comparison_" + uuid4().hex + ".mp4"
    )

    render_result = render_synchronized_comparison(
        player_video,
        reference_video,
        player_release,
        reference_release,
        output,
        seconds_before=seconds_before,
        seconds_after=seconds_after,
    )

    return {
        "schema_version": "1.0",
        "player_job_id": str(player_id),
        "player_shot_number": player_shot_number,
        "reference_job_id": str(reference_id),
        "reference_shot_number": reference_shot_number,
        "coach_approval_confirmed": True,
        "video_path": str(output),
        "video_filename": output.name,
        "render": render_result,
        "comparison": comparison,
        "outcome": "unknown",
        "limitations": [
            "Release-frame alignment is based on persisted shot metrics",
            "2D camera viewpoints may differ",
            "No automatic made/missed classification",
            "No calibrated physical ball speed",
        ],
    }
