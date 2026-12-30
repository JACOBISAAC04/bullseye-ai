
"""Read-only, conservative side-by-side video review."""

from pathlib import Path
import json
import math

import cv2


def _safe_job_directory(root, job_id):
    from uuid import UUID

    identifier = str(UUID(str(job_id)))
    return Path(root) / identifier


def _read_metrics(directory):
    path = directory / "shooting_metrics.json"

    if not path.is_file():
        raise FileNotFoundError(
            "Shooting metrics not found"
        )

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError("Invalid shooting metrics")

    shots = payload.get("shots")

    if shots is None and isinstance(
        payload.get("metrics"), dict
    ):
        shots = payload["metrics"].get("shots")

    if not isinstance(shots, list):
        raise ValueError("No usable shot list")

    return payload, shots


def _find_shot(shots, shot_number):
    for shot in shots:
        if not isinstance(shot, dict):
            continue

        if shot.get("shot_number") == shot_number:
            return shot

    raise ValueError("Requested shot not found")


def _release_frame(shot):
    value = shot.get("release_frame")

    if isinstance(value, bool):
        raise ValueError("Invalid release frame")

    if not isinstance(value, int) or value < 0:
        raise ValueError("Release frame unavailable")

    return value


def _video_candidates(directory):
    """Find local MP4 artifacts without modifying them."""
    return sorted(
        path
        for path in directory.glob("*.mp4")
        if path.is_file()
    )


def _inspect_video(path):
    capture = cv2.VideoCapture(str(path))

    try:
        if not capture.isOpened():
            raise ValueError("Video cannot be opened")

        fps = float(
            capture.get(cv2.CAP_PROP_FPS)
        )

        count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        if (
            not math.isfinite(fps)
            or fps <= 0
            or count <= 0
            or width <= 0
            or height <= 0
        ):
            raise ValueError(
                "Video metadata is incomplete"
            )

        return {
            "fps": fps,
            "frame_count": count,
            "width": width,
            "height": height,
        }
    finally:
        capture.release()


def inspect_side_by_side_jobs(
    analyzed_root,
    player_job_id,
    reference_job_id,
    reference_shot_number,
    *,
    coach_approved=False,
):
    """Inspect existing jobs without writing any files."""

    if not coach_approved:
        raise ValueError(
            "Explicit coach approval required"
        )

    player_dir = _safe_job_directory(
        analyzed_root, player_job_id
    )

    reference_dir = _safe_job_directory(
        analyzed_root, reference_job_id
    )

    if player_dir == reference_dir:
        raise ValueError(
            "Player and reference jobs must differ"
        )

    player_metrics, player_shots = _read_metrics(
        player_dir
    )

    reference_metrics, reference_shots = _read_metrics(
        reference_dir
    )

    reference_shot = _find_shot(
        reference_shots,
        reference_shot_number,
    )

    reference_release = _release_frame(
        reference_shot
    )

    from app.coaching.coach_reference_comparison import (
        compare_coach_reference,
    )

    comparison = compare_coach_reference(
        player_metrics,
        reference_metrics,
        reference_shot_number,
        reference_approved=True,
    )

    player_videos = _video_candidates(player_dir)
    reference_videos = _video_candidates(reference_dir)

    return {
        "schema_version": "1.0",
        "preview_type": "read_only_2d_video_review",
        "coach_approval_confirmed": True,
        "player_job_id": str(player_job_id),
        "reference_job_id": str(reference_job_id),
        "reference_shot_number": reference_shot_number,
        "reference_release_frame": reference_release,
        "player_videos": [
            {
                "filename": path.name,
                "metadata": _inspect_video(path),
            }
            for path in player_videos
        ],
        "reference_videos": [
            {
                "filename": path.name,
                "metadata": _inspect_video(path),
            }
            for path in reference_videos
        ],
        "comparison": comparison,
        "limitations": [
            "No automatic made/missed classification",
            "Angles are 2D and camera-view dependent",
            "Video synchronization is not yet established",
            "Physical ball speed requires calibration",
        ],
    }


def render_release_preview(
    player_video,
    reference_video,
    player_frame,
    reference_frame,
    output_path,
):
    """Create a two-panel still preview from explicit frames."""

    import numpy as np

    def frame_at(path, index):
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
        ):
            raise ValueError("Invalid frame index")

        capture = cv2.VideoCapture(str(path))

        try:
            if not capture.isOpened():
                raise ValueError("Video cannot be opened")

            count = int(
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if index >= count:
                raise ValueError(
                    "Frame index outside video"
                )

            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                index,
            )

            ok, frame = capture.read()

            if not ok or frame is None:
                raise ValueError(
                    "Requested frame could not be read"
                )

            return frame
        finally:
            capture.release()

    player = frame_at(
        player_video, player_frame
    )

    reference = frame_at(
        reference_video, reference_frame
    )

    height = 540
    panel_width = 480

    def fit(frame):
        h, w = frame.shape[:2]

        scale = min(
            panel_width / w,
            height / h,
        )

        resized = cv2.resize(
            frame,
            (
                max(1, round(w * scale)),
                max(1, round(h * scale)),
            ),
        )

        canvas = np.zeros(
            (height, panel_width, 3),
            dtype=np.uint8,
        )

        y = (height - resized.shape[0]) // 2
        x = (panel_width - resized.shape[1]) // 2

        canvas[
            y:y + resized.shape[0],
            x:x + resized.shape[1],
        ] = resized

        return canvas

    output = np.concatenate(
        [fit(player), fit(reference)],
        axis=1,
    )

    cv2.putText(
        output,
        "PLAYER",
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        output,
        "COACH REFERENCE",
        (panel_width + 18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )

    destination = Path(output_path)

    if destination.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing file"
        )

    if not destination.parent.is_dir():
        raise FileNotFoundError(
            "Preview output directory missing"
        )

    if not cv2.imwrite(str(destination), output):
        raise OSError(
            "Failed to save preview"
        )

    return {
        "output_path": str(destination),
        "player_frame": player_frame,
        "reference_frame": reference_frame,
        "width": int(output.shape[1]),
        "height": int(output.shape[0]),
        "comparison_type": "two_explicit_video_frames",
    }
