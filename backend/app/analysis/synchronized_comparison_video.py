
"""Release-aligned, descriptive two-video comparison renderer."""

from pathlib import Path
import json
import math

import cv2
import numpy as np


def _video_info(path):
    capture = cv2.VideoCapture(str(path))

    try:
        if not capture.isOpened():
            raise ValueError("Cannot open source video")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if (
            not math.isfinite(fps)
            or fps <= 0
            or count <= 0
            or width <= 0
            or height <= 0
        ):
            raise ValueError("Invalid source video metadata")

        return {
            "fps": fps,
            "frames": count,
            "width": width,
            "height": height,
        }
    finally:
        capture.release()


def _main_part(path, info):
    """(frame count, video rectangle) of an analysed video's main part.

    Since video-v2 the file also holds a chart panel and slow-motion replays;
    ``overlay_data.json`` next to it says where they are. Older files have
    neither: the whole frame and every frame are used.
    """
    whole = (info["frames"], None)
    try:
        layout = json.loads(
            (Path(path).parent / "overlay_data.json").read_text(encoding="utf-8")
        )["layout"]
        frames, rect = layout["main_frames"], layout["video_rect"]
        size = layout["size"]
    except (OSError, ValueError, KeyError, TypeError):
        return whole
    if (
        type(frames) is not int
        or not 1 <= frames <= info["frames"]
        or not isinstance(rect, list)
        or len(rect) != 4
        or any(type(value) is not int or value < 0 for value in rect)
        or size != [info["width"], info["height"]]
        or not (0 < rect[2] <= info["width"] - rect[0])
        or not (0 < rect[3] <= info["height"] - rect[1])
    ):
        return whole
    return frames, rect


def _frame_at(capture, index):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()

    if not ok or frame is None:
        raise ValueError(
            "Unable to read requested source frame"
        )

    return frame


def _fit(frame, width, height):
    canvas = np.zeros(
        (height, width, 3),
        dtype=np.uint8,
    )

    h, w = frame.shape[:2]

    scale = min(width / w, height / h)

    resized = cv2.resize(
        frame,
        (
            max(1, round(w * scale)),
            max(1, round(h * scale)),
        ),
    )

    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2

    canvas[
        y:y + resized.shape[0],
        x:x + resized.shape[1],
    ] = resized

    return canvas


def _source_index(release_frame, source_fps, relative_time):
    return int(
        round(
            release_frame
            + relative_time * source_fps
        )
    )


def render_synchronized_comparison(
    player_video,
    reference_video,
    player_release_frame,
    reference_release_frame,
    output_path,
    *,
    seconds_before=1.0,
    seconds_after=1.5,
    output_fps=20.0,
    panel_width=480,
    panel_height=540,
):
    """Render independently timed videos around release.

    Each panel uses its own source FPS and release frame.
    No 3D reconstruction, outcome detection, or speed inference.
    """

    player_video = Path(player_video)
    reference_video = Path(reference_video)
    destination = Path(output_path)

    if destination.exists():
        raise FileExistsError(
            "Refusing to overwrite an existing file"
        )

    if not destination.parent.is_dir():
        raise FileNotFoundError(
            "Output directory does not exist"
        )

    for frame in (
        player_release_frame,
        reference_release_frame,
    ):
        if (
            isinstance(frame, bool)
            or not isinstance(frame, int)
            or frame < 0
        ):
            raise ValueError("Invalid release frame")

    for value in (
        seconds_before,
        seconds_after,
        output_fps,
    ):
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                "Invalid duration or output FPS"
            )

    for value in (panel_width, panel_height):
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 64
            or value % 2
        ):
            raise ValueError(
                "Panel dimensions must be even and >= 64"
            )

    player_info = _video_info(player_video)
    reference_info = _video_info(reference_video)

    player_info["frames"], player_info["rect"] = _main_part(player_video, player_info)
    reference_info["frames"], reference_info["rect"] = _main_part(reference_video, reference_info)

    if player_release_frame >= player_info["frames"]:
        raise ValueError(
            "Player release frame outside video"
        )

    if reference_release_frame >= reference_info["frames"]:
        raise ValueError(
            "Reference release frame outside video"
        )

    total_frames = (
        int(round(
            (seconds_before + seconds_after)
            * output_fps
        )) + 1
    )

    if total_frames > 1800:
        raise ValueError(
            "Comparison duration exceeds safety limit"
        )

    player_capture = cv2.VideoCapture(
        str(player_video)
    )

    reference_capture = cv2.VideoCapture(
        str(reference_video)
    )

    writer = None

    try:
        writer = cv2.VideoWriter(
            str(destination),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(output_fps),
            (panel_width * 2, panel_height),
        )

        if not writer.isOpened():
            raise OSError(
                "Cannot initialize comparison writer"
            )

        for index in range(total_frames):
            relative_time = (
                index / output_fps
                - seconds_before
            )

            player_index = _source_index(
                player_release_frame,
                player_info["fps"],
                relative_time,
            )

            reference_index = _source_index(
                reference_release_frame,
                reference_info["fps"],
                relative_time,
            )

            panels = []

            for capture, frame_index, info in (
                (
                    player_capture,
                    player_index,
                    player_info,
                ),
                (
                    reference_capture,
                    reference_index,
                    reference_info,
                ),
            ):
                if not (
                    0 <= frame_index < info["frames"]
                ):
                    panel = np.zeros(
                        (
                            panel_height,
                            panel_width,
                            3,
                        ),
                        dtype=np.uint8,
                    )
                else:
                    frame = _frame_at(
                        capture, frame_index
                    )
                    if info["rect"] is not None:
                        x, y, w, h = info["rect"]
                        frame = frame[y:y + h, x:x + w]

                    panel = _fit(
                        frame,
                        panel_width,
                        panel_height,
                    )

                panels.append(panel)

            output = np.concatenate(
                panels,
                axis=1,
            )

            cv2.putText(
                output,
                "PLAYER",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                output,
                "COACH REFERENCE",
                (panel_width + 16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )

            label = (
                f"Relative to release: "
                f"{relative_time:+.2f}s"
            )

            cv2.putText(
                output,
                label,
                (16, panel_height - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
            )

            if abs(relative_time) <= (
                0.5 / output_fps
            ):
                cv2.putText(
                    output,
                    "RELEASE",
                    (
                        panel_width - 120,
                        32,
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            writer.write(output)

    except BaseException:
        if writer is not None:
            writer.release()

        if destination.exists():
            destination.unlink()

        raise

    finally:
        player_capture.release()
        reference_capture.release()

        if writer is not None:
            writer.release()

    if not destination.is_file():
        raise OSError(
            "Comparison video was not created"
        )

    return {
        "output_path": str(destination),
        "output_fps": output_fps,
        "output_frames": total_frames,
        "player_release_frame": player_release_frame,
        "reference_release_frame": reference_release_frame,
        "player_source_fps": player_info["fps"],
        "reference_source_fps": reference_info["fps"],
        "alignment": "independent_release_frame",
        "outcome": "unknown",
        "limitations": [
            "2D video comparison only",
            "No automatic make/miss validation",
            "No calibrated physical ball speed",
            "Source frames outside the available window are blank",
        ],
    }
