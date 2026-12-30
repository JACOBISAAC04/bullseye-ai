"""Normalize rotation-tagged video inputs for Bullseye analysis."""

from pathlib import Path
import hashlib
import logging
import subprocess

import cv2
import imageio_ffmpeg

from app.analysis.input_quality import VideoQualityError

logger = logging.getLogger(__name__)

# Shown to the uploader when the video itself cannot be turned upright
# exactly. Internal failures (missing folder, refusing to overwrite, upload
# changed) stay generic errors.
ORIENTATION_REJECTION_MESSAGE = (
    "This video's orientation could not be corrected without changing its "
    "frames. Please record or export the video upright (no rotation) and "
    "upload it again."
)
UNSUPPORTED_ROTATION_MESSAGE = (
    "This video is rotated at an unsupported angle. Please record or export "
    "the video upright and upload it again."
)


def _reject(code, detail, user_message=ORIENTATION_REJECTION_MESSAGE):
    """Log ``detail`` for operators and return a user-facing rejection."""
    logger.warning("Orientation normalisation rejected video (%s): %s", code, detail)
    return VideoQualityError(code, user_message)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _properties(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")

        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)

        return {
            "rotation": cap.get(cv2.CAP_PROP_ORIENTATION_META),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        }
    finally:
        cap.release()


def _run_ffmpeg(args):
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise _reject(
            "orientation_failed",
            "Video normalization failed: " + result.stderr[-2000:],
        )


# OpenCV rotation metadata (degrees clockwise to display upright) -> ffmpeg filter.
ROTATION_FILTERS = {
    90: "transpose=clock",
    180: "transpose=clock,transpose=clock",
    270: "transpose=cclock",
}


def normalize_analysis_video(video_path, output_dir):
    """Return an upright video path without modifying the upload.

    Normalizes metadata rotations of 90, 180 and 270 degrees (clockwise to
    display) so every analysis stage reads upright frames. The output keeps
    the exact frame count and fps, so 1-based frame numbers are unchanged,
    and carries no rotation metadata, so the renderer does not rotate again.
    Rotation-free inputs retain their original path and pixels. Other
    nonzero rotations fail closed. Partial files are removed on failure.

    Failures caused by the video itself (unsupported rotation, ffmpeg
    failure, changed frame count, fps or size) raise ``VideoQualityError``
    so the uploader sees a clear rejection instead of a generic failure.
    """
    source = Path(video_path)
    output_dir = Path(output_dir)

    if not source.is_file():
        raise FileNotFoundError(source)

    original = _properties(source)
    rotation = original["rotation"]

    if abs(rotation) <= 0.5:
        return source

    quarter = int(round(rotation)) % 360
    if abs(rotation - round(rotation)) > 0.5 or quarter not in ROTATION_FILTERS:
        raise _reject(
            "unsupported_rotation",
            f"Unsupported video rotation: {rotation} degrees",
            UNSUPPORTED_ROTATION_MESSAGE,
        )

    if not output_dir.is_dir():
        raise RuntimeError(
            f"Analysis output directory missing: {output_dir}"
        )

    target = output_dir / "orientation_normalized.mp4"
    stage1 = output_dir / "orientation_stage1.partial.mp4"
    stage2 = output_dir / "orientation_stage2.partial.mp4"

    for path in (target, stage1, stage2):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing file: {path}"
            )

    original_hash = _sha256(source)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    try:
        _run_ffmpeg([
            ffmpeg,
            "-hide_banner", "-loglevel", "error",
            "-nostdin",
            "-noautorotate",
            "-i", str(source),
            "-map", "0:v:0",
            "-map", "0:a?",
            # Keep every source frame with its own timestamp. Without this
            # some ffmpeg builds (7.0.2 in the Linux wheel) force constant
            # frame rate for MP4 and duplicate or drop frames on phone video
            # with uneven timing, which the exact frame-count check rejects.
            "-fps_mode", "passthrough",
            "-vf", ROTATION_FILTERS[quarter],
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-map_metadata", "-1",
            "-movflags", "+faststart",
            "-n", str(stage1),
        ])

        if not stage1.is_file() or stage1.stat().st_size == 0:
            raise _reject("orientation_failed", "First normalization stage failed")

        _run_ffmpeg([
            ffmpeg,
            "-hide_banner", "-loglevel", "error",
            "-nostdin",
            "-display_rotation", "0",
            "-i", str(stage1),
            "-map", "0:v:0",
            "-map", "0:a?",
            "-c", "copy",
            "-map_metadata", "-1",
            "-movflags", "+faststart",
            "-n", str(stage2),
        ])

        if not stage2.is_file() or stage2.stat().st_size == 0:
            raise _reject("orientation_failed", "Metadata correction failed")

        corrected = _properties(stage2)

        if abs(corrected["rotation"]) > 0.5:
            raise _reject("orientation_failed", "Corrected video retains rotation metadata")

        expected_size = (
            (original["height"], original["width"])
            if quarter in (90, 270)
            else (original["width"], original["height"])
        )
        if (corrected["width"], corrected["height"]) != expected_size:
            raise _reject("orientation_failed", "Corrected video dimensions are wrong")

        # Exact: a one-frame change would shift every 1-based frame number.
        if corrected["frames"] != original["frames"]:
            raise _reject(
                "orientation_failed",
                "Video frame count changed: "
                f"{original['frames']} -> {corrected['frames']}",
            )

        if abs(corrected["fps"] - original["fps"]) > 0.05:
            raise _reject("orientation_failed", "Video FPS changed")

        if _sha256(source) != original_hash:
            raise RuntimeError("Original uploaded video changed")

        stage2.rename(target)
    finally:
        stage1.unlink(missing_ok=True)
        stage2.unlink(missing_ok=True)

    print(
        f"VIDEO ORIENTATION NORMALIZED ({quarter} deg): "
        f"{original['width']}x{original['height']} -> "
        f"{corrected['width']}x{corrected['height']}",
        flush=True,
    )

    return target
