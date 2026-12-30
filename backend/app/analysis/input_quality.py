"""Input-quality checks for uploaded shooting videos (fix 2, 2026-11-28).

Three checks, chosen from the M1 test-set diagnosis (DEVELOPMENT_STATUS.md,
"Test-set failure diagnosis"):

1. Format gate (before any detector): reject a short side below 360 px or a
   frame rate below 20 fps; warn below 720 px or 24 fps. The dev clips that
   work (video3, video8) are 768x432, so 720p is a recommendation only.
2. Rim pre-check (before pose): run the hoop detector on evenly spaced sample
   frames; WARN (never reject) when the rim is found in too few of them.
   Rejecting was tried first and dropped on 2026-11-28 (owner decision): on
   the owner's own clips (test08-test11) the hoop model scores the rim at
   0.02-0.44, the pre-check rejected all four, yet without it the pipeline
   found 5 of their 11 shots (ShotTracker copes with sparse rim detections).
   A video with no readable frame is still rejected.
3. Post-run warnings: low rim or ball coverage, or zero shots.

Rejections raise ``VideoQualityError``; its ``user_message`` is safe to show
to the uploader (it names no paths or internals). Thresholds are starting
values from 20 clips, not a validated measurement.
"""

from __future__ import annotations

import math

import cv2

SCHEMA_VERSION = "1.0"

MIN_SHORT_SIDE_PX = 360
WARN_SHORT_SIDE_PX = 720
MIN_FPS = 20.0
WARN_FPS = 24.0

RIM_SAMPLE_COUNT = 12
MIN_RIM_SAMPLE_FRACTION = 0.2

WARN_RIM_COVERAGE = 0.5
WARN_BALL_COVERAGE = 0.3

# Upload length limit for the deployed site (2026-12-02): CPU-only video3
# (20.9 s) took 219-344 s with 8 and 4 threads, so 30 s keeps one job to
# roughly 5-8 minutes. Uploads only; run_full_analysis is not limited.
DEFAULT_MAX_UPLOAD_SECONDS = 30.0

FILMING_GUIDE_HINT ="See 'How to film for Bullseye' on the upload page."

LIMITATIONS = [
    "Thresholds are starting values chosen from 20 evaluation clips; they are not a validated measurement.",
    "The rim pre-check samples frames; a rim visible only briefly can be missed.",
    "Passing these checks does not guarantee that shots will be detected.",
]


class VideoQualityError(ValueError):
    """The video cannot be analysed reliably; ``user_message`` is shown to the uploader."""

    def __init__(self, code: str, user_message: str):
        super().__init__(code)
        self.code = code
        self.user_message = user_message


def _finite_positive(value) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and value > 0
    )


def probe_video(video_path) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("could not open video")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    return {
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
    }


def check_video_format(probe: dict) -> list:
    """Return warnings; raise VideoQualityError for unusable video."""
    width = probe.get("width")
    height = probe.get("height")
    fps = probe.get("fps")
    if not (_finite_positive(width) and _finite_positive(height)):
        raise VideoQualityError(
            "unreadable_video",
            "The video's resolution could not be read. Try exporting it again as MP4.",
        )
    if not _finite_positive(fps):
        raise VideoQualityError(
            "unreadable_video",
            "The video's frame rate could not be read. Try exporting it again as MP4.",
        )
    short_side = min(width, height)
    if short_side < MIN_SHORT_SIDE_PX:
        raise VideoQualityError(
            "resolution_too_low",
            f"The video is {width}x{height}. Bullseye needs at least 360p "
            f"(720p or higher recommended). {FILMING_GUIDE_HINT}",
        )
    if fps < MIN_FPS:
        raise VideoQualityError(
            "frame_rate_too_low",
            f"The video has {fps:.1f} frames per second. Bullseye needs at least "
            f"20 (30 recommended). {FILMING_GUIDE_HINT}",
        )
    warnings = []
    if short_side < WARN_SHORT_SIDE_PX:
        warnings.append({
            "code": "low_resolution",
            "message": f"The video is {width}x{height}; 720p or higher gives more reliable detection.",
        })
    if fps < WARN_FPS:
        warnings.append({
            "code": "low_frame_rate",
            "message": f"The video has {fps:.1f} frames per second; 30 or more is recommended.",
        })
    return warnings


def max_upload_seconds_from_env(environ) -> float:
    """BULLSEYE_MAX_VIDEO_SECONDS (uploads only; eval runs are not limited)."""
    raw = environ.get("BULLSEYE_MAX_VIDEO_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_MAX_UPLOAD_SECONDS
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("BULLSEYE_MAX_VIDEO_SECONDS must be a number") from None
    if not math.isfinite(value) or not 1 <= value <= 600:
        raise ValueError("BULLSEYE_MAX_VIDEO_SECONDS must be between 1 and 600")
    return value


def check_upload_duration(probe: dict, max_seconds: float) -> float:
    """Return the duration in seconds; raise VideoQualityError when it is too
    long or cannot be read. Applied to uploads before analysis (deployment
    limit), not inside the pipeline."""
    fps = probe.get("fps")
    frame_count = probe.get("frame_count")
    if not (_finite_positive(fps) and type(frame_count) is int and frame_count > 0):
        raise VideoQualityError(
            "unreadable_video",
            "The video's length could not be read. Try exporting it again as MP4.",
        )
    duration = frame_count / fps
    if duration > max_seconds:
        raise VideoQualityError(
            "video_too_long",
            f"The video is {duration:.0f} seconds long. Bullseye accepts up to "
            f"{max_seconds:.0f} seconds; trim it to the shots you want analysed.",
        )
    return duration


def sample_frame_indices(frame_count: int, samples: int = RIM_SAMPLE_COUNT) -> list:
    """Evenly spaced 0-indexed frame indices (frame centres of equal bins)."""
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError("frame_count must be a positive int")
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive int")
    n = min(samples, frame_count)
    return sorted({int((i + 0.5) * frame_count / n) for i in range(n)})


def sample_rim_presence(video_path, detect_frame, samples: int = RIM_SAMPLE_COUNT) -> dict:
    """Run ``detect_frame(frame) -> dict | None`` on sampled frames."""
    probe = probe_video(video_path)
    indices = sample_frame_indices(probe["frame_count"], samples)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("could not open video")
    checked = 0
    found = 0
    try:
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                continue
            checked += 1
            if detect_frame(frame) is not None:
                found += 1
    finally:
        cap.release()
    return {
        "sampled_frames": checked,
        "rim_found_frames": found,
        "rim_fraction": (found / checked) if checked else 0.0,
    }


def check_rim_presence(rim_sample: dict) -> list:
    """Return warnings; raise VideoQualityError only when no frame was readable."""
    if rim_sample["sampled_frames"] == 0:
        raise VideoQualityError(
            "unreadable_video",
            "No frames could be read from the video. Try exporting it again as MP4.",
        )
    if rim_sample["rim_fraction"] < MIN_RIM_SAMPLE_FRACTION:
        return [{
            "code": "rim_hard_to_find",
            "message": "The rim was hard to find in this video, so some shots may not be "
                       "detected. Keep the whole hoop inside the frame, film from the side "
                       "in good light, and avoid a bright sky or window behind the hoop.",
        }]
    return []


def coverage_warnings(rim_frames: list, ball_detection_rate, shot_count: int) -> list:
    """Warnings after a completed run. ``rim_frames`` is the 0-indexed hoop list."""
    warnings = []
    if rim_frames:
        rim_coverage = sum(rim is not None for rim in rim_frames) / len(rim_frames)
        if rim_coverage < WARN_RIM_COVERAGE:
            warnings.append({
                "code": "low_rim_coverage",
                "message": f"The rim was found in only {rim_coverage:.0%} of frames; "
                           "shots while it was not found cannot be counted.",
            })
    if _finite_positive(ball_detection_rate) or ball_detection_rate == 0:
        if ball_detection_rate < WARN_BALL_COVERAGE:
            warnings.append({
                "code": "low_ball_coverage",
                "message": f"The ball was found in only {ball_detection_rate:.0%} of frames; "
                           "use an orange ball in good light, not too far from the camera.",
            })
    if type(shot_count) is int and shot_count == 0:
        warnings.append({
            "code": "no_shots",
            "message": f"No shots were detected. {FILMING_GUIDE_HINT}",
        })
    return warnings


def build_report(probe: dict, format_warnings: list, rim_sample: dict, run_warnings: list) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "video": dict(probe),
        "rim_precheck": dict(rim_sample),
        "thresholds": {
            "min_short_side_px": MIN_SHORT_SIDE_PX,
            "warn_short_side_px": WARN_SHORT_SIDE_PX,
            "min_fps": MIN_FPS,
            "warn_fps": WARN_FPS,
            "rim_sample_count": RIM_SAMPLE_COUNT,
            "min_rim_sample_fraction": MIN_RIM_SAMPLE_FRACTION,
            "warn_rim_coverage": WARN_RIM_COVERAGE,
            "warn_ball_coverage": WARN_BALL_COVERAGE,
        },
        "warnings": list(format_warnings) + list(run_warnings),
        "limitations": list(LIMITATIONS),
    }
