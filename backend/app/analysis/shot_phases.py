"""Per-shot set point and follow-through detection (B3).

Replaces "set = start_frame" and "follow-through = end_frame" with frames
found from observed evidence around each shot's release:

* set_frame: the frame of maximum shooting-elbow flexion (smallest visible
  elbow angle) with the shooting wrist visible and above the shoulder, in
  the window [max(start, release - 0.7 s), release - 1]. Ties go to the frame
  closest to release (the end of the pause). At least 3 usable pose frames
  are required, otherwise set_frame is None.
* follow_through_frame: the onset of full extension, i.e. the first frame in
  (release, release + 0.5 s] whose shooting-elbow angle is within
  FOLLOW_THROUGH_PLATEAU_DEGREES (5 degrees) of the window's maximum. The
  arm usually holds full extension for several frames, so the raw maximum
  lands at a noise-driven point inside that hold. N = 5 was fixed before
  measuring it. At least 2 usable pose frames are required.
  NOT VALIDATED: the M1 follow-through labels are unverified Claude drafts.
* ball_pause_frame (comparison only, never used as set_frame): the last
  frame before release where the observed ball (never an interpolated
  point) rises by less than 0.15 ball diameters per frame.

All thresholds were fixed before measuring them on the M1 dev clips.
Frame numbers are 1-based; pose_frames[i] is frame i + 1.
"""

from __future__ import annotations

import math
from typing import Any

SCHEMA_VERSION = "1.1"  # 1.1: follow-through = onset of the extension plateau
SET_WINDOW_SECONDS = 0.7
FOLLOW_THROUGH_WINDOW_SECONDS = 0.5
MIN_SET_POSE_FRAMES = 3
MIN_FOLLOW_THROUGH_POSE_FRAMES = 2
FOLLOW_THROUGH_PLATEAU_DEGREES = 5.0
MIN_WRIST_VISIBILITY = 0.5
BALL_PAUSE_DIAMETERS_PER_FRAME = 0.15
LIMITATIONS = [
    "2D image angles: elbow flexion depends on camera angle; a view along the arm hides flexion.",
    "Set point = maximum elbow flexion before release; it is not validated beyond the M1 dev clips.",
    "follow_through_frame is not validated: the M1 follow-through labels are unverified Claude drafts.",
    "ball_pause_frame is a comparison signal only and is never used as set_frame.",
]


def _finite(value: Any) -> float | None:
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def _pose(pose_frames: list, frame: int) -> dict | None:
    if 1 <= frame <= len(pose_frames):
        pose = pose_frames[frame - 1]
        if isinstance(pose, dict) and pose.get("pose_detected"):
            return pose
    return None


def _elbow_angle(pose: dict, arm: str) -> float | None:
    return _finite(pose.get(f"{arm}_elbow_angle"))


def _wrist_above_shoulder(pose: dict, arm: str) -> bool:
    wrist, shoulder = pose.get(f"{arm}_wrist"), pose.get(f"{arm}_shoulder")
    if not isinstance(wrist, dict) or not isinstance(shoulder, dict):
        return False
    visibility = _finite(wrist.get("visibility"))
    wrist_y, shoulder_y = _finite(wrist.get("y")), _finite(shoulder.get("y"))
    if visibility is None or visibility < MIN_WRIST_VISIBILITY or wrist_y is None or shoulder_y is None:
        return False
    return wrist_y < shoulder_y  # image y grows downwards


def _observed_ball(ball_frames: list, frame: int) -> dict | None:
    if not (1 <= frame <= len(ball_frames)):
        return None
    record = ball_frames[frame - 1]
    ball = record.get("ball") if isinstance(record, dict) else None
    if not isinstance(ball, dict) or ball.get("interpolated") is True:
        return None
    if not record.get("ball_detected") or (_finite(ball.get("confidence")) or 0.0) <= 0.0:
        return None  # interpolation writes confidence 0.0
    y, y1, y2 = _finite(ball.get("y")), _finite(ball.get("y1")), _finite(ball.get("y2"))
    if y is None or y1 is None or y2 is None or y2 <= y1:
        return None
    return {"y": y, "diameter": y2 - y1}


def _ball_pause_frame(ball_frames: list, first: int, release: int) -> int | None:
    pause = None
    for frame in range(first + 1, release):
        before, now = _observed_ball(ball_frames, frame - 1), _observed_ball(ball_frames, frame)
        if before is None or now is None:
            continue
        rise = before["y"] - now["y"]  # upward movement in pixels
        if rise < BALL_PAUSE_DIAMETERS_PER_FRAME * now["diameter"]:
            pause = frame
    return pause


def detect_shot_phases(shot: dict, pose_frames: list, ball_frames: list, fps: float) -> dict:
    """Return set/follow-through frames and how they were found, for one shot."""
    start, release, end = shot["start_frame"], shot["release_frame"], shot["end_frame"]
    arm = shot.get("arm") or "right"
    if arm not in ("left", "right"):
        raise ValueError("arm must be left or right")
    if any(type(value) is not int or value < 1 for value in (start, release, end)) or not start <= release <= end:
        raise ValueError("shot frames must be positive integers with start <= release <= end")
    if _finite(fps) is None or fps <= 0:
        raise ValueError("fps must be a finite positive number")

    first = max(start, release - round(SET_WINDOW_SECONDS * fps))
    set_candidates = []
    for frame in range(first, release):
        pose = _pose(pose_frames, frame)
        if pose is None:
            continue
        angle = _elbow_angle(pose, arm)
        if angle is not None and _wrist_above_shoulder(pose, arm):
            set_candidates.append((angle, -frame))
    set_frame = -min(set_candidates)[1] if len(set_candidates) >= MIN_SET_POSE_FRAMES else None

    last = min(release + round(FOLLOW_THROUGH_WINDOW_SECONDS * fps), len(pose_frames))
    follow_candidates = []
    for frame in range(release + 1, last + 1):
        pose = _pose(pose_frames, frame)
        angle = _elbow_angle(pose, arm) if pose is not None else None
        if angle is not None:
            follow_candidates.append((angle, frame))
    follow_frame = None
    if len(follow_candidates) >= MIN_FOLLOW_THROUGH_POSE_FRAMES:
        peak = max(angle for angle, _ in follow_candidates)
        follow_frame = min(frame for angle, frame in follow_candidates
                           if angle >= peak - FOLLOW_THROUGH_PLATEAU_DEGREES)

    return {
        "set_frame": set_frame,
        "follow_through_frame": follow_frame,
        "phase_detection": {
            "schema_version": SCHEMA_VERSION,
            "set": {
                "method": "max_elbow_flexion_wrist_above_shoulder_before_release",
                "status": "detected" if set_frame is not None else "insufficient_pose_evidence",
                "window": [first, release - 1],
                "usable_pose_frames": len(set_candidates),
                "ball_pause_frame": _ball_pause_frame(ball_frames, first, release),
            },
            "follow_through": {
                "method": "first_frame_within_plateau_degrees_of_max_elbow_extension_after_release",
                "plateau_degrees": FOLLOW_THROUGH_PLATEAU_DEGREES,
                "status": "detected" if follow_frame is not None else "insufficient_pose_evidence",
                "validated": False,
                "window": [release + 1, last],
                "usable_pose_frames": len(follow_candidates),
            },
            "limitations": list(LIMITATIONS),
        },
    }
