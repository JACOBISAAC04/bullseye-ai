"""The single source of 2D joint angles (branch angle-unify, 2026-12-21).

Every angle shown or used anywhere (video overlay, mechanics panel, shot
cards, tips) comes from here:

* ``landmark_joint_angle`` computes an angle in **image pixels** from three
  landmarks and returns None unless all three have visibility >= 0.5.
  PoseAnalyzer and shooter-pose recovery store its results on each pose
  frame as ``{side}_elbow_angle``, ``{side}_hip_angle``,
  ``{side}_knee_angle``, ``{side}_shoulder_angle`` and
  ``{side}_wrist_angle``.
* ``landmark_signed_angle`` is the same angle with its bend direction kept,
  so a joint that passes through straight (the wrist snap) does not fold back
  at 180 degrees. Only the kinematic sequence uses it, for velocities.
* ``pose_side_angles`` reads those stored values; nothing downstream
  recomputes an angle from raw landmark points.
* ``release_angles`` is the one release rule: elbow = largest elbow angle
  from the release frame to release + 0.15 s (owner-approved 2026-12-02;
  capped at the shot's end frame), hip and knee at the release frame itself.

The follow-through and set frames come from ``shot_phases.detect_shot_phases``.

Angles are descriptive 2D image-plane values, not 3D or calibrated
measurements. Elbow = shoulder-elbow-wrist, hip = shoulder-hip-knee,
knee = hip-knee-ankle, shoulder = hip-shoulder-elbow, wrist =
elbow-wrist-index knuckle (the pose model's coarse hand point).
"""

from __future__ import annotations

import math
from typing import Any

MIN_LANDMARK_VISIBILITY = 0.5
RELEASE_ANGLE_WINDOW_SECONDS = 0.15

JOINT_LANDMARKS = {
    "elbow": ("shoulder", "elbow", "wrist"),
    "hip": ("shoulder", "hip", "knee"),
    "knee": ("hip", "knee", "ankle"),
    "shoulder": ("hip", "shoulder", "elbow"),
    "wrist": ("elbow", "wrist", "index"),
}
# The joints behind ``pose_side_angles`` (metrics, mechanics, tips), in order.
METRIC_JOINTS = ("elbow", "hip", "knee")


def _finite(value: Any) -> float | None:
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def _visible_point(point: Any) -> tuple[float, float] | None:
    """(x, y) in pixels, or None when missing or visibility < 0.5.

    A landmark without a visibility value counts as not visible.
    """
    if not isinstance(point, dict):
        return None
    x, y = _finite(point.get("x")), _finite(point.get("y"))
    visibility = _finite(point.get("visibility"))
    if x is None or y is None or visibility is None:
        return None
    if not MIN_LANDMARK_VISIBILITY <= visibility <= 1.0:
        return None
    return x, y


def pixel_angle(a: tuple[float, float], b: tuple[float, float],
                c: tuple[float, float]) -> float | None:
    """Angle ABC in degrees (0-180); None for a zero-length segment."""
    bax, bay = a[0] - b[0], a[1] - b[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    first, second = math.hypot(bax, bay), math.hypot(bcx, bcy)
    if first == 0 or second == 0:
        return None
    cosine = (bax * bcx + bay * bcy) / (first * second)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _joint_points(landmarks: dict, side: str, joint: str) -> list | None:
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    if joint not in JOINT_LANDMARKS:
        raise ValueError("unknown joint")
    points = [_visible_point(landmarks.get(f"{side}_{name}"))
              for name in JOINT_LANDMARKS[joint]]
    return None if any(point is None for point in points) else points


def landmark_joint_angle(landmarks: dict, side: str, joint: str) -> float | None:
    """Gated pixel-space angle from landmark dicts keyed like ``right_elbow``.

    Each landmark needs pixel ``x``/``y`` and ``visibility``.
    """
    points = _joint_points(landmarks, side, joint)
    return None if points is None else pixel_angle(*points)


def landmark_signed_angle(landmarks: dict, side: str, joint: str) -> float | None:
    """Same gate and size as ``landmark_joint_angle``, in (-180, 180]; the
    sign is the image-plane side the joint bends to."""
    points = _joint_points(landmarks, side, joint)
    if points is None:
        return None
    a, b, c = points
    size = pixel_angle(a, b, c)
    if size is None:
        return None
    cross = (a[0] - b[0]) * (c[1] - b[1]) - (a[1] - b[1]) * (c[0] - b[0])
    return -size if cross < 0 else size


def stored_angles(landmarks: dict) -> dict[str, float | None]:
    """The ten ``{side}_{joint}_angle`` values to store on a pose frame."""
    return {
        f"{side}_{joint}_angle": landmark_joint_angle(landmarks, side, joint)
        for side in ("left", "right")
        for joint in JOINT_LANDMARKS
    }


def _stored(pose: Any, key: str) -> float | None:
    if not isinstance(pose, dict) or pose.get("pose_detected") is not True:
        return None
    value = _finite(pose.get(key))
    if value is None or not 0.0 <= value <= 180.0:
        return None
    return value


def pose_side_angles(pose: Any, side: str) -> tuple[float | None, float | None, float | None]:
    """(elbow, hip, knee) stored on one pose frame; None where not observed."""
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    return tuple(_stored(pose, f"{side}_{joint}_angle") for joint in METRIC_JOINTS)


def release_window_frames(fps: Any) -> int:
    """Frames after the release frame inside the window (30 fps -> 5)."""
    if isinstance(fps, (str, bytes, bool)):
        raise ValueError("fps must be a positive finite number")
    try:
        value = float(fps)
    except (TypeError, ValueError):
        raise ValueError("fps must be a positive finite number") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError("fps must be a positive finite number")
    return int(math.floor(RELEASE_ANGLE_WINDOW_SECONDS * value + 0.5))


def _pose_at(pose_frames: list, frame: int) -> dict | None:
    if 1 <= frame <= len(pose_frames):
        return pose_frames[frame - 1]
    return None


def release_angles(pose_frames: list, *, release_frame: int, end_frame: Any,
                   fps: Any, arm: str) -> dict:
    """Apply the release rule. ``pose_frames[i]`` is frame i + 1."""
    if type(release_frame) is not int or release_frame < 1:
        raise ValueError("release_frame must be a positive integer")
    window_end = release_frame + release_window_frames(fps)
    if type(end_frame) is int and end_frame >= release_frame:
        window_end = min(window_end, end_frame)
    window_end = min(window_end, len(pose_frames))

    at_release = pose_side_angles(_pose_at(pose_frames, release_frame), arm)
    elbow, angle_frame = None, None
    for frame in range(release_frame, window_end + 1):
        candidate = pose_side_angles(_pose_at(pose_frames, frame), arm)[0]
        if candidate is not None and (elbow is None or candidate > elbow):
            elbow, angle_frame = candidate, frame

    return {
        "elbow_angle": elbow,
        "angle_frame": angle_frame,
        "release_frame_elbow_angle": at_release[0],
        "hip_angle": at_release[1],
        "knee_angle": at_release[2],
        "window_end": window_end,
    }
