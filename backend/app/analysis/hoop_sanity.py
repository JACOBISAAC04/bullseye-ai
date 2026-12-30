"""Reject implausible rim positions (fix 4, 2026-11-28).

A basketball rim (3.05 m) should not appear below a standing shooter's hips
unless the camera is far above the rim. On test06_t the hoop detector picked
a shadow on the asphalt below the shooter's feet; this filter drops such
frames before ShotTracker. A shoulder line was tried first and rejected: on
video4 (low camera, shooter close to it) the shoulders are above the real rim.

Rule: for a frame with a pose, drop the rim when its centre y is greater
(lower in the image) than the lower of the two hips. Frames without a
pose keep their rim. ``rim_frames`` is 0-indexed; pose ``frame`` is 1-based.
"""

from __future__ import annotations

import math


def _hip_line_y(pose_frame):
    ys = []
    for key in ("left_hip", "right_hip"):
        point = pose_frame.get(key)
        if not isinstance(point, dict):
            return None
        y = point.get("y")
        if type(y) not in (int, float) or not math.isfinite(y):
            return None
        ys.append(float(y))
    return max(ys)


def filter_rims_below_hips(rim_frames, pose_frames):
    """Return ``(filtered_rim_frames, dropped_frame_indices)``; inputs are not mutated."""
    if not isinstance(rim_frames, list) or not isinstance(pose_frames, list):
        raise ValueError("rim_frames and pose_frames must be lists")
    line_by_index = {}
    for pose_frame in pose_frames:
        if not isinstance(pose_frame, dict) or not pose_frame.get("pose_detected"):
            continue
        frame = pose_frame.get("frame")
        if type(frame) is not int or frame < 1:
            raise ValueError("pose frame numbers must be 1-based ints")
        line = _hip_line_y(pose_frame)
        if line is not None:
            line_by_index[frame - 1] = line
    filtered = []
    dropped = []
    for index, rim in enumerate(rim_frames):
        line = line_by_index.get(index)
        if rim is not None and line is not None and float(rim["y"]) > line:
            filtered.append(None)
            dropped.append(index)
        else:
            filtered.append(rim)
    return filtered, dropped
