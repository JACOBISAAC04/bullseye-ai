"""Hide joints that jump to the other side of the body for a few frames.

The pose model sometimes puts, for example, the right elbow on the left arm
for one or two frames and still reports a visibility near 1.0, so the
visibility gate does not catch it. Such a jump fakes a set point, angles and
speed peaks.

A joint is rejected over 1 to ``MAX_JUMP_SECONDS`` consecutive frames when,
compared with the straight path between the observed frames just before and
just after them, it is displaced towards the other side's joint in every
frame and gets about halfway there or further in at least one. Jumps that do not come
back within that time, and frames where both joints are close together, are
left alone: they cannot be told apart from real movement.

A rejected landmark is marked not visible (visibility 0.0; the model's value
is kept as ``model_visibility``) and the frame's angles are worked out again.
Positions are never interpolated: estimated points are not evidence.

The thresholds are starting values, checked on four clips only.
"""

from __future__ import annotations

import math
from typing import Any

from app.analysis.joint_angles import MIN_LANDMARK_VISIBILITY, stored_angles

SCHEMA_VERSION = "1.0"
JOINTS = ("elbow", "wrist", "index", "knee", "ankle")
MAX_JUMP_SECONDS = 0.1
# Distances are shares of the torso length (shoulder to hip).
MIN_SEPARATION = 0.25           # own and other joint, else a swap means nothing
MIN_JUMP = 0.2                  # clearest frame
MIN_DISPLACEMENT = 0.12         # every rejected frame
MIN_RETURN = 0.18               # clearest frame to the position before and after
# Share of the way from the joint's own path to the other side's joint.
MIN_JUMP_SHARE = 0.45           # about halfway or more: between the two arms
MIN_SHARE = 0.25
LIMITATIONS = [
    "Only short jumps that come back are found; longer left/right swaps are not.",
    "Thresholds are starting values checked on four clips, not validated.",
]


def _point(pose: Any, name: str) -> tuple[float, float] | None:
    """Pixel position whatever the visibility, or None."""
    point = pose.get(name) if isinstance(pose, dict) and pose.get("pose_detected") is True else None
    if not isinstance(point, dict):
        return None
    x, y = point.get("x"), point.get("y")
    if not all(type(value) in (int, float) and math.isfinite(value) for value in (x, y)):
        return None
    return float(x), float(y)


def _visible(pose: Any, name: str) -> bool:
    return _point(pose, name) is not None and (pose[name].get("visibility") or 0) >= MIN_LANDMARK_VISIBILITY


def _torso(pose: Any) -> float | None:
    lengths = []
    for side in ("left", "right"):
        shoulder, hip = _point(pose, f"{side}_shoulder"), _point(pose, f"{side}_hip")
        if shoulder and hip:
            lengths.append(math.dist(shoulder, hip))
    return sum(lengths) / len(lengths) if lengths and sum(lengths) > 0 else None


def _is_jump(frames: list, name: str, other: str, before: int, after: int) -> bool:
    """True if ``name`` jumps towards ``other`` in all frames between."""
    ends = [_point(frames[i], joint) for joint in (name, other) for i in (before, after)]
    if None in ends or not (_visible(frames[before], name) and _visible(frames[after], name)):
        return False
    clear = False
    for index in range(before + 1, after):
        here, torso = _point(frames[index], name), _torso(frames[index])
        if here is None or torso is None:
            return False
        part = (index - before) / (after - before)
        own, opposite = ([a + (b - a) * part for a, b in zip(*pair)] for pair in (ends[:2], ends[2:]))
        way = (opposite[0] - own[0], opposite[1] - own[1])
        gap = math.hypot(*way)
        if gap < MIN_SEPARATION * torso:
            return False
        off = (here[0] - own[0], here[1] - own[1])
        share = (off[0] * way[0] + off[1] * way[1]) / gap ** 2
        size = math.hypot(*off) / torso
        if size < MIN_DISPLACEMENT or share < MIN_SHARE:
            return False
        clear = clear or (size >= MIN_JUMP and share >= MIN_JUMP_SHARE
                          # Away from both ends: it left and came back.
                          and min(math.dist(here, ends[0]), math.dist(here, ends[1])) >= MIN_RETURN * torso)
    return clear


def reject_side_swaps(pose_frames: list, fps: float) -> tuple[list, dict]:
    """(frames with the jumps hidden, report). The input is not changed."""
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a finite positive number")
    if not isinstance(pose_frames, list):
        raise ValueError("pose_frames must be a list")
    longest = max(1, round(MAX_JUMP_SECONDS * fps))
    rejected: dict[int, set] = {}
    for joint in JOINTS:
        for side, opposite in (("left", "right"), ("right", "left")):
            name, other = f"{side}_{joint}", f"{opposite}_{joint}"
            for before in range(len(pose_frames) - 2):
                for after in range(before + 2, min(before + longest + 2, len(pose_frames))):
                    if _is_jump(pose_frames, name, other, before, after):
                        for index in range(before + 1, after):
                            if _visible(pose_frames[index], name):
                                rejected.setdefault(index, set()).add(name)
    cleaned = list(pose_frames)
    for index, names in rejected.items():
        pose = dict(pose_frames[index])
        for name in names:
            pose[name] = {**pose[name], "visibility": 0.0,
                          "model_visibility": pose[name]["visibility"], "rejected": "side_swap"}
        pose.update(stored_angles(pose))
        cleaned[index] = pose
    return cleaned, {
        "schema_version": SCHEMA_VERSION, "status": "EXPERIMENTAL",
        "handling": "marked_not_visible",
        "rejected": [{"frame": index + 1, "landmarks": sorted(rejected[index])} for index in sorted(rejected)],
        "limitations": list(LIMITATIONS),
    }
