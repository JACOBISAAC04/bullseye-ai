"""Observed 2D shooting-arm follow-through evidence.

This module does not infer wrist flexion, finger alignment,
shot outcome, 3D movement, or coaching correctness.
"""

import math

from app.analysis.joint_angles import pose_side_angles, release_angles


def _number(value):
    if type(value) not in (int, float):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _point(value):
    if not isinstance(value, dict):
        return None

    # Older pose records do not carry landmark visibility.
    # Preserve those records, but reject explicitly unreliable values.
    if "visibility" in value:
        visibility = _number(value["visibility"])
        if visibility is None or not 0.5 <= visibility <= 1.0:
            return None

    x = _number(value.get("x"))
    y = _number(value.get("y"))
    if x is None or y is None:
        return None
    return {"x": x, "y": y}


def _index_pose_frames(frames):
    if not isinstance(frames, list):
        raise ValueError("Pose frames must be a list")

    result = {}
    for item in frames:
        if not isinstance(item, dict):
            raise ValueError("Invalid pose frame")

        number = item.get("frame")
        if type(number) is not int or number < 1:
            raise ValueError("Invalid pose frame number")
        if number in result:
            raise ValueError("Duplicate pose frame")

        result[number] = item

    return result


def _observed_wrist(frame, arm):
    if not isinstance(frame, dict) or frame.get("pose_detected") is not True:
        return None
    return _point(frame.get(f"{arm}_wrist"))


def analyze_follow_through(
    pose_frames,
    *,
    release_frame,
    end_frame,
    shooting_hand,
    follow_through_frame,
    fps=None,
):
    """2D arm movement from release to the shared follow-through frame.

    Uses the same rules as the overlay, panel and tips: the release elbow
    angle is ``joint_angles.release_angles`` (largest elbow angle in the
    release window), the follow-through frame is
    ``shot_phases.detect_shot_phases``'s, and angles are the stored gated
    pixel-space values. The wrist is compared at the release frame itself.
    There is no elbow-change field: with the shared release rule it was
    ~0 (removed 2026-12-21; the card shows set -> release instead).
    """
    if shooting_hand not in ("left", "right"):
        raise ValueError("Shooting hand must be left or right")

    if (
        type(release_frame) is not int
        or type(end_frame) is not int
        or release_frame < 1
        or end_frame < release_frame
    ):
        raise ValueError("Invalid release/end frames")

    if follow_through_frame is not None and (
        type(follow_through_frame) is not int
        or follow_through_frame <= release_frame
    ):
        raise ValueError("Invalid follow-through frame")

    if fps is None or fps <= 0:
        fps = 30

    indexed = _index_pose_frames(pose_frames)
    dense = [indexed.get(n) for n in range(1, max(indexed, default=0) + 1)]

    result = {
        "status": "insufficient_evidence",
        "shooting_hand": shooting_hand,
        "release_frame": release_frame,
        "release_angle_frame": None,
        "follow_through_frame": follow_through_frame,
        "elbow_angle_release_degrees": None,
        "elbow_angle_follow_through_degrees": None,
        "wrist_displacement_pixels": None,
        "wrist_vertical_change_pixels": None,
        "coordinate_system": "2d_image_pixels",
        "reason": None,
    }

    if follow_through_frame is None:
        result["reason"] = "Follow-through frame not detected"
        return result

    release = release_angles(
        dense, release_frame=release_frame, end_frame=end_frame,
        fps=fps, arm=shooting_hand,
    )
    follow_pose = indexed.get(follow_through_frame)
    a = release["elbow_angle"]
    b = pose_side_angles(follow_pose, shooting_hand)[0]

    if a is not None and b is not None:
        result["release_angle_frame"] = release["angle_frame"]
        result["elbow_angle_release_degrees"] = round(a, 3)
        result["elbow_angle_follow_through_degrees"] = round(b, 3)

    wrist0 = _observed_wrist(indexed.get(release_frame), shooting_hand)
    wrist1 = _observed_wrist(follow_pose, shooting_hand)

    if wrist0 is not None and wrist1 is not None:
        dx = wrist1["x"] - wrist0["x"]
        dy = wrist1["y"] - wrist0["y"]

        result["wrist_displacement_pixels"] = round(
            math.hypot(dx, dy), 3
        )
        # Positive = moved upward in the image.
        result["wrist_vertical_change_pixels"] = round(-dy, 3)

    if (
        result["elbow_angle_follow_through_degrees"] is None
        and result["wrist_displacement_pixels"] is None
    ):
        result["reason"] = "No matching measurable landmarks"
        return result

    result["status"] = "observed_descriptive_only"
    result["reason"] = (
        "Observed 2D arm movement; not calibrated biomechanics "
        "or a determination of shooting technique quality"
    )
    return result
