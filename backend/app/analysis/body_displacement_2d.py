"""Conservative 2D hip-center displacement between exact video frames.

Image-space movement is not a calibrated jump height, physical drift,
court-relative direction, foot contact, or landing-quality assessment.
"""

import math


def _finite_number(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
    )


def _hip_center(pose):
    if not isinstance(pose, dict):
        return None

    if pose.get("pose_detected") is not True:
        return None

    centers = []

    for side in ("left", "right"):
        hip = pose.get(f"{side}_hip")

        if not isinstance(hip, dict):
            return None

        x = hip.get("x")
        y = hip.get("y")
        visibility = hip.get("visibility")

        if not all(_finite_number(v) for v in (x, y, visibility)):
            return None

        if not 0.5 <= visibility <= 1.0:
            return None

        centers.append((float(x), float(y)))

    return (
        (centers[0][0] + centers[1][0]) / 2.0,
        (centers[0][1] + centers[1][1]) / 2.0,
    )


def analyze_body_displacement_2d(
    pose_frames,
    *,
    start_frame,
    end_frame,
):
    """Describe visible hip-center displacement without a technique verdict."""

    if (
        type(start_frame) is not int
        or type(end_frame) is not int
        or start_frame < 1
        or end_frame <= start_frame
    ):
        raise ValueError("Invalid frame boundaries")

    if not isinstance(pose_frames, list):
        raise ValueError("Pose frames must be a list")

    result = {
        "status": "insufficient_evidence",
        "start_frame": start_frame,
        "end_frame": end_frame,
        "evidence_frames": [],
        "coordinate_system": "2d_image_pixels",
        "dx_2d_pixels": None,
        "dy_2d_pixels": None,
        "distance_2d_pixels": None,
        "jump_height": None,
        "landing_assessment": None,
        "court_direction": None,
        "limitations": (
            "Uncalibrated 2D hip-center displacement cannot establish "
            "physical jump height, ground contact, court-relative "
            "direction, or landing quality."
        ),
    }

    selected = {}
    duplicate = False

    for pose in pose_frames:
        if not isinstance(pose, dict):
            continue

        frame = pose.get("frame")

        if type(frame) is not int:
            continue

        if frame not in (start_frame, end_frame):
            continue

        if frame in selected:
            duplicate = True
            break

        selected[frame] = pose

    if duplicate:
        return result

    if start_frame not in selected or end_frame not in selected:
        return result

    start_center = _hip_center(selected[start_frame])
    end_center = _hip_center(selected[end_frame])

    if start_center is None or end_center is None:
        return result

    dx = end_center[0] - start_center[0]
    dy = end_center[1] - start_center[1]
    distance = math.hypot(dx, dy)

    if not all(math.isfinite(v) for v in (dx, dy, distance)):
        return result

    result["status"] = "observed_descriptive_only"
    result["evidence_frames"] = [start_frame, end_frame]
    result["dx_2d_pixels"] = dx
    result["dy_2d_pixels"] = dy
    result["distance_2d_pixels"] = distance

    return result