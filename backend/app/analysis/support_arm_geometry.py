"""Conservative release-frame support-arm geometry in image pixels.

Only physical support-arm pose landmarks with explicit sufficient
visibility can produce a projected 2D elbow angle. This module does
not infer grip, ball contact, arm technique, or shooting outcomes.
"""

import math


def _visible_point(value, *, min_visibility=0.5):
    if not isinstance(value, dict):
        return None

    x = value.get("x")
    y = value.get("y")
    visibility = value.get("visibility")

    if any(
        type(number) not in (int, float)
        or not math.isfinite(number)
        for number in (x, y, visibility)
    ):
        return None

    if not min_visibility <= visibility <= 1.0:
        return None

    return float(x), float(y)


def _elbow_angle(shoulder, elbow, wrist):
    first = (
        shoulder[0] - elbow[0],
        shoulder[1] - elbow[1],
    )
    second = (
        wrist[0] - elbow[0],
        wrist[1] - elbow[1],
    )

    first_length = math.hypot(*first)
    second_length = math.hypot(*second)

    if first_length <= 0 or second_length <= 0:
        return None

    cosine = (
        first[0] * second[0] + first[1] * second[1]
    ) / (first_length * second_length)

    cosine = max(-1.0, min(1.0, cosine))
    angle = math.degrees(math.acos(cosine))

    return angle if math.isfinite(angle) else None


def analyze_support_arm_geometry(
    pose_frames,
    *,
    release_frame,
    shooting_hand,
):
    """Return evidence-only support elbow geometry at exact release."""
    if not isinstance(pose_frames, list):
        raise ValueError("Pose frames must be a list")

    if type(release_frame) is not int or release_frame < 1:
        raise ValueError("Invalid release frame")

    if shooting_hand not in ("left", "right"):
        raise ValueError("Invalid shooting hand")

    support_hand = (
        "left" if shooting_hand == "right" else "right"
    )

    result = {
        "status": "insufficient_evidence",
        "release_frame": release_frame,
        "evidence_frame": None,
        "shooting_hand": shooting_hand,
        "support_hand": support_hand,
        "coordinate_system": "2d_image_pixels",
        "elbow_angle_2d_degrees": None,
        "grip_assessment": None,
        "ball_contact_verified": False,
        "technique_assessment": None,
        "limitations": (
            "Projected 2D support-arm geometry cannot verify "
            "ball contact, grip quality, force, or technique."
        ),
    }

    matches = [
        frame
        for frame in pose_frames
        if isinstance(frame, dict)
        and type(frame.get("frame")) is int
        and frame["frame"] == release_frame
    ]

    if len(matches) != 1:
        return result

    frame = matches[0]

    if frame.get("pose_detected") is not True:
        return result

    shoulder = _visible_point(
        frame.get(f"{support_hand}_shoulder")
    )
    elbow = _visible_point(
        frame.get(f"{support_hand}_elbow")
    )
    wrist = _visible_point(
        frame.get(f"{support_hand}_wrist")
    )

    if any(
        point is None
        for point in (shoulder, elbow, wrist)
    ):
        return result

    angle = _elbow_angle(shoulder, elbow, wrist)

    if angle is None:
        return result

    result["status"] = "observed_descriptive_only"
    result["evidence_frame"] = release_frame
    result["elbow_angle_2d_degrees"] = angle

    return result