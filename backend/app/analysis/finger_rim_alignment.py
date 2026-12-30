"""Conservative observed 2D finger-to-rim geometry.

Measures projected index/middle finger direction relative to the
rim center in the same frame. Does not infer 3D alignment,
finger force, shooting quality, or shot outcome.
"""

import math

from app.analysis.rim_geometry import parse_rim_geometry


def _point(value):
    if not isinstance(value, dict):
        return None

    x = value.get("x")
    y = value.get("y")

    if type(x) not in (int, float):
        return None
    if type(y) not in (int, float):
        return None

    if not math.isfinite(x) or not math.isfinite(y):
        return None

    return float(x), float(y)


def _projected_angle(start, end, rim_center):
    direction_x = end[0] - start[0]
    direction_y = end[1] - start[1]

    target_x = rim_center[0] - end[0]
    target_y = rim_center[1] - end[1]

    direction_length = math.hypot(direction_x, direction_y)
    target_length = math.hypot(target_x, target_y)

    if direction_length <= 0 or target_length <= 0:
        return None

    cosine = (
        direction_x * target_x + direction_y * target_y
    ) / (direction_length * target_length)

    cosine = max(-1.0, min(1.0, cosine))

    angle = math.degrees(math.acos(cosine))

    if not math.isfinite(angle):
        return None

    return angle


def analyze_finger_rim_alignment(
    hand_observations,
    *,
    release_frame,
    shooting_hand,
    rim_box,
):
    """Return projected angles only for unambiguous same-frame evidence."""
    if not isinstance(hand_observations, list):
        raise ValueError("Hand observations must be a list")

    if type(release_frame) is not int or release_frame < 1:
        raise ValueError("Invalid release frame")

    if shooting_hand not in ("left", "right"):
        raise ValueError("Invalid shooting hand")

    result = {
        "status": "insufficient_evidence",
        "release_frame": release_frame,
        "shooting_hand": shooting_hand,
        "coordinate_system": "2d_image_pixels",
        "index_angle_to_rim_degrees": None,
        "middle_angle_to_rim_degrees": None,
        "technique_assessment": None,
        "alignment_verified": False,
        "limitations": (
            "Projected 2D geometry cannot verify 3D finger "
            "alignment, force, or shooting technique."
        ),
    }

    matches = [
        item
        for item in hand_observations
        if isinstance(item, dict)
        and item.get("frame") == release_frame
        and item.get("handedness") == shooting_hand
        and item.get("coordinate_system") == "2d_image_pixels"
    ]

    if len(matches) != 1:
        return result

    rim = parse_rim_geometry(rim_box)

    if rim is None:
        return result

    landmarks = matches[0].get("landmarks")

    if not isinstance(landmarks, dict):
        return result

    index_mcp = _point(landmarks.get("index_mcp"))
    index_tip = _point(landmarks.get("index_tip"))
    middle_mcp = _point(landmarks.get("middle_mcp"))
    middle_tip = _point(landmarks.get("middle_tip"))

    if any(
        point is None
        for point in (
            index_mcp,
            index_tip,
            middle_mcp,
            middle_tip,
        )
    ):
        return result

    rim_center = (rim.center_x, rim.center_y)

    index_angle = _projected_angle(
        index_mcp,
        index_tip,
        rim_center,
    )

    middle_angle = _projected_angle(
        middle_mcp,
        middle_tip,
        rim_center,
    )

    if index_angle is None or middle_angle is None:
        return result

    result["status"] = "observed"
    result["index_angle_to_rim_degrees"] = index_angle
    result["middle_angle_to_rim_degrees"] = middle_angle

    return result