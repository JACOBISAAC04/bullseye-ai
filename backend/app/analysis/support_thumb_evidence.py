"""Conservative 2D evidence for the support-hand thumb.

This module does not infer thumb force, ball contact, thumbing,
shot outcome, or technique quality from hand landmarks alone.
"""

import math


_REQUIRED_LANDMARKS = (
    "wrist",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
    "thumb_tip",
)


def _visible_point(value, *, min_visibility):
    """Read pixel coordinates without inventing visibility.

    MediaPipe Hands does not provide per-landmark visibility.
    Missing visibility permits descriptive 2D coordinates only.
    Explicit visibility must still pass the original threshold.
    """
    if not isinstance(value, dict):
        return None

    x = value.get("x")
    y = value.get("y")

    for item in (x, y):
        if type(item) not in (int, float):
            return None
        if not math.isfinite(item):
            return None

    if "visibility" in value:
        visibility = value["visibility"]

        if type(visibility) not in (int, float):
            return None
        if not math.isfinite(visibility):
            return None
        if not min_visibility <= visibility <= 1.0:
            return None

    return {"x": float(x), "y": float(y)}

def assess_support_thumb(
    hand_observations,
    *,
    release_frame,
    shooting_hand="right",
    window_frames=3,
    min_visibility=0.5,
):
    """Summarize physical support-hand thumb landmarks near release.

    A visible thumb does not establish thumbing. The detection
    field deliberately remains None regardless of hand posture.
    """
    if shooting_hand not in ("left", "right"):
        raise ValueError("Invalid shooting hand")

    support_hand = "right" if shooting_hand == "left" else "left"

    if type(release_frame) is not int or release_frame < 1:
        raise ValueError("Invalid release frame")

    if type(window_frames) is not int or window_frames < 0:
        raise ValueError("Invalid release window")

    if (
        type(min_visibility) not in (int, float)
        or not math.isfinite(min_visibility)
        or not 0 < min_visibility <= 1
    ):
        raise ValueError("Invalid visibility threshold")

    if not isinstance(hand_observations, list):
        raise ValueError("Hand observations must be a list")

    seen = set()
    candidates = []

    for item in hand_observations:
        if not isinstance(item, dict):
            raise ValueError("Invalid hand observation")

        frame = item.get("frame")
        hand = item.get("handedness")

        if type(frame) is not int or frame < 1:
            raise ValueError("Invalid hand frame")

        if hand not in ("left", "right", "unknown"):
            raise ValueError("Invalid hand label")

        identity = (frame, hand)
        if hand != "unknown":
            if identity in seen:
                raise ValueError("Duplicate frame and hand observation")
            seen.add(identity)

        if hand != support_hand:
            continue

        if abs(frame - release_frame) > window_frames:
            continue

        landmarks = item.get("landmarks")
        if not isinstance(landmarks, dict):
            continue

        points = {
            name: _visible_point(
                landmarks.get(name),
                min_visibility=min_visibility,
            )
            for name in _REQUIRED_LANDMARKS
        }

        if any(point is None for point in points.values()):
            continue

        candidates.append((frame, points))

    result = {
        "status": "insufficient_evidence",
        "release_frame": release_frame,
        "evidence_frame": None,
        "support_hand": support_hand,
        "thumb_landmarks_2d": None,
        "thumbing_detected": None,
        "coordinate_system": "2d_image_pixels",
        "reason": "No complete visible support-thumb evidence near release",
    }

    if not candidates:
        return result

    # Prefer the valid observation closest to release.
    # Earlier frames win ties, avoiding arbitrary dependence on input order.
    frame, points = min(
        candidates,
        key=lambda candidate: (
            abs(candidate[0] - release_frame),
            candidate[0],
        ),
    )

    result["status"] = "observed_descriptive_only"
    result["evidence_frame"] = frame
    result["thumb_landmarks_2d"] = points
    result["reason"] = (
        f"Visible 2D {support_hand}-thumb landmarks; ball contact, "
        "thumb force, and thumbing cannot be determined"
    )

    return result