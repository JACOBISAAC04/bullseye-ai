"""Conservative observed 2D support-hand-to-ball proximity.

The distance is between the support-hand wrist landmark and the
observed ball center in image pixels at the exact release frame.
Proximity cannot establish contact, grip, force, or technique.
"""

import math


def _finite(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
    )


def _point(value):
    if not isinstance(value, dict):
        return None

    x = value.get("x")
    y = value.get("y")

    if not _finite(x) or not _finite(y):
        return None

    return float(x), float(y)


def analyze_support_hand_ball_proximity(
    hand_observations,
    ball_frames,
    *,
    release_frame,
    shooting_hand,
):
    """Return descriptive pixel proximity, never a grip verdict."""
    if not isinstance(hand_observations, list):
        raise ValueError("Hand observations must be a list")

    if not isinstance(ball_frames, list):
        raise ValueError("Ball frames must be a list")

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
        "distance_2d_pixels": None,
        "ball_contact_verified": False,
        "grip_assessment": None,
        "technique_assessment": None,
        "limitations": (
            "2D wrist-to-ball-center proximity cannot verify "
            "physical contact, grip quality, pressure, or technique."
        ),
    }

    hands = [
        item
        for item in hand_observations
        if isinstance(item, dict)
        and type(item.get("frame")) is int
        and item["frame"] == release_frame
        and item.get("handedness") == support_hand
    ]

    balls = [
        item
        for item in ball_frames
        if isinstance(item, dict)
        and type(item.get("frame")) is int
        and item["frame"] == release_frame
    ]

    if len(hands) != 1 or len(balls) != 1:
        return result

    hand = hands[0]
    ball_frame = balls[0]

    if hand.get("coordinate_system") != "2d_image_pixels":
        return result

    landmarks = hand.get("landmarks")

    if not isinstance(landmarks, dict):
        return result

    wrist = _point(landmarks.get("wrist"))

    if wrist is None:
        return result

    if ball_frame.get("ball_detected") is not True:
        return result

    if ball_frame.get("interpolated") is True:
        return result

    ball = ball_frame.get("ball")

    if not isinstance(ball, dict):
        return result

    if ball.get("interpolated") is True:
        return result

    confidence = ball.get("confidence")

    if not _finite(confidence) or not 0 < confidence <= 1:
        return result

    center = _point(ball)

    if center is None:
        return result

    distance = math.hypot(
        wrist[0] - center[0],
        wrist[1] - center[1],
    )

    if not math.isfinite(distance):
        return result

    result["status"] = "observed_descriptive_only"
    result["evidence_frame"] = release_frame
    result["distance_2d_pixels"] = distance

    return result