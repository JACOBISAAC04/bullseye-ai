"""Extract observed 2D MediaPipe hand landmarks.

MediaPipe Hands landmarks do not expose per-landmark visibility.
Model handedness is retained separately from physical hand identity.
"""

import math


_LANDMARK_INDICES = {
    "wrist": 0,
    "thumb_cmc": 1,
    "thumb_mcp": 2,
    "thumb_ip": 3,
    "thumb_tip": 4,
    "index_mcp": 5,
    "index_pip": 6,
    "index_dip": 7,
    "index_tip": 8,
    "middle_mcp": 9,
    "middle_pip": 10,
    "middle_dip": 11,
    "middle_tip": 12,
}


def _finite_number(value):
    if type(value) not in (int, float):
        return None

    if not math.isfinite(value):
        return None

    return float(value)


def extract_hand_observations(
    results,
    *,
    frame,
    width,
    height,
):
    """Convert detected hands into unassigned pixel-space observations."""
    if type(frame) is not int or frame < 1:
        raise ValueError("Invalid frame number")

    if type(width) is not int or width < 1:
        raise ValueError("Invalid video width")

    if type(height) is not int or height < 1:
        raise ValueError("Invalid video height")

    hands = getattr(results, "multi_hand_landmarks", None)
    handedness = getattr(results, "multi_handedness", None)

    if hands is None and handedness is None:
        return []

    if hands is None or handedness is None:
        raise ValueError("Hand landmarks and labels must align")

    if len(hands) != len(handedness):
        raise ValueError("Hand landmarks and labels must align")

    observations = []

    for hand, hand_label in zip(hands, handedness):
        landmarks = getattr(hand, "landmark", None)
        classes = getattr(hand_label, "classification", None)

        if landmarks is None or len(landmarks) < 21:
            continue

        if not classes:
            continue

        classification = classes[0]
        label = getattr(classification, "label", None)
        score = _finite_number(
            getattr(classification, "score", None)
        )

        if label not in ("Left", "Right"):
            continue

        if score is None or not 0 <= score <= 1:
            continue

        points = {}

        for name, index in _LANDMARK_INDICES.items():
            landmark = landmarks[index]

            x = _finite_number(getattr(landmark, "x", None))
            y = _finite_number(getattr(landmark, "y", None))

            if x is None or y is None:
                points = {}
                break

            points[name] = {
                "x": x * width,
                "y": y * height,
            }

        if len(points) != len(_LANDMARK_INDICES):
            continue

        observations.append({
            "frame": frame,
            "handedness": "unknown",
            "model_handedness": label,
            "model_handedness_score": score,
            "landmarks": points,
            "coordinate_system": "2d_image_pixels",
        })

    return observations