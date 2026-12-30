"""Conservative 2D association of hand detections to pose wrists.

MediaPipe Hands handedness labels are not used as physical identity.
Ambiguous, distant, or low-visibility matches remain unknown.
"""

from copy import deepcopy
import math


def _point(value, *, require_visibility=False):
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

    if require_visibility:
        visibility = value.get("visibility")

        if type(visibility) not in (int, float):
            return None
        if not math.isfinite(visibility):
            return None
        if not 0.5 <= visibility <= 1.0:
            return None

    return float(x), float(y)


def _distance(first, second):
    return math.hypot(
        first[0] - second[0],
        first[1] - second[1],
    )


def associate_hands_to_pose(
    hand_observations,
    pose_frame,
    *,
    max_distance_pixels=60.0,
    ambiguity_margin_pixels=20.0,
):
    """Assign physical left/right identity only for unique wrist matches.

    Distance thresholds are provisional pixel-space safeguards.
    They require real-video validation across camera resolutions.
    """
    if not isinstance(hand_observations, list):
        raise ValueError("Hand observations must be a list")

    if not isinstance(pose_frame, dict):
        raise ValueError("Pose frame must be a dictionary")

    frame = pose_frame.get("frame")

    if type(frame) is not int or frame < 1:
        raise ValueError("Invalid pose frame")

    for threshold in (
        max_distance_pixels,
        ambiguity_margin_pixels,
    ):
        if (
            type(threshold) not in (int, float)
            or not math.isfinite(threshold)
            or threshold < 0
        ):
            raise ValueError("Invalid association threshold")

    if max_distance_pixels <= 0:
        raise ValueError("Distance threshold must be positive")

    output = deepcopy(hand_observations)

    for item in output:
        if not isinstance(item, dict):
            raise ValueError("Invalid hand observation")

        if item.get("frame") != frame:
            raise ValueError("Hand and pose frames do not match")

        item["handedness"] = "unknown"

    if pose_frame.get("pose_detected") is not True:
        return output

    wrists = {
        side: _point(
            pose_frame.get(f"{side}_wrist"),
            require_visibility=True,
        )
        for side in ("left", "right")
    }

    # Every candidate must be close to its wrist and distinctly
    # closer than the other visible wrist.
    candidates = {"left": [], "right": []}

    for index, item in enumerate(output):
        landmarks = item.get("landmarks")

        if not isinstance(landmarks, dict):
            continue

        hand_wrist = _point(landmarks.get("wrist"))

        if hand_wrist is None:
            continue

        distances = {
            side: _distance(hand_wrist, wrist)
            for side, wrist in wrists.items()
            if wrist is not None
        }

        if not distances:
            continue

        side = min(distances, key=distances.get)
        best = distances[side]

        if best > max_distance_pixels:
            continue

        other_distances = [
            distance
            for other_side, distance in distances.items()
            if other_side != side
        ]

        if other_distances:
            next_best = min(other_distances)

            if next_best - best < ambiguity_margin_pixels:
                continue

        candidates[side].append(index)

    # A wrist with multiple candidate hands is ambiguous.
    # Do not select a winner based on arbitrary input order.
    for side, indices in candidates.items():
        if len(indices) == 1:
            output[indices[0]]["handedness"] = side

    return output