"""Temporal validation for optional crop-recovered ball candidates.

Validation is performed after a video has been analyzed.
It does not change the original direct detections or shot counts.
"""

from bisect import bisect_left
import math


def _point(ball):
    if not isinstance(ball, dict):
        return None

    try:
        x = float(ball["x"])
        y = float(ball["y"])
    except (KeyError, TypeError, ValueError):
        return None

    if not (math.isfinite(x) and math.isfinite(y)):
        return None

    return x, y


def validate_crop_recoveries(
    frames,
    *,
    max_anchor_gap=8,
    max_speed=35.0,
    max_deviation=50.0,
):
    """Annotate provisional recoveries using surrounding direct detections.

    A supported recovery is still not a verified shot.
    Straight-line proximity is only a conservative validation heuristic.
    """
    direct_indices = [
        i
        for i, item in enumerate(frames)
        if _point(item.get("ball")) is not None
    ]

    supported = 0
    rejected = 0
    reasons = {}

    for index, item in enumerate(frames):
        candidate = item.get("crop_recovery")

        if candidate is None:
            continue

        status = None
        candidate_xy = _point(candidate)

        if candidate_xy is None:
            status = "INVALID_CANDIDATE"

        elif _point(item.get("ball")) is not None:
            status = "DIRECT_DETECTION_PRESENT"

        else:
            position = bisect_left(direct_indices, index)

            previous_index = (
                direct_indices[position - 1]
                if position > 0 else None
            )

            next_index = (
                direct_indices[position]
                if position < len(direct_indices) else None
            )

            if (
                previous_index is None
                or index - previous_index > max_anchor_gap
            ):
                status = "NO_PREVIOUS_DIRECT"

            elif (
                next_index is None
                or next_index - index > max_anchor_gap
            ):
                status = "NO_NEXT_DIRECT"

            else:
                before_xy = _point(
                    frames[previous_index]["ball"]
                )

                after_xy = _point(
                    frames[next_index]["ball"]
                )

                gap_before = index - previous_index
                gap_after = next_index - index

                speed_before = math.dist(
                    before_xy, candidate_xy
                ) / gap_before

                speed_after = math.dist(
                    candidate_xy, after_xy
                ) / gap_after

                if (
                    speed_before > max_speed
                    or speed_after > max_speed
                ):
                    status = "IMPLAUSIBLE_MOVEMENT"

                else:
                    fraction = (
                        gap_before
                        / (next_index - previous_index)
                    )

                    estimated = (
                        before_xy[0]
                        + fraction * (after_xy[0] - before_xy[0]),
                        before_xy[1]
                        + fraction * (after_xy[1] - before_xy[1]),
                    )

                    deviation = math.dist(
                        candidate_xy, estimated
                    )

                    if deviation > max_deviation:
                        status = "PATH_DEVIATION"
                    else:
                        status = "TEMPORALLY_SUPPORTED"

        item["crop_recovery_status"] = status

        if status == "TEMPORALLY_SUPPORTED":
            item["crop_recovery_supported"] = candidate
            supported += 1
        else:
            item["crop_recovery_supported"] = None
            rejected += 1

        reasons[status] = reasons.get(status, 0) + 1

    return {
        "supported": supported,
        "rejected": rejected,
        "reasons": reasons,
    }
