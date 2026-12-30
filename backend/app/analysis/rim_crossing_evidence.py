"""Candidate rim-crossing evidence only.

A crossing is NOT proof of a made basket.
"""

import math
from dataclasses import dataclass

from app.analysis.rim_geometry import parse_rim_geometry


@dataclass(frozen=True)
class RimCrossingEvidence:
    start_frame: int
    end_frame: int
    crossing_x: float
    crossing_y: float
    interpolation_fraction: float


def detect_rim_crossings(
    ball_positions,
    rim_frames,
    track_segments,
    max_continuity_gap_frames=3,
):
    if (
        type(max_continuity_gap_frames) is not int
        or max_continuity_gap_frames < 1
    ):
        raise ValueError("Invalid continuity gap")

    if not isinstance(ball_positions, list):
        raise ValueError("ball_positions must be a list")

    if not isinstance(rim_frames, list):
        raise ValueError("rim_frames must be a list")

    if not isinstance(track_segments, (list, tuple)):
        raise ValueError("track_segments must be a sequence")

    positions = {}

    for item in ball_positions:
        if not isinstance(item, dict):
            continue

        frame = item.get("frame")

        if type(frame) is not int or frame < 1:
            continue

        try:
            x = float(item["x"])
            y = float(item["y"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue

        if not (math.isfinite(x) and math.isfinite(y)):
            continue

        if frame in positions:
            positions[frame] = None
        else:
            positions[frame] = (x, y)

    evidence = []

    for segment in track_segments:
        if not isinstance(segment, (list, tuple)):
            continue

        for first_frame, second_frame in zip(
            segment, segment[1:]
        ):
            if (
                type(first_frame) is not int
                or type(second_frame) is not int
            ):
                continue

            gap = second_frame - first_frame

            if not 0 < gap <= max_continuity_gap_frames:
                continue

            first = positions.get(first_frame)
            second = positions.get(second_frame)

            if first is None or second is None:
                continue

            if (
                first_frame > len(rim_frames)
                or second_frame > len(rim_frames)
            ):
                continue

            first_rim = parse_rim_geometry(
                rim_frames[first_frame - 1]
            )
            second_rim = parse_rim_geometry(
                rim_frames[second_frame - 1]
            )

            if first_rim is None or second_rim is None:
                continue

            first_relative = first[1] - first_rim.top
            second_relative = second[1] - second_rim.top

            if not (
                first_relative < 0
                and second_relative > 0
            ):
                continue

            denominator = second_relative - first_relative

            if not math.isfinite(denominator) or denominator <= 0:
                continue

            fraction = -first_relative / denominator

            if not 0 < fraction < 1:
                continue

            crossing_x = (
                first[0] + fraction * (second[0] - first[0])
            )

            crossing_y = (
                first[1] + fraction * (second[1] - first[1])
            )

            left = (
                first_rim.left
                + fraction * (second_rim.left - first_rim.left)
            )

            right = (
                first_rim.right
                + fraction * (second_rim.right - first_rim.right)
            )

            top = (
                first_rim.top
                + fraction * (second_rim.top - first_rim.top)
            )

            if not all(
                math.isfinite(v)
                for v in (crossing_x, crossing_y, left, right, top)
            ):
                continue

            if not left <= crossing_x <= right:
                continue

            evidence.append(
                RimCrossingEvidence(
                    start_frame=first_frame,
                    end_frame=second_frame,
                    crossing_x=crossing_x,
                    crossing_y=top,
                    interpolation_fraction=fraction,
                )
            )

    return tuple(evidence)
