"""Conservative post-crossing trajectory evidence.

Phase 10, Stage 2B.

Analyzes motion after a candidate rim crossing.
Does not classify made/missed shot outcomes.
"""

import math
from dataclasses import dataclass
from typing import Literal

from app.analysis.rim_geometry import parse_rim_geometry


TrajectoryState = Literal[
    "continued_downward",
    "rebounded_upward",
    "exited_laterally",
    "insufficient_evidence",
    "conflicting_evidence",
]


@dataclass(frozen=True)
class PostCrossingEvidence:
    state: TrajectoryState
    crossing_end_frame: int
    observed_frames: tuple[int, ...]
    reason: str


def analyze_post_crossing(
    ball_positions,
    rim_frames,
    track_segments,
    crossing,
    max_continuity_gap_frames=3,
    motion_tolerance_pixels=1.0,
):
    """Analyze observations after a candidate crossing.

    Uses only frames in the crossing's confirmed track segment.
    Ball frame indices are 1-based; rim arrays are 0-based.
    """

    if (
        type(max_continuity_gap_frames) is not int
        or max_continuity_gap_frames < 1
    ):
        raise ValueError(
            "max_continuity_gap_frames must be a positive integer"
        )

    if (
        isinstance(motion_tolerance_pixels, bool)
        or not isinstance(motion_tolerance_pixels, (int, float))
        or not math.isfinite(motion_tolerance_pixels)
        or motion_tolerance_pixels < 0
    ):
        raise ValueError(
            "motion_tolerance_pixels must be finite and nonnegative"
        )

    if not isinstance(ball_positions, list):
        raise ValueError("ball_positions must be a list")

    if not isinstance(rim_frames, list):
        raise ValueError("rim_frames must be a list")

    if not isinstance(track_segments, (list, tuple)):
        raise ValueError("track_segments must be a sequence")

    end_frame = crossing.end_frame

    def insufficient(reason, frames=()):
        return PostCrossingEvidence(
            state="insufficient_evidence",
            crossing_end_frame=end_frame,
            observed_frames=tuple(frames),
            reason=reason,
        )

    segment = None

    for candidate in track_segments:
        if not isinstance(candidate, (tuple, list)):
            continue

        if (
            crossing.start_frame in candidate
            and end_frame in candidate
        ):
            segment = candidate
            break

    if segment is None:
        return insufficient("Crossing segment unavailable.")

    positions = {}
    duplicates = set()

    for item in ball_positions:
        if not isinstance(item, dict):
            continue

        frame = item.get("frame")

        if type(frame) is not int or frame < 1:
            continue

        if frame in positions:
            duplicates.add(frame)
            continue

        try:
            x = float(item["x"])
            y = float(item["y"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue

        if math.isfinite(x) and math.isfinite(y):
            positions[frame] = (x, y)

    if end_frame in duplicates:
        return insufficient("Duplicate crossing endpoint.")

    if end_frame not in positions:
        return insufficient("Crossing endpoint missing.")

    if end_frame > len(rim_frames):
        return insufficient("Crossing rim geometry missing.")

    end_rim = parse_rim_geometry(rim_frames[end_frame - 1])

    if end_rim is None:
        return insufficient("Invalid crossing rim geometry.")

    following = [
        frame
        for frame in segment
        if type(frame) is int and frame > end_frame
    ]

    if len(following) < 2:
        return insufficient("Fewer than two post-crossing frames.")

    observed = []
    previous_frame = end_frame
    previous_relative_y = (
        positions[end_frame][1] - end_rim.top
    )

    downward_steps = 0
    saw_rebound = False
    saw_lateral_exit = False

    for frame in following:
        gap = frame - previous_frame

        if not 0 < gap <= max_continuity_gap_frames:
            return insufficient(
                "Post-crossing track continuity broken.",
                observed,
            )

        if frame in duplicates or frame not in positions:
            return insufficient(
                "Post-crossing observation missing or duplicated.",
                observed,
            )

        if frame > len(rim_frames):
            return insufficient(
                "Post-crossing rim geometry missing.",
                observed,
            )

        rim = parse_rim_geometry(rim_frames[frame - 1])

        if rim is None:
            return insufficient(
                "Invalid post-crossing rim geometry.",
                observed,
            )

        x, y = positions[frame]
        relative_y = y - rim.top
        observed.append(frame)

        if x < rim.left or x > rim.right:
            saw_lateral_exit = True

        if relative_y < -motion_tolerance_pixels:
            saw_rebound = True

        movement = relative_y - previous_relative_y

        if movement < -motion_tolerance_pixels:
            saw_rebound = True
        elif movement > motion_tolerance_pixels:
            downward_steps += 1

        previous_frame = frame
        previous_relative_y = relative_y

    if saw_rebound and saw_lateral_exit:
        return PostCrossingEvidence(
            state="conflicting_evidence",
            crossing_end_frame=end_frame,
            observed_frames=tuple(observed),
            reason="Upward reversal and lateral exit both observed.",
        )

    if saw_rebound:
        return PostCrossingEvidence(
            state="rebounded_upward",
            crossing_end_frame=end_frame,
            observed_frames=tuple(observed),
            reason="Relative upward reversal detected.",
        )

    if saw_lateral_exit:
        return PostCrossingEvidence(
            state="exited_laterally",
            crossing_end_frame=end_frame,
            observed_frames=tuple(observed),
            reason="Ball exited rim horizontal bounds.",
        )

    if downward_steps >= 2:
        return PostCrossingEvidence(
            state="continued_downward",
            crossing_end_frame=end_frame,
            observed_frames=tuple(observed),
            reason="Sustained downward rim-relative movement.",
        )

    return insufficient(
        "Insufficient downward trajectory evidence.",
        observed,
    )
