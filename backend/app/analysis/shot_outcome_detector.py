"""
Conservative shot-outcome evidence analysis.

Phase 10, version 0.1:
- Validates persisted observation data.
- Aligns 1-based ball frames with 0-based hoop arrays.
- Filters low-confidence and implausible ball observations.
- Returns UNKNOWN until rim-crossing logic is validated.

Human ground truth must never be used to generate predictions.
"""

import math
from dataclasses import dataclass
from typing import Literal

from app.analysis.rim_crossing_evidence import (
    RimCrossingEvidence,
    detect_rim_crossings,
)
from app.analysis.post_crossing_trajectory import (
    PostCrossingEvidence,
    analyze_post_crossing,
)


Outcome = Literal["made", "missed", "unknown"]


@dataclass(frozen=True)
class OutcomeResult:
    outcome: Outcome
    reason: str
    accepted_ball_frames: tuple[int, ...]
    rejected_ball_frames: tuple[int, ...]
    paired_frame_count: int
    track_segments: tuple[tuple[int, ...], ...] = ()
    rim_crossings: tuple[RimCrossingEvidence, ...] = ()
    post_crossing_evidence: tuple[PostCrossingEvidence, ...] = ()


class ShotOutcomeDetector:
    def __init__(
        self,
        min_ball_confidence: float = 0.5,
        max_ball_speed_px_per_frame: float = 65.0,
        max_continuity_gap_frames: int = 3,
    ):
        if not 0 <= min_ball_confidence <= 1:
            raise ValueError(
                "min_ball_confidence must be between 0 and 1"
            )

        if max_ball_speed_px_per_frame <= 0:
            raise ValueError(
                "max_ball_speed_px_per_frame must be positive"
            )

        if max_continuity_gap_frames < 1:
            raise ValueError(
                "max_continuity_gap_frames must be at least 1"
            )

        self.min_ball_confidence = min_ball_confidence
        self.max_ball_speed_px_per_frame = (
            max_ball_speed_px_per_frame
        )
        self.max_continuity_gap_frames = (
            max_continuity_gap_frames
        )

    @staticmethod
    def _valid_ball(position):
        if not isinstance(position, dict):
            return False

        frame = position.get("frame")

        if type(frame) is not int or frame < 1:
            return False

        try:
            x = float(position["x"])
            y = float(position["y"])
            confidence = float(position["confidence"])
        except (KeyError, TypeError, ValueError):
            return False

        return (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(confidence)
            and 0 <= confidence <= 1
        )

    @staticmethod
    def _valid_hoop(box):
        if not isinstance(box, dict):
            return False

        try:
            values = [
                float(box[key])
                for key in ("x", "y", "w", "h")
            ]
        except (KeyError, TypeError, ValueError):
            return False

        return (
            all(math.isfinite(value) for value in values)
            and values[2] > 0
            and values[3] > 0
        )

    def analyze(
        self,
        ball_data: dict,
        hoop_data: dict,
        start_frame: int,
        end_frame: int,
    ) -> OutcomeResult:
        if type(start_frame) is not int:
            raise ValueError("start_frame must be an integer")

        if type(end_frame) is not int:
            raise ValueError("end_frame must be an integer")

        if start_frame < 1 or end_frame < start_frame:
            raise ValueError("Invalid frame window")

        if not isinstance(ball_data, dict):
            raise ValueError("ball_data must be a dictionary")

        if not isinstance(hoop_data, dict):
            raise ValueError("hoop_data must be a dictionary")

        positions = ball_data.get("ball_positions")
        rim_frames = hoop_data.get("rim_frames")

        if not isinstance(positions, list):
            raise ValueError("ball_positions must be a list")

        if not isinstance(rim_frames, list):
            raise ValueError("rim_frames must be a list")

        if end_frame > len(rim_frames):
            raise ValueError(
                "Frame window exceeds hoop observation length"
            )

        # Deduplicate by frame, preferring higher confidence.
        candidates = {}

        for position in positions:
            if not self._valid_ball(position):
                continue

            frame = position["frame"]

            if not start_frame <= frame <= end_frame:
                continue

            if (
                float(position["confidence"])
                < self.min_ball_confidence
            ):
                continue

            previous = candidates.get(frame)

            if (
                previous is None
                or float(position["confidence"])
                > float(previous["confidence"])
            ):
                candidates[frame] = position

        accepted = []
        rejected = []
        segments = []
        current_segment = []
        previous = None
        pending = []

        def motion_is_valid(first, second):
            gap = second["frame"] - first["frame"]

            if gap <= 0:
                return False

            if gap > self.max_continuity_gap_frames:
                return False

            distance = math.hypot(
                float(second["x"]) - float(first["x"]),
                float(second["y"]) - float(first["y"]),
            )

            return (
                distance / gap
                <= self.max_ball_speed_px_per_frame
            )

        for frame in sorted(candidates):
            position = candidates[frame]

            if pending:
                pending_last = pending[-1]

                if motion_is_valid(pending_last, position):
                    if current_segment:
                        segments.append(tuple(current_segment))
                        current_segment = []

                    for pending_position in pending:
                        pending_frame = pending_position["frame"]
                        accepted.append(pending_frame)
                        current_segment.append(pending_frame)

                    accepted.append(frame)
                    current_segment.append(frame)
                    previous = position
                    pending = []
                    continue

                rejected.extend(
                    item["frame"] for item in pending
                )
                pending = []

            if previous is None:
                accepted.append(frame)
                current_segment.append(frame)
                previous = position
                continue

            gap = frame - previous["frame"]

            if gap > self.max_continuity_gap_frames:
                if current_segment:
                    segments.append(tuple(current_segment))
                    current_segment = []

                accepted.append(frame)
                current_segment.append(frame)
                previous = position
                continue

            if motion_is_valid(previous, position):
                accepted.append(frame)
                current_segment.append(frame)
                previous = position
                continue

            pending = [position]

        if pending:
            rejected.extend(
                item["frame"] for item in pending
            )

        if current_segment:
            segments.append(tuple(current_segment))

        rejected.sort()

        paired = sum(
            self._valid_hoop(rim_frames[frame - 1])
            for frame in accepted
        )

        # Only observations accepted by motion filtering may
        # contribute to rim-crossing and trajectory evidence.
        accepted_positions = [
            candidates[frame]
            for frame in accepted
        ]

        confirmed_segments = tuple(segments)

        rim_crossings = detect_rim_crossings(
            accepted_positions,
            rim_frames,
            confirmed_segments,
            max_continuity_gap_frames=(
                self.max_continuity_gap_frames
            ),
        )

        post_crossing_evidence = tuple(
            analyze_post_crossing(
                accepted_positions,
                rim_frames,
                confirmed_segments,
                crossing,
                max_continuity_gap_frames=(
                    self.max_continuity_gap_frames
                ),
            )
            for crossing in rim_crossings
        )

        return OutcomeResult(
            outcome="unknown",
            reason=(
                "Candidate rim crossings and post-crossing "
                "trajectory are supporting 2D evidence only; "
                "automatic outcome withheld."
            ),
            accepted_ball_frames=tuple(accepted),
            rejected_ball_frames=tuple(rejected),
            paired_frame_count=paired,
            track_segments=confirmed_segments,
            rim_crossings=rim_crossings,
            post_crossing_evidence=post_crossing_evidence,
        )
