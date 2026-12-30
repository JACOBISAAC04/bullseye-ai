"""Conservative, read-only post-shot-window evidence diagnostics.

Motion compatibility is not proof of ball identity or shot outcome.
This module never extends persisted shot windows or predicts makes/misses.
"""

from __future__ import annotations

import math

from app.analysis.shot_outcome_detector import ShotOutcomeDetector


def _direct_observation(item):
    if not isinstance(item, dict):
        return False

    if (
        item.get("source") != "BallAnalyzer"
        or item.get("provenance") != "direct_detector_output"
        or item.get("accepted_by_existing_outlier_filter") is not True
        or item.get("interpolated") is not False
    ):
        return False

    try:
        frame = item["frame"]
        x = float(item["x"])
        y = float(item["y"])
        confidence = float(item["confidence"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False

    return (
        type(frame) is int
        and frame >= 1
        and all(math.isfinite(v) for v in (x, y, confidence))
        and 0.0 <= confidence <= 1.0
    )


class ShotNotFoundError(ValueError):
    """Requested shot does not exist in validated reports."""


def collect_post_window_evidence(
    ball_report: dict,
    hoop_report: dict,
    shot_number: int,
    max_lookahead_frames: int = 30,
) -> dict:
    """Inspect direct observations after a shot without modifying inputs.

    A continuity failure terminates this diagnostic permanently.
    No candidate continuation is treated as confirmed ball identity.
    """
    if (
        type(max_lookahead_frames) is not int
        or max_lookahead_frames < 0
    ):
        raise ValueError(
            "max_lookahead_frames must be a nonnegative integer"
        )

    if not isinstance(ball_report, dict) or not isinstance(
        hoop_report, dict
    ):
        raise ValueError("reports must be dictionaries")

    if (
        ball_report.get("schema_version") != "1.0"
        or hoop_report.get("schema_version") != "1.0"
    ):
        raise ValueError("unsupported observation schema")

    total = ball_report.get("total_frames")

    if type(total) is not int or total < 1:
        raise ValueError("invalid total_frames")

    if hoop_report.get("total_frames") != total:
        raise ValueError("report frame counts differ")

    cuts = hoop_report.get("scene_cuts")

    if (
        not isinstance(cuts, list)
        or len(cuts) != total
        or any(type(flag) is not bool for flag in cuts)
        or cuts[0]
    ):
        raise ValueError("invalid scene_cuts")

    shots = ball_report.get("shots")
    positions = ball_report.get("ball_positions")

    if not isinstance(shots, list) or not isinstance(
        positions, list
    ):
        raise ValueError("invalid shot or ball observations")

    validated_shots = []
    used_numbers = set()
    used_windows = []

    for shot in shots:
        if not isinstance(shot, dict):
            raise ValueError("invalid shot")

        number = shot.get("shot_number")
        start = shot.get("start_frame")
        release = shot.get("release_frame")
        shot_end = shot.get("end_frame")

        if (
            type(number) is not int
            or number < 1
            or number in used_numbers
            or any(
                type(value) is not int
                for value in (start, release, shot_end)
            )
            or not 1 <= start <= release <= shot_end <= total
        ):
            raise ValueError("invalid shot boundaries")

        if any(
            start <= existing_end and existing_start <= shot_end
            for existing_start, existing_end in used_windows
        ):
            raise ValueError("overlapping shot windows")

        used_numbers.add(number)
        used_windows.append((start, shot_end))
        validated_shots.append(shot)

    matching = [
        shot
        for shot in validated_shots
        if shot["shot_number"] == shot_number
    ]

    if len(matching) != 1:
        raise ShotNotFoundError(
            "shot_number must identify exactly one shot"
        )

    shot = matching[0]
    end = shot["end_frame"]

    next_start = min(
        (
            other["start_frame"]
            for other in validated_shots
            if other["start_frame"] > end
        ),
        default=total + 1,
    )

    limit = min(
        end + max_lookahead_frames,
        total,
        next_start - 1,
    )

    by_frame = {}

    for item in positions:
        if not isinstance(item, dict):
            raise ValueError("invalid ball observation")

        frame = item.get("frame")

        if type(frame) is not int or not 1 <= frame <= total:
            raise ValueError("invalid ball observation frame")

        if frame in by_frame:
            raise ValueError("duplicate ball observation frame")

        if not _direct_observation(item):
            raise ValueError(
                "invalid or untrusted ball observation"
            )

        by_frame[frame] = item

    result = {
        "shot_number": shot_number,
        "original_end_frame": end,
        "maximum_inspected_frame": limit,
        "continuation_frames": [],
        "stop_reason": "lookahead_exhausted",
        "outcome": "unknown",
        "evidence_type": "exploratory_motion_compatible_continuation",
    }

    previous = by_frame.get(end)

    if previous is None or not _direct_observation(previous):
        result["stop_reason"] = "missing_boundary_observation"
        return result

    detector = ShotOutcomeDetector()

    if float(previous["confidence"]) < detector.min_ball_confidence:
        result["stop_reason"] = "low_confidence"
        return result

    for frame in range(end + 1, limit + 1):
        current = by_frame.get(frame)

        if current is None:
            continue

        gap = frame - previous["frame"]

        # A scene cut at 1-based frame k is stored at cuts[k - 1].
        # Include the current observation's scene-cut flag.
        if any(cuts[index] for index in range(
            previous["frame"], frame
        )):
            result["stop_reason"] = "scene_cut"
            break

        if gap > detector.max_continuity_gap_frames:
            result["stop_reason"] = "excessive_gap"
            break

        if not _direct_observation(current):
            result["stop_reason"] = "invalid_provenance"
            break

        if float(current["confidence"]) < detector.min_ball_confidence:
            result["stop_reason"] = "low_confidence"
            break

        distance = math.hypot(
            float(current["x"]) - float(previous["x"]),
            float(current["y"]) - float(previous["y"]),
        )

        speed = distance / gap

        if speed > detector.max_ball_speed_px_per_frame:
            result["stop_reason"] = "excessive_speed"
            break

        result["continuation_frames"].append(frame)
        previous = current

    return result
