"""Read-only, player-friendly descriptions of validated shot reviews.

This module only formats evidence. It does not infer shot outcomes,
reconstruct trajectories, or alter observations.
"""

_STOP_EXPLANATIONS = {
    "low_confidence": (
        "Tracking stopped because the ball detection became unreliable."
    ),
    "excessive_gap": (
        "Tracking stopped because too many frames passed between "
        "reliable ball observations."
    ),
    "excessive_speed": (
        "Tracking stopped because the detected movement was too fast "
        "to treat as reliable continuity."
    ),
    "scene_cut": (
        "Tracking stopped at a scene change in the video."
    ),
    "missing_boundary_observation": (
        "Tracking could not continue because no reliable ball "
        "observation was available at the end of the shot."
    ),
    "lookahead_exhausted": (
        "Tracking reached the end of the permitted review window."
    ),
}


def build_player_shot_summary(review: dict) -> dict:
    """Format a validated review without changing it."""
    if not isinstance(review, dict):
        raise ValueError("Shot review must be an object")

    original = review.get("original_evidence")
    continuation = review.get("post_window_evidence")

    if not isinstance(original, dict) or not isinstance(
        continuation, dict
    ):
        raise ValueError("Missing shot evidence")

    number = review.get("shot_number")

    if type(number) is not int or number < 1:
        raise ValueError("Invalid shot number")

    if (
        review.get("schema_version") != "1.0"
        or review.get("outcome") != "unknown"
        or original.get("outcome") != "unknown"
        or continuation.get("outcome") != "unknown"
        or original.get("shot_number") != number
        or continuation.get("shot_number") != number
    ):
        raise ValueError("Inconsistent shot review")

    start = original.get("start_frame")
    release = original.get("release_frame")
    end = original.get("end_frame")

    if (
        any(type(value) is not int for value in (start, release, end))
        or not 1 <= start <= release <= end
        or continuation.get("original_end_frame") != end
    ):
        raise ValueError("Invalid original shot boundaries")

    frames = continuation.get("continuation_frames")

    if not isinstance(frames, list) or any(
        type(frame) is not int for frame in frames
    ):
        raise ValueError("Invalid continuation frames")

    if any(frame <= end for frame in frames):
        raise ValueError("Continuation overlaps original shot")

    if any(
        current <= previous
        for previous, current in zip(frames, frames[1:])
    ):
        raise ValueError("Continuation frames are not increasing")

    limit = continuation.get("maximum_inspected_frame")

    if type(limit) is not int or limit < end:
        raise ValueError("Invalid inspection limit")

    if any(frame > limit for frame in frames):
        raise ValueError("Continuation exceeds inspection limit")

    reason = continuation.get("stop_reason")

    if reason not in _STOP_EXPLANATIONS:
        raise ValueError("Unknown tracking stop reason")

    count = len(frames)

    if count:
        tracking_text = (
            f"Bullseye found {count} additional detector-observed "
            f"ball frame(s) after the original shot window. "
            "These observations are motion-compatible, not "
            "confirmed ball identity."
        )
    else:
        tracking_text = (
            "Bullseye could not establish a reliable continuation "
            "after the original shot window."
        )

    return {
        "schema_version": "1.0",
        "shot_number": number,
        "title": f"Shot #{number}",
        "outcome": "unknown",
        "outcome_label": "Outcome not confirmed",
        "start_frame": start,
        "release_frame": release,
        "end_frame": end,
        "additional_observed_frames": count,
        "last_additional_frame": frames[-1] if frames else None,
        "tracking_stop_reason": reason,
        "tracking_explanation": _STOP_EXPLANATIONS[reason],
        "summary": tracking_text,
        "limitation": (
            "Available 2D observations cannot confirm whether "
            "the basketball went in or missed."
        ),
    }
