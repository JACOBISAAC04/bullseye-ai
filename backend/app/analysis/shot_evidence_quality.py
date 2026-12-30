"""Conservative per-shot evidence availability summary.

This reports which evidence sources are available, not the quality
of shooting technique, the correctness of form, or shot success.
Detector confidence must not be treated as assessment confidence.
"""

_OBSERVED = frozenset({"observed", "observed_descriptive_only"})

_KNOWN_UNAVAILABLE = frozenset({
    "not_assessed",
    "not_visible",
    "insufficient_evidence",
})

_EVIDENCE_KEYS = (
    "trajectory_2d",
    "follow_through_2d",
    "support_thumb_evidence",
    "shooting_finger_evidence",
    "support_arm_evidence",
    "support_hand_ball_evidence",
    "setup_to_release_body_2d",
    "release_to_end_body_2d",
)


def _source_status(value, *, metric=False):
    """Unknown, missing or malformed statuses never count as observed."""
    if not isinstance(value, dict):
        return "insufficient_evidence"

    key = "state" if metric else "status"
    status = value.get(key)
    if not isinstance(status, str):
        return "insufficient_evidence"

    if status in _OBSERVED:
        return status

    if status in _KNOWN_UNAVAILABLE:
        return status

    return "insufficient_evidence"


def summarize_shot_evidence(shot):
    """Summarize reported evidence availability without inferring results.

    Counts describe only the supplied sources. They are not a
    confidence percentage, shooting score, or calibrated reliability
    estimate. This function does not mutate the shot.
    """
    if not isinstance(shot, dict):
        raise ValueError("Shot must be a dictionary")

    sources = {}

    mechanics = shot.get("mechanics")
    if isinstance(mechanics, dict):
        metrics = mechanics.get("metrics")
        if isinstance(metrics, dict):
            for name, metric in metrics.items():
                if isinstance(name, str):
                    sources[name] = _source_status(metric, metric=True)

    for name in _EVIDENCE_KEYS:
        if name in shot:
            sources[name] = _source_status(shot[name])

    observed_count = sum(
        status in _OBSERVED for status in sources.values()
    )
    total_count = len(sources)

    if observed_count == 0:
        status = "insufficient_evidence"
    elif observed_count == total_count:
        status = "all_sources_observed"
    else:
        status = "partial_evidence"

    return {
        "status": status,
        "observed_count": observed_count,
        "unavailable_count": total_count - observed_count,
        "total_count": total_count,
        "sources": sources,
        "limitations": (
            "Counts reflect reported observation availability only; "
            "they do not establish shooting technique quality, "
            "physical mechanics, shot success, or calibrated certainty."
        ),
    }