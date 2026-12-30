"""Statistics derived only from independently verified shot outcomes.

This module does not infer makes or misses from 2D trajectory evidence.
"""

from collections import Counter


VALID_OUTCOMES = frozenset({"made", "missed", "unknown"})


def summarize_verified_shots(shots):
    """Return conservative shooting totals from shot records.

    A made/missed label requires:
      - verification.status == "verified"
      - verification.source == "human_review"
      - a nonempty reviewer identifier
      - valid evidence_start_frame and evidence_end_frame

    Unknown shots need no verification record.
    """
    if not isinstance(shots, list):
        raise ValueError("shots must be a list")

    counts = Counter()
    normalized = []
    used_numbers = set()

    for index, shot in enumerate(shots, 1):
        if not isinstance(shot, dict):
            raise ValueError("each shot must be a dictionary")

        number = shot.get("shot_number", index)

        if type(number) is not int or number < 1:
            raise ValueError("invalid shot number")

        if number in used_numbers:
            raise ValueError("duplicate shot number")

        used_numbers.add(number)

        outcome = shot.get("outcome", "unknown")

        if outcome not in VALID_OUTCOMES:
            raise ValueError("invalid shot outcome")

        if outcome != "unknown":
            verification = shot.get("verification")

            if not isinstance(verification, dict):
                raise ValueError("confirmed outcome requires verification")

            if (
                verification.get("status") != "verified"
                or verification.get("source") != "human_review"
            ):
                raise ValueError("outcome is not independently verified")

            reviewer = verification.get("reviewer")

            if not isinstance(reviewer, str) or not reviewer.strip():
                raise ValueError("verified outcome requires reviewer")

            start = verification.get("evidence_start_frame")
            end = verification.get("evidence_end_frame")

            if (
                type(start) is not int
                or type(end) is not int
                or start < 1
                or end < start
            ):
                raise ValueError("invalid verification evidence frames")

        counts[outcome] += 1
        normalized.append({
            "shot_number": number,
            "outcome": outcome,
            "verified": outcome != "unknown",
        })

    attempts = len(normalized)
    makes = counts["made"]
    misses = counts["missed"]
    unknown = counts["unknown"]
    classified = makes + misses

    assert attempts == makes + misses + unknown

    return {
        "shot_attempts": attempts,
        "made": makes,
        "missed": misses,
        "unknown": unknown,
        "classified_attempts": classified,
        "shooting_percentage": (
            round(100.0 * makes / classified, 2)
            if classified else None
        ),
        "shooting_percentage_basis": "verified_attempts_only",
        "all_attempts_classified": unknown == 0,
        "shots": normalized,
    }