"""Declared shooting hand (owner request 2026-12-16).

Arm auto-detection picks the arm nearest the ball per shot and is wrong when
the shooting arm is the far, partly hidden one (video1: owner-verified right,
detected left on shots 1-3). When the uploader declares the shooting hand,
every shot's ``arm`` is set to it *after* shot detection, so shot detection
is unchanged and only the per-side angles (elbow, hip, knee), Phase 30
evidence, tips and the overlay follow the declared side. The detected arm per
shot is kept in the report for comparison.
"""

from __future__ import annotations

SHOOTING_HANDS = ("right", "left")
SCHEMA_VERSION = "1.0"


def validate_shooting_hand(value) -> str | None:
    """None (not declared) or one of SHOOTING_HANDS."""
    if value is None:
        return None
    if not isinstance(value, str) or value not in SHOOTING_HANDS:
        raise ValueError("shooting_hand must be 'right' or 'left'")
    return value


def apply_declared_hand(shots: list[dict], declared: str | None) -> dict:
    """Set every shot's ``arm`` to the declared hand (mutates ``shots``).

    Returns the report stored as ``shooting_metrics.json`` → ``shooting_hand``.
    """
    declared = validate_shooting_hand(declared)
    if not isinstance(shots, list) or not all(isinstance(s, dict) for s in shots):
        raise ValueError("shots must be a list of objects")
    detected = [
        {"shot_number": shot.get("shot_number"), "arm": shot.get("arm")}
        for shot in shots
    ]
    if declared is not None:
        for shot in shots:
            shot["arm"] = declared
    return {
        "schema_version": SCHEMA_VERSION,
        "value": declared,
        "source": "declared" if declared is not None else "auto_detected_per_shot",
        "auto_detected_arms": detected,
        "overridden_shots": (
            sum(1 for item in detected if item["arm"] != declared)
            if declared is not None else 0
        ),
        "limitations": [
            "A declared hand applies to every shot in the video.",
            "Shot detection does not use it; only per-side angles and the "
            "evidence built from them do.",
        ],
    }
