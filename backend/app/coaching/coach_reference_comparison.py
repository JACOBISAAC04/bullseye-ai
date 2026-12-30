"""Read-only comparison with coach-approved reference shot metrics.

Input must contain existing measured shot metrics from both videos.
This does not infer ideal angles, shot outcomes, or 3D biomechanics.
"""

import math
from copy import deepcopy

PHASES = ("set", "release", "follow_through")
ANGLES = ("elbow_angle", "hip_angle", "knee_angle")


def _number(value):
    if type(value) not in (int, float):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _shots(payload):
    if not isinstance(payload, dict):
        raise ValueError("Metrics payload must be an object")

    metrics = payload.get("metrics", payload)

    if not isinstance(metrics, dict):
        raise ValueError("Metrics must be an object")

    shots = metrics.get("shots")

    if not isinstance(shots, list):
        raise ValueError("Metrics must contain shots")

    numbers = set()

    for shot in shots:
        if not isinstance(shot, dict):
            raise ValueError("Invalid shot")

        number = shot.get("shot_number")

        if type(number) is not int or number < 1:
            raise ValueError("Invalid shot number")

        if number in numbers:
            raise ValueError("Duplicate shot number")

        numbers.add(number)

    return shots


def _angle(shot, phase, name):
    section = shot.get(phase)

    if not isinstance(section, dict):
        return None

    return _number(section.get(name))


def compare_coach_reference(
    player_metrics,
    reference_metrics,
    reference_shot_number,
    *,
    reference_approved=False,
):
    """Compare observed 2D angles against one approved reference shot."""
    if reference_approved is not True:
        raise ValueError(
            "Coach approval must be explicitly confirmed"
        )

    if (
        type(reference_shot_number) is not int
        or reference_shot_number < 1
    ):
        raise ValueError("Invalid reference shot number")

    player_shots = _shots(player_metrics)
    reference_shots = _shots(reference_metrics)

    selected = [
        shot for shot in reference_shots
        if shot["shot_number"] == reference_shot_number
    ]

    if not selected:
        raise ValueError("Reference shot not found")

    reference = selected[0]
    results = []

    for shot in player_shots:
        phases = {}

        for phase in PHASES:
            measurements = {}

            for angle_name in ANGLES:
                actual = _angle(shot, phase, angle_name)
                target = _angle(
                    reference, phase, angle_name
                )

                delta = (
                    round(actual - target, 3)
                    if actual is not None
                    and target is not None
                    else None
                )

                measurements[angle_name] = {
                    "player_degrees": actual,
                    "reference_degrees": target,
                    "difference_degrees": delta,
                    "comparable": delta is not None,
                }

            phases[phase] = measurements

        release = shot.get("release")
        release = release if isinstance(release, dict) else {}

        speed_px = _number(
            release.get("ball_velocity_pixels_per_second")
        )

        speed_m = _number(
            release.get("ball_velocity_meters_per_second")
        )

        results.append({
            "shot_number": shot["shot_number"],
            "shooting_arm": shot.get("arm"),
            "release_frame": shot.get("release_frame"),
            "outcome": "unknown",
            "phases": phases,
            "release_ball_speed": {
                "pixels_per_second": speed_px,
                "meters_per_second": speed_m,
                "physical_speed_requires_calibration": True,
            },
        })

    return {
        "schema_version": "1.0",
        "comparison_type": (
            "descriptive_2d_coach_approved_reference"
        ),
        "coach_approval_confirmed": True,
        "reference_shot_number": reference_shot_number,
        "player_shot_count": len(results),
        "made_count": None,
        "missed_count": None,
        "unconfirmed_count": len(results),
        "shots": results,
        "limitations": [
            "Reference approval is supplied by the user; "
            "the software cannot verify a coach's identity.",
            "Single-camera 2D angles are viewpoint-dependent.",
            "Comparisons require similar camera viewpoints "
            "and consistent joint-angle definitions.",
            "Angle differences do not prove incorrect form.",
            "Speed in meters per second is meaningful only "
            "when video scale is appropriately calibrated.",
            "Shot outcomes remain unknown without "
            "independent validation.",
            "No physical 3D trajectory is inferred.",
        ],
    }
