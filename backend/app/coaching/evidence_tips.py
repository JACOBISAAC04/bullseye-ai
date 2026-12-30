"""Evidence-gated shooting tips (decision D4, owner gates 2026-12-16).

Reads a saved ``shooting_metrics.json`` and never re-runs a detector. A tip is
produced only when all of these hold:

* the angle was observed from pose landmarks in this video (never
  interpolated ball points; a missing angle is skipped, not estimated);
* it is compared with the player's own typical value: the median of the
  same metric over the player's shots with the same shooting arm in this
  video. The median is used instead of the mean so that with only 3 shots
  one bad pose reading cannot turn the good shots into tips;
* the deviation is greater than ``MIN_DEVIATION_DEGREES`` (5 degrees, above
  the 4.8 degree angle difference measured between Linux and Windows);
* the arm group has at least ``MIN_VALID_SHOTS`` (3) valid shots. With fewer
  valid shots there are no tips at all and the status is
  ``not_enough_shots``.

Tips are worded as suggestions about repeating the player's own usual
pattern. They never claim a universal ideal angle, never use the shot outcome
and carry a confidence label with the numbers behind it.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from app.coaching.coaching_decision_engine import write_json_atomic

SCHEMA_VERSION = "1.1"  # 1.1 (2026-12-16): suggestion_neutral for coaches
MIN_VALID_SHOTS = 3
MIN_DEVIATION_DEGREES = 5.0
ANGLE_NOISE_DEGREES = 4.8
MODERATE_MIN_SHOTS = 5
MODERATE_MIN_DEVIATION_DEGREES = 10.0
MODERATE_MAX_SPREAD_DEGREES = 5.0
NOT_ENOUGH_SHOTS_MESSAGE = (
    "Not enough shots for tips: at least 3 shots with the same shooting arm "
    "and measured angles are needed."
)

# metric id -> (phase key, angle key, label, lower wording, higher wording)
METRICS = (
    (
        "release_elbow_angle", "release", "elbow_angle",
        "Elbow extension at release",
        "your arm was less extended at release than on your other shots. "
        "You could try finishing with the fuller extension you used on them.",
        "your arm was more extended at release than on your other shots. "
        "You could check whether this release felt different and which one "
        "you want to repeat.",
    ),
    (
        "release_knee_angle", "release", "knee_angle",
        "Knee angle at release",
        "your knee was more bent at release than on your other shots. "
        "You could try extending your legs through the release as you did "
        "on them.",
        "your knee was straighter at release than on your other shots. "
        "You could check whether this shot felt different and which one you "
        "want to repeat.",
    ),
    (
        "set_elbow_angle", "set", "elbow_angle",
        "Elbow angle at the set point",
        "your elbow was more bent at the set point than on your other shots. "
        "You could try repeating your usual set position.",
        "your elbow was less bent at the set point than on your other shots. "
        "You could try repeating your usual set position.",
    ),
    (
        "set_knee_angle", "set", "knee_angle",
        "Knee bend at the set point",
        "your knees were more bent at the set point than on your other shots. "
        "You could try repeating your usual knee bend.",
        "your knees were less bent at the set point than on your other shots. "
        "You could try repeating your usual knee bend.",
    ),
)

# Same tips in the third person, for coaches reading a player's analysis
# (metric id -> (lower wording, higher wording)). No "you"/"your".
NEUTRAL_WORDING = {
    "release_elbow_angle": (
        "the arm was less extended at release than on the player's other "
        "shots. The player could try finishing with the fuller extension "
        "used on them.",
        "the arm was more extended at release than on the player's other "
        "shots. It may be worth checking which release the player wants to "
        "repeat.",
    ),
    "release_knee_angle": (
        "the knee was more bent at release than on the player's other shots. "
        "The player could try extending the legs through the release as on "
        "them.",
        "the knee was straighter at release than on the player's other shots. "
        "It may be worth checking which version the player wants to repeat.",
    ),
    "set_elbow_angle": (
        "the elbow was more bent at the set point than on the player's other "
        "shots. The player could try repeating the usual set position.",
        "the elbow was less bent at the set point than on the player's other "
        "shots. The player could try repeating the usual set position.",
    ),
    "set_knee_angle": (
        "the knees were more bent at the set point than on the player's other "
        "shots. The player could try repeating the usual knee bend.",
        "the knees were less bent at the set point than on the player's other "
        "shots. The player could try repeating the usual knee bend.",
    ),
}

LIMITATIONS = [
    "Tips compare each shot only with the same player's other shots in this "
    "video; they do not say what a correct or ideal angle is.",
    "Angles are 2D estimates from pose landmarks and depend on the camera "
    "angle; differences of about 5 degrees can come from measurement alone "
    "(4.8 degrees measured between platforms).",
    "Shot outcome (made/missed) is not used.",
    "Not validated against a coach's judgement.",
]


def _angle(value) -> float | None:
    """A finite angle in degrees, or None when it was not observed."""
    if type(value) not in (int, float):
        return None
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 180.0:
        return None
    return value


def _validate_shots(metrics: dict) -> list[dict]:
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be an object")
    shots = metrics.get("shots")
    if not isinstance(shots, list):
        raise ValueError("metrics.shots must be a list")
    seen = set()
    for shot in shots:
        if not isinstance(shot, dict):
            raise ValueError("each shot must be an object")
        number = shot.get("shot_number")
        if type(number) is not int or number < 1:
            raise ValueError("shot_number must be a positive integer")
        if number in seen:
            raise ValueError("duplicate shot_number")
        seen.add(number)
    return shots


def _observed_values(shot: dict) -> dict[str, float]:
    values = {}
    for metric_id, phase, key, *_ in METRICS:
        block = shot.get(phase)
        if isinstance(block, dict):
            value = _angle(block.get(key))
            if value is not None:
                values[metric_id] = value
    return values


def _confidence(count: int, deviation: float, spread: float) -> tuple[str, str]:
    if (
        count >= MODERATE_MIN_SHOTS
        and abs(deviation) >= MODERATE_MIN_DEVIATION_DEGREES
        and spread <= MODERATE_MAX_SPREAD_DEGREES
    ):
        return "moderate", (
            f"{count} shots compared; deviation at least "
            f"{MODERATE_MIN_DEVIATION_DEGREES:g} degrees; your other shots "
            f"vary by at most {MODERATE_MAX_SPREAD_DEGREES:g} degrees"
        )
    return "low", (
        f"{count} shots compared; 2D pose angles vary by about "
        f"{ANGLE_NOISE_DEGREES:g} degrees from measurement alone"
    )


def _std(values: list[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def build_tips(metrics: dict, job_id: str | None = None) -> dict:
    """Build the evidence-gated tips report from saved shooting metrics."""
    shots = _validate_shots(metrics)

    groups: dict[str, list[tuple[int, dict[str, float]]]] = {}
    for shot in shots:
        arm = shot.get("arm")
        if arm not in ("left", "right"):
            continue
        values = _observed_values(shot)
        if values:
            groups.setdefault(arm, []).append((shot["shot_number"], values))

    valid_groups = {
        arm: members for arm, members in groups.items()
        if len(members) >= MIN_VALID_SHOTS
    }
    valid_shot_count = max((len(m) for m in groups.values()), default=0)

    tips = []
    skipped = []
    for arm in sorted(valid_groups):
        members = valid_groups[arm]
        for metric_id, _phase, _key, label, lower, higher in METRICS:
            observed = [(n, v[metric_id]) for n, v in members if metric_id in v]
            if len(observed) < MIN_VALID_SHOTS:
                skipped.append({
                    "arm": arm,
                    "metric": metric_id,
                    "observed_shots": len(observed),
                    "reason": "fewer_than_min_valid_shots",
                })
                continue
            for number, value in observed:
                others = [v for n, v in observed if n != number]
                average = statistics.median(v for _, v in observed)
                deviation = value - average
                if abs(deviation) <= MIN_DEVIATION_DEGREES:
                    continue
                confidence, reason = _confidence(
                    len(observed), deviation, _std(others)
                )
                wording = lower if deviation < 0 else higher
                neutral = NEUTRAL_WORDING[metric_id][0 if deviation < 0 else 1]
                tips.append({
                    "shot_number": number,
                    "arm": arm,
                    "metric": metric_id,
                    "label": label,
                    "evidence": "observed_pose_angle",
                    "value_degrees": round(value, 1),
                    "own_median_degrees": round(average, 1),
                    "deviation_degrees": round(deviation, 1),
                    "compared_shot_numbers": sorted(
                        n for n, _ in observed if n != number
                    ),
                    "confidence": confidence,
                    "confidence_reason": reason,
                    "suggestion": (
                        f"Shot {number}: {label.lower()} was "
                        f"{value:.0f}° against your usual "
                        f"{average:.0f}° (median of your shots), so "
                        f"{wording}"
                    ),
                    "suggestion_neutral": (
                        f"Shot {number}: {label.lower()} was "
                        f"{value:.0f}° against the player's usual "
                        f"{average:.0f}° (median of their shots), so "
                        f"{neutral}"
                    ),
                })

    tips.sort(key=lambda t: (t["shot_number"], t["metric"]))
    enough = bool(valid_groups)
    return {
        "schema_version": SCHEMA_VERSION,
        "job_id": job_id,
        "status": "available" if enough else "not_enough_shots",
        "message": None if enough else NOT_ENOUGH_SHOTS_MESSAGE,
        "shot_count": len(shots),
        "valid_shot_count": valid_shot_count,
        "gates": {
            "min_valid_shots": MIN_VALID_SHOTS,
            "min_deviation_degrees": MIN_DEVIATION_DEGREES,
            "comparison": "median_of_own_shots_same_arm",
            "evidence": "observed_pose_angles_only",
        },
        "tip_count": len(tips),
        "tips": tips,
        "skipped_metrics": skipped,
        "corrections_generated": len(tips),
        "official_endorsement": False,
        "intended_form_match": "not_assessed",
        "shot_outcome_used": False,
        "limitations": list(LIMITATIONS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True,
                        help="shooting_metrics.json of one analysis")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        metrics = json.loads(args.input.read_text(encoding="utf-8"))
        report = build_tips(metrics, job_id=args.job_id)
        write_json_atomic(args.output, report, overwrite=args.overwrite)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Status: {report['status']} | valid shots: "
          f"{report['valid_shot_count']} | tips: {report['tip_count']}")
    for tip in report["tips"]:
        print(f"  [{tip['confidence']}] {tip['suggestion']}")
    print("Saved:", args.output.resolve())


if __name__ == "__main__":
    main()
