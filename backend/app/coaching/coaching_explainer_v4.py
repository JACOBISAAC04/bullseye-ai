"""Bullseye v4: evidence-specific English coaching, not repeated topic templates.

Consumes the validated Phase 6.3 report and uses the existing v3 explanation
engine for validation/outcome safety. Spoken observations are constructed from
each shot's OWN measurement-backed card text. Missing evidence never becomes
a made-up technique correction.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from copy import deepcopy
from pathlib import Path

from app.coaching.coaching_explainer_v3 import DetailedCoachingExplainer

ANGLE = re.compile(
    r"Estimated (hip|knee|elbow) angle changed from ([0-9]+(?:\.[0-9]+)?)° "
    r"\(frame [0-9]+\) to ([0-9]+(?:\.[0-9]+)?)° \(frame [0-9]+\); "
    r"an endpoint difference of ([+-]?[0-9]+(?:\.[0-9]+)?)°"
)
WRIST = re.compile(
    r"Detected ball center was ([0-9]+(?:\.[0-9]+)?) image px from the wrist "
    r"at frame [0-9]+ and ([0-9]+(?:\.[0-9]+)?) image px at frame [0-9]+"
)
BALL = re.compile(
    r"Accepted ball-detector endpoint moved ([0-9]+(?:\.[0-9]+)?) px (left|right) "
    r"and ([0-9]+(?:\.[0-9]+)?) px (up|down) in the image"
)
HIP_CENTER = re.compile(
    r"Hip-center landmark moved ([0-9]+(?:\.[0-9]+)?) px (left|right) "
    r"and ([0-9]+(?:\.[0-9]+)?) px (up|down) in the image"
)

# One observation + one actionable REVIEW for each focus. No ideal angles or
# pass/fail thresholds. A descriptor like "small change" is not a form verdict.
DRILLS = {
    "hip_loading": (
        "Replay your setup and watch how your lower body coordinates with the "
        "ball. Try three slow set-to-rise rehearsals before close-range shots."
    ),
    "ball_setup": (
        "Freeze the ball at the set point. Check that your shooting hand is "
        "supporting it underneath and the guide hand stays beside it; try five "
        "set-and-hold reps."
    ),
    "ball_path": (
        "Replay the ball's path and compare five close-range shots filmed from "
        "the same angle. Look for a repeatable path."
    ),
    "ground_balance": (
        "Watch your feet and base during the setup. Compare several reps from "
        "one stable camera view."
    ),
    "posture_setup": (
        "Pause early and check your body position over your base. Compare your "
        "starting setup on several close-range attempts."
    ),
    "individualized_feedback": (
        "Compare your visible set and release positions across attempts filmed "
        "from the same camera position."
    ),
}


def _finite_number(raw: str) -> float | None:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def extract_observations(cards: list[dict]) -> dict:
    """Parse only recognized, formatted Phase 6 observations; no free-form LLM claims."""
    result: dict = {}
    for card in cards:
        if card.get("evidence_status") != "observed_2d_descriptive":
            continue
        pid = card.get("principle_id")
        text = card.get("observation_text", "")
        if not isinstance(text, str):
            continue
        if pid in ("hip_loading", "posture_setup"):
            angles = {}
            for part in ANGLE.finditer(text):
                key, raw_a, raw_b, raw_delta = part.groups()
                a, b, delta = map(_finite_number, (raw_a, raw_b, raw_delta))
                if None not in (a, b, delta) and 0 <= a <= 180 and 0 <= b <= 180 and abs((b - a) - delta) < 0.25:
                    angles[key] = delta
                    result.setdefault("angle_endpoints", {})[key] = {
                        "set": a,
                        "release": b,
                        "change": delta,
                    }
            if angles:
                result["angles"] = {**result.get("angles", {}), **angles}
        elif pid == "ball_setup":
            match = WRIST.search(text)
            if match:
                a, b = map(_finite_number, match.groups())
                if None not in (a, b) and 0 <= a < 100000 and 0 <= b < 100000:
                    result["wrist_distances"] = (a, b)
        elif pid == "ball_path":
            match = BALL.search(text)
            if match:
                x, direction_x, y, direction_y = match.groups()
                xx, yy = _finite_number(x), _finite_number(y)
                if xx is not None and yy is not None and xx < 100000 and yy < 100000:
                    result["ball_motion"] = (xx, direction_x, yy, direction_y)
        elif pid == "ground_balance":
            match = HIP_CENTER.search(text)
            if match:
                x, direction_x, y, direction_y = match.groups()
                xx, yy = _finite_number(x), _finite_number(y)
                if xx is not None and yy is not None and xx < 100000 and yy < 100000:
                    result["hip_center"] = (xx, direction_x, yy, direction_y)
    # The individualized diagnosis card provides elbow measurements
    # that the generic hip-loading card does not contain.
    for card in cards:
        if card.get("evidence_status") != "observed_2d_descriptive":
            continue
        if card.get("principle_id") != "individualized_feedback":
            continue

        text = card.get("observation_text", "")
        if not isinstance(text, str):
            continue

        match = re.search(
            r"set sample:\s*elbow angle\s*([0-9]+(?:\.[0-9]+)?)°"
            r".*?release sample:\s*elbow angle\s*([0-9]+(?:\.[0-9]+)?)°",
            text,
            re.DOTALL,
        )

        if match:
            start, end = map(float, match.groups())
            if 0 <= start <= 180 and 0 <= end <= 180:
                result.setdefault("angle_endpoints", {})["elbow"] = {
                    "set": start,
                    "release": end,
                    "change": end - start,
                }
    return result


def _movement(delta: float, name: str) -> str:
    """Describe 2D movement without declaring a technique error."""
    if delta >= 5:
        return f"your {name} straightened as you rose"
    if delta <= -5:
        return f"your {name} bent more during preparation"
    return f"your {name} changed very little"


def _evidence_line(principle: str, evidence: dict) -> tuple[str | None, str]:
    """Short, evidence-specific observations that leave room for drills."""
    if principle in ("hip_loading", "posture_setup"):
        angles = evidence.get("angles", {})
        hip = angles.get("hip")
        knee = angles.get("knee")

        if hip is not None and knee is not None and principle == "hip_loading":
            if abs(hip) > abs(knee) + 8:
                return (
                    f"On this shot, {_movement(hip, 'hip')}, while your "
                    "knee movement was smaller in this camera view.",
                    "hip_and_knee_2d",
                )
            if abs(knee) > abs(hip) + 8:
                return (
                    f"On this shot, {_movement(knee, 'knee')}, while your "
                    "hip movement was smaller in this camera view.",
                    "hip_and_knee_2d",
                )
            return (
                f"On this shot, {_movement(hip, 'hip')}, and "
                f"{_movement(knee, 'knee')}.",
                "hip_and_knee_2d",
            )

        if hip is not None:
            return (
                f"On this shot, {_movement(hip, 'hip')}.",
                "hip_2d",
            )
        return None, "no_parsable_angle_evidence"

    if principle == "ball_setup":
        distances = evidence.get("wrist_distances")
        if distances is None:
            return None, "no_parsable_ball_wrist_evidence"

        first, last = distances
        delta = last - first

        if delta < -4:
            change = "moved closer to your tracked wrist"
        elif delta > 4:
            change = "moved farther from your tracked wrist"
        else:
            change = "stayed about the same distance from your tracked wrist"

        return (
            f"The detected ball center {change} as you prepared "
            "to release. This does not verify your grip or finger placement.",
            "same_frame_ball_wrist_2d",
        )

    if principle == "ball_path":
        motion = evidence.get("ball_motion")
        if motion is None:
            return None, "no_parsable_ball_path_evidence"

        x, dx, y, dy = motion
        vertical = {"up": "upward", "down": "downward"}[dy]
        horizontal = {"left": "leftward", "right": "rightward"}[dx]

        if x < 1 and y >= 1:
            direction = f"mostly {vertical}"
        elif y < 1 and x >= 1:
            direction = f"mostly {horizontal}"
        elif x <= y / 3:
            direction = f"mostly {vertical}, with some {horizontal} movement"
        else:
            direction = f"{vertical} and {horizontal}"

        return (
            f"Before the estimated release, the detected ball "
            f"moved {direction} in this camera view.",
            "ball_endpoint_2d",
        )

    if principle == "ground_balance":
        motion = evidence.get("hip_center")
        if motion is None:
            return None, "no_parsable_hip_center_evidence"

        x, dx, y, dy = motion
        return (
            f"Your tracked hips moved {dx} and {dy} in the image. "
            "That alone does not prove a balance problem.",
            "hip_center_2d",
        )

    return None, "not_sufficient_to_describe_mechanics"


def _compose(shot: dict, evidence: dict) -> tuple[str, list[dict]]:
    number = shot["shot_number"]
    focuses = shot["focuses"]
    if not focuses:
        return shot["voice_script"], []
    lead = [f"Let's look closely at shot {number}."]
    outcome = shot["shot_outcome"]
    if outcome == "made":
        lead.append("This shot went in, but that does not automatically mean the technique was ideal.")
    elif outcome == "missed":
        lead.append("This shot missed, but one miss does not prove a technique error.")

    ending = "These are movement observations and practice checks, not confirmed form mistakes."
    selected: list[dict] = []
    spoken: list[str] = []

    # Reserve space for the shot-specific elbow observation.
    
    for focus in focuses[:3]:
        pid = focus["principle_id"]
        observation, basis = _evidence_line(pid, evidence)
        if not observation:
            # No personal measurement => do not recite a generic lesson.
            continue
        replay = focus["replay"]
        timestamp = replay.get("start_seconds")
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp):
            continue
        # Keep full observation and drill together, never truncate a sentence.
        addition = [observation, DRILLS[pid]]
        possible = " ".join(lead + spoken + addition + [ending])
        if len(possible) > 1100:
            continue
        spoken += addition
        selected.append({
            "principle_id": pid,
            "observation": observation,
            "evidence_basis": basis,
            "replay": deepcopy(replay),
        })

    if not selected:
        return " ".join(lead + [
            "The measured review topics don't establish enough specific movement "
            "details for personal coaching. Film a clear side view showing your "
            "hands, full preparation, and release.",
        ]), []
    return " ".join(lead + spoken + [ending]), selected

def _measurement_fingerprint(evidence: dict) -> tuple:
    """Compare measured values, not just rounded verbal descriptions."""

    endpoints = evidence.get("angle_endpoints", {})

    angle_values = tuple(
        (
            joint,
            round(values["set"], 1),
            round(values["release"], 1),
        )
        for joint, values in sorted(endpoints.items())
    )

    wrist = evidence.get("wrist_distances")
    ball = evidence.get("ball_motion")
    hip_center = evidence.get("hip_center")

    return (
        angle_values,
        tuple(round(v, 1) for v in wrist) if wrist else None,
        tuple(ball) if ball else None,
        tuple(hip_center) if hip_center else None,
    )
def build_elbow_comparison(current, previous):
    """Compare two observed elbow-angle sequences without grading form."""

    if not current or not previous:
        return None

    try:
        current_set = float(current["set"])
        current_release = float(current["release"])
        previous_set = float(previous["set"])
        previous_release = float(previous["release"])
    except (KeyError, TypeError, ValueError):
        return None

    import math

    values = (
        current_set, current_release,
        previous_set, previous_release,
    )

    if not all(math.isfinite(value) for value in values):
        return None

    current_change = current_release - current_set
    previous_change = previous_release - previous_set

    set_difference = current_set - previous_set
    movement_difference = current_change - previous_change

    if abs(set_difference) < 10 and abs(movement_difference) < 10:
        return None

    if set_difference <= -10:
        setup = "started with a more bent shooting elbow"
    elif set_difference >= 10:
        setup = "started with a straighter shooting elbow"
    else:
        setup = "started with a similar elbow position"

    if movement_difference >= 10:
        movement = "went through a larger angle change"
    elif movement_difference <= -10:
        movement = "went through a smaller angle change"
    else:
        movement = "went through a similar angle change"

    return (
        f"Compared with the previous shot, your shooting elbow "
        f"{setup} and {movement} before release. "
        "Replay both shots side by side to see how your arm "
        "coordinates with the rising ball. "
        "This difference alone does not establish a form mistake."
    )
class ShotSpecificCoachingExplainer:
    """Dynamic per-shot coaching using validated evidence (not fixed lesson speech)."""

    def build(self, report: dict, *, verified_outcomes: dict | None = None,
              max_focus: int = 3) -> dict:
        # Reuse v3's source, timing, outcome, and no-grade validation.
        result = DetailedCoachingExplainer().build(
            report, verified_outcomes=verified_outcomes, max_focus=max_focus
        )
        data = deepcopy(result)
        data["schema_version"] = "4.0"
        data["method"] = "evidence_specific_coaching_v4"
        if len(report["shots"]) != len(data["shots"]):
            raise ValueError("Source shot count mismatch")
        seen_descriptions = {}
        previous_elbow = None
        for source, shot in zip(report["shots"], data["shots"]):
            if source["shot_number"] != shot["shot_number"]:
                raise ValueError("Shot order mismatch")
            evidence = extract_observations(source["feedback_cards"])
            script, descriptions = _compose(shot, evidence)
            elbow = evidence.get("angle_endpoints", {}).get("elbow")

            if elbow and descriptions:
                start = elbow["set"]
                end = elbow["release"]
                change = end - start

                if change > 5:
                    movement = "extended"
                elif change < -5:
                    movement = "bent further"
                else:
                    movement = "changed very little"

                elbow_line = (
                    f"At the set position, your elbow measured about "
                    f"{start:.0f} degrees. Near release, it measured "
                    f"{end:.0f} degrees, so it {movement} during the shot. "
                    "Compare this arm movement with your other attempts."
                )

                ending = (
                    "These are movement observations and practice checks, "
                    "not confirmed form mistakes."
                )

                # Keep the original three focus observations and their
                # corresponding metadata. Do not remove a focus to make
                # space for elbow commentary.
                if script.endswith(ending):
                    base = script[:-len(ending)].rstrip()
                    candidate = f"{base} {elbow_line} {ending}"
                else:
                    candidate = f"{script} {elbow_line}"

                # Elbow narration is optional; never sacrifice existing
                # evidence-backed focuses or exceed the voice limit.
                if len(candidate) <= 1100:
                    script = candidate
            if previous_elbow is not None and elbow is not None and descriptions:
                comparison = build_elbow_comparison(elbow, previous_elbow)

                if comparison:
                    ending = (
                        "These are movement observations and practice checks, "
                        "not confirmed form mistakes."
                    )

                    # Replace optional elbow details with a more useful
                    # comparison. Preserve the three evidence topics.
                    elbow_start = script.find(
                        "At the set position, your elbow measured"
                    )

                    if elbow_start >= 0:
                        ending_start = script.rfind(ending)
                        if ending_start > elbow_start:
                            script = (
                                script[:elbow_start].rstrip()
                                + " " + ending
                            )

                    # Remove redundant drill wording, not observations.
                    shorten = {
                        "Replay your setup and watch how your lower body coordinates with the ball. "
                        "Try three slow set-to-rise rehearsals before close-range shots. ":
                        "Replay how your legs and ball rise together. ",

                        "Freeze the ball at the set point. Check that your shooting hand is supporting "
                        "it underneath and the guide hand stays beside it; try five set-and-hold reps. ":
                        "At the set point, check shooting-hand support underneath the ball and "
                        "the guide hand beside it. ",

                        "Replay the ball's path and compare five close-range shots filmed from "
                        "the same angle. Look for a repeatable path. ":
                        "Compare the ball path across five shots filmed from the same angle. ",
                    }

                    for old, new in shorten.items():
                        script = script.replace(old, new)

                    if script.endswith(ending):
                        base = script[:-len(ending)].rstrip()
                        candidate = f"{base} {comparison}"
                    else:
                        candidate = f"{script} {comparison}"

                    if len(candidate) <= 1100:
                        script = candidate

            if elbow is not None:
                previous_elbow = elbow

            shot["voice_script"] = script
            shot["spoken_word_count"] = len(script.split())
            shot["shot_specific_observations"] = descriptions
            shot["shot_specific_observation_count"] = len(descriptions)
            shot["narration_status"] = (
                "per_shot_observations" if descriptions else "insufficient_distinct_evidence"
            )
            # If both attempts produce the SAME broad evidence descriptions,
            # don't read the same lesson again. This does NOT claim that the
            # physical motions (or underlying numeric measurements) are equal.
            if descriptions:
                fingerprint = _measurement_fingerprint(evidence)
                if fingerprint in seen_descriptions:
                    prior = seen_descriptions[fingerprint]
                    shot["voice_script"] = (
                        f"Shot {shot['shot_number']} has the same broad movement "
                        f"descriptions as shot {prior}. That doesn't mean the "
                        "shots are identical; the current camera measurements "
                        "don't support a distinct personal correction. "
                        "Replay them side by side and check the setup, hands, "
                        "and ball path. A clearer continuous view may reveal "
                        "a meaningful difference."
                    )
                    shot["spoken_word_count"] = len(shot["voice_script"].split())
                    shot["narration_status"] = "indistinguishable_measured_evidence"
                else:
                    seen_descriptions[fingerprint] = shot["shot_number"]
        data["limitation"] = (
            "Shot-specific descriptions come from that shot's measured 2D observations. "
            "They do not prove mistakes, ideal mechanics, grip/contact, or shot outcomes. "
            "Similar shots may receive similar findings if the evidence is similar."
        )
        return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve() or args.output.exists():
        parser.error("Choose a new output JSON path")
    report = json.loads(args.input.read_text(encoding="utf-8"))
    data = ShotSpecificCoachingExplainer().build(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    for shot in data["shots"]:
        print(f"Shot {shot['shot_number']}: {shot['narration_status']} | "
              f"{shot['shot_specific_observation_count']} evidence-specific topics")
        print(shot["voice_script"])
        print()
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
