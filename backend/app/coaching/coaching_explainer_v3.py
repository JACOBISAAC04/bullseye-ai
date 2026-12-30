"""Bullseye v3: detailed, evidence-limited coach explanations.

Reads a Phase 6.3 evidence report, validates via the existing CoachingDecisionEngine,
then expands each eligible practice focus into:
  WHERE to replay, WHAT to look for, WHY it matters, and HOW to practice.

This module does not infer makes/misses or diagnose form. Optional shot outcomes
must come from a separate trusted hoop-result evaluator, never Gemini.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from app.coaching.coaching_decision_engine import CoachingDecisionEngine

# Teaching aids, not player-specific diagnoses or evidence of ideal joint angles.
LESSONS = {
    "hip_loading": {
        "phase": "setup to upward movement",
        "where": "Pause early in the shot and watch your hips and knees as the ball begins to rise.",
        "why": "Compare whether the lower-body movement and ball movement have a repeatable rhythm.",
        "practice": "Rehearse three slow set-to-rise movements, then take three close-range shots with the same rhythm.",
        "spoken": (
            "First, replay your setup. Watch how your hips and knees move as the ball starts rising. "
            "Try three slow rehearsals, then three close-range shots with a consistent rhythm."
        ),
        "evidence_limit": "2D joint-angle changes do not prove poor loading or mistimed extension.",
    },
    "ball_setup": {
        "phase": "ball set position",
        "where": "Freeze the replay when the ball is at its set position, before release.",
        "why": "Check whether the shooting hand supports the ball from underneath and the guide hand remains to the side.",
        "practice": "Try five close-range set-and-hold repetitions and film the hands from a closer side angle.",
        "spoken": (
            "Next, freeze the ball at your set position. Check shooting-hand support underneath the ball "
            "and your guide hand at the side. Try five close-range set-and-hold reps; a closer view will help check your grip."
        ),
        "evidence_limit": "Ball-to-wrist pixels cannot establish palm, finger, or guide-hand contact.",
    },
    "ball_path": {
        "phase": "ball rising toward release",
        "where": "Watch the detected ball as it moves from the set position toward release.",
        "why": "Look for a consistent path across multiple attempts rather than one supposedly perfect arc.",
        "practice": "Take five short-range shots from the same camera view and compare the upward ball paths.",
        "spoken": (
            "Then follow the ball toward release. Look for a smooth, repeatable path rather than forcing a high release. "
            "Film five close-range attempts and compare their ball paths."
        ),
        "evidence_limit": "Detected 2D ball endpoints cannot establish a calibrated or ideal ball trajectory.",
    },
    "ground_balance": {
        "phase": "stance and preparation",
        "where": "At the start of the replay, look at your feet and how your body moves over your base.",
        "why": "The goal of this review is to notice stability and consistency across attempts, not grade balance from pixels.",
        "practice": "Record five close-range shots from a stable side camera, keeping both feet visible.",
        "spoken": (
            "At the start, check whether your stance stays steady through the rise. "
            "Film five close-range reps with both feet visible so you can compare them."
        ),
        "evidence_limit": "Hip-center displacement on screen is not a measurement of physical balance.",
    },
    "posture_setup": {
        "phase": "initial posture",
        "where": "Pause at the beginning of the shot and inspect torso position relative to hips.",
        "why": "Check for a repeatable setup across shots, without imposing a universal torso or hip angle.",
        "practice": "Hold the starting position for a beat, then take three close-range shots from the same view.",
        "spoken": (
            "Pause at your starting posture and compare your torso and hip setup across shots. "
            "Hold the set position for a beat, then try three close-range reps."
        ),
        "evidence_limit": "A 2D hip angle does not establish a correct torso posture.",
    },
    "individualized_feedback": {
        "phase": "setup and release",
        "where": "Freeze the recorded set and release phases and compare the visible body positions.",
        "why": "Differences between attempts can guide practice without assigning an unvalidated form score.",
        "practice": "Film five repetitions from the same camera position and compare corresponding phases.",
        "spoken": (
            "Compare your set and release positions from one shot to the next. "
            "Film five repetitions from the same spot, then review the differences."
        ),
        "evidence_limit": "Phase snapshots alone cannot diagnose an incorrect mechanic.",
    },
}

# These represent hypothetical / future trusted outcomes. The live Bullseye
# pipeline does not currently have a verified make/miss evaluator.
OUTCOMES = {"made", "missed", "unknown"}


def classify_shot_case(outcome: str, technique_status: str) -> str:
    """Classify independent axes; not a form detector.

    'confirmed_issue' is reserved for a FUTURE separately validated mechanic
    detector. The current builder never generates that status.
    """
    if outcome not in OUTCOMES:
        raise ValueError("Unsupported shot outcome")
    if technique_status not in (
        "confirmed_issue", "review_focus_only", "not_assessed"
    ):
        raise ValueError("Unsupported technique state")
    if technique_status == "confirmed_issue":
        return f"{outcome}_with_confirmed_issue"
    if technique_status == "review_focus_only":
        return f"{outcome}_needs_form_review"
    return f"{outcome}_form_not_assessed"


def _trusted_outcome(number: int, outcomes: dict | None) -> str:
    if outcomes is None or number not in outcomes:
        return "unknown"
    item = outcomes[number]
    if not isinstance(item, dict):
        raise ValueError("Outcome evidence must be an object")
    result = item.get("outcome")
    if result not in OUTCOMES:
        raise ValueError("Unrecognized outcome")
    if result != "unknown":
        if item.get("source") != "trusted_hoop_outcome_evaluator":
            raise ValueError("A make or miss requires a trusted hoop-outcome source")
        frames = item.get("evidence_frames")
        if (
            not isinstance(frames, list) or not frames
            or any(type(f) is not int or f <= 0 for f in frames)
        ):
            raise ValueError("A verified outcome must provide evidence frames")
    return result


def _outcome_sentence(outcome: str) -> str:
    if outcome == "made":
        return (
            "This attempt was classified as made by the shot-result evaluator. "
            "A basket going in does not prove the mechanics were sound."
        )
    if outcome == "missed":
        return (
            "This attempt was classified as missed by the shot-result evaluator. "
            "A miss alone does not prove your form was wrong."
        )
    return ""


def _compose(shot_number: int, focuses: list[dict], outcome: str,
             timing: str) -> str:
    if not focuses:
        if timing == "insufficient_for_reliable_timing":
            return (
                f"Let's review shot {shot_number}. I can't give a reliable technique "
                "assessment from this short preparation sequence. On your next clip, "
                "keep the whole setup, hands, release and ball flight visible in one "
                "continuous shot. That will help me show you exactly where to look."
            )
        return (
            f"Let's review shot {shot_number}. I don't have enough supported "
            "mechanics evidence to point to a specific problem. Film your setup, "
            "hands and release clearly, then compare a few attempts from the same camera angle."
        )
    lines = [f"Let's break down shot {shot_number}."]
    outcome_line = _outcome_sentence(outcome)
    if outcome_line:
        lines.append(outcome_line)
    for focus in focuses[:3]:
        lines.append(LESSONS[focus["principle_id"]]["spoken"])
    lines.append(
        "These are specific practice checkpoints, not confirmed mistakes from this camera view."
    )
    return " ".join(lines)


class DetailedCoachingExplainer:
    """Separate observed mechanics, review cues, and independently verified outcomes.

    The optional outcome mapping is INTERNAL ONLY. Do not expose it as an API user
    input; it belongs to a future validated hoop-crossing module.
    """

    def build(self, report: dict, *, verified_outcomes: dict | None = None,
              max_focus: int = 3) -> dict:
        if type(max_focus) is not int or not 1 <= max_focus <= 3:
            raise ValueError("max_focus must be 1, 2, or 3")
        if verified_outcomes is not None and not isinstance(verified_outcomes, dict):
            raise ValueError("verified_outcomes must be a mapping")
        decisions = CoachingDecisionEngine().generate(report, max_focus=max_focus)
        selected_numbers = {shot["shot_number"] for shot in decisions["shots"]}
        if verified_outcomes is not None and (
            any(type(k) is not int or k not in selected_numbers for k in verified_outcomes)
        ):
            raise ValueError("Outcome supplied for an unknown shot")

        shots = []
        for shot in decisions["shots"]:
            number = shot["shot_number"]
            outcome = _trusted_outcome(number, verified_outcomes)
            focuses = []
            for source_focus in shot["focuses"]:
                principle = source_focus["principle_id"]
                lesson = LESSONS[principle]
                focuses.append({
                    "principle_id": principle,
                    "title": source_focus["heading"],
                    "phase": lesson["phase"],
                    "where_to_look": lesson["where"],
                    "why_review": lesson["why"],
                    "practice_drill": lesson["practice"],
                    "evidence_limit": lesson["evidence_limit"],
                    "finding_status": "review_focus_only",
                    "confirmed_mistake": False,
                    "replay": copy.deepcopy(source_focus["replay"]),
                    "source_urls": copy.deepcopy(source_focus["source_urls"]),
                })
            narration = _compose(number, focuses, outcome, shot["timing_quality"])
            if len(narration) > 900:
                raise ValueError("Narration exceeds existing Gemini TTS length limit")
            shots.append({
                "shot_number": number,
                "replay": copy.deepcopy(shot["replay"]),
                "timing_quality": shot["timing_quality"],
                "shot_outcome": outcome,
                "outcome_verification": (
                    "verified_external_evidence" if outcome != "unknown"
                    else "not_assessed"
                ),
                "technique_assessment": (
                    "review_focus_only" if focuses else "not_assessed"
                ),
                "confirmed_mistakes": [],
                "outcome_form_case": classify_shot_case(
                    outcome, "review_focus_only" if focuses else "not_assessed"
                ),
                "focuses": focuses,
                "focus_count": len(focuses),
                "voice_script": narration,
                "spoken_word_count": len(narration.split()),
                "evidence_status": shot["evidence_status"],
            })
        return {
            "schema_version": "3.0",
            "method": "detailed_evidence_gated_coaching",
            "shot_count": decisions["shot_count"],
            "shots": shots,
            "verified_makes": sum(s["shot_outcome"] == "made" for s in shots),
            "verified_misses": sum(s["shot_outcome"] == "missed" for s in shots),
            "unknown_outcomes": sum(s["shot_outcome"] == "unknown" for s in shots),
            "confirmed_mistakes": 0,
            "intended_form_match": "not_assessed",
            "official_endorsement": False,
            "limitation": (
                "Shot outcome and technique are independent. A made shot can have "
                "technique problems; a miss does not prove one. This version only "
                "provides practice focuses, not validated personal mistake diagnoses."
            ),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = json.loads(args.input.read_text(encoding="utf-8"))
        result = DetailedCoachingExplainer().build(report)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError("Choose an unused output JSON path")
        args.output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    for shot in result["shots"]:
        print(f"Shot {shot['shot_number']}: {shot['focus_count']} detailed focuses; "
              f"{shot['spoken_word_count']} spoken words; outcome={shot['shot_outcome']}")
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
