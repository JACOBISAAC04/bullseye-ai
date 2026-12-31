"""Bullseye: evidence-gated basketball coaching decision engine.

Consumes a *validated* Phase 6 evidence-enriched feedback report.
Emits practice/replay focuses, never player-specific mistake diagnoses.
No Gemini, detector, model, reference-site access or paid API call.

From backend:
    python -m app.coaching.coaching_decision_engine \
      --input data/analyzed/phase6_evidence_feedback_video3.json \
      --output data/analyzed/phase6_coaching_decisions_video3.json
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path

from app.coaching.english_voice import EnglishVoiceCoaching

# Keep IDs aligned with existing Phase 5/6 assessed principle IDs.
# Each statement is a review/practice focus, NOT a finding of an error.
# Published sources attached to the input provide context only; they do not
# validate any player-specific correction or a new coaching threshold.
FOCUSES = {
    "hip_loading": {
        "heading": "Coordinate your setup and rise",
        "cue": (
            "On your next practice rep, check how your hips and knees prepare "
            "before you rise. Review whether that movement feels connected to "
            "the ball moving upward."
        ),
        "voice_line": (
            "As a practice focus, watch how your hips and knees prepare "
            "before you rise."
        ),
        "what_is_not_known": (
            "Two-dimensional endpoint angles cannot show that hip loading "
            "was incorrect or that the ball and legs were mistimed."
        ),
        "requires_additional_view": False,
    },
    "ball_setup": {
        "heading": "Review shooting-hand support",
        "cue": (
            "At the set position, check whether your shooting hand supports "
            "the ball from underneath, with the guide hand to the side. "
            "A closer view is needed to judge actual hand placement."
        ),
        "voice_line": (
            "Also check your shooting-hand support under the ball at the set "
            "position; this video does not verify your grip."
        ),
        "what_is_not_known": (
            "Ball-center and wrist pixels do not prove palm location, finger "
            "contact, guide-hand pressure, or a thumb flick. No hand-placement "
            "error has been detected."
        ),
        "requires_additional_view": True,
    },
    "ball_path": {
        "heading": "Watch the ball pathway toward release",
        "cue": (
            "Replay the ball's movement from the set position toward release. "
            "Look for repeatability across shots rather than assuming that "
            "the detected endpoints describe its full path."
        ),
        "voice_line": (
            "Replay the ball as it rises toward release, then compare the "
            "movement with your other shots."
        ),
        "what_is_not_known": (
            "Observed ball-detector endpoints do not provide a calibrated "
            "flight arc or establish an ideal release trajectory."
        ),
        "requires_additional_view": False,
    },
    "ground_balance": {
        "heading": "Review your base during setup",
        "cue": (
            "Watch where your hips move relative to your feet during setup. "
            "Aim for a repeatable base while shooting, without using pixel "
            "movement alone to decide whether you were off balance."
        ),
        "voice_line": (
            "Check that your base feels steady as you rise."
        ),
        "what_is_not_known": (
            "Image-plane hip-center displacement cannot determine balance, "
            "foot pressure, lean, or physical body displacement."
        ),
        "requires_additional_view": False,
    },
    "posture_setup": {
        "heading": "Review your initial posture",
        "cue": (
            "Pause near the beginning of the shot and check your torso "
            "position and hip alignment. The recorded hip-angle change is "
            "only a prompt to inspect, not proof of faulty posture."
        ),
        "voice_line": (
            "Pause during setup and check your starting posture."
        ),
        "what_is_not_known": (
            "An estimated 2D hip-angle difference does not identify "
            "incorrect torso posture or an ideal alignment."
        ),
        "requires_additional_view": False,
    },
    "individualized_feedback": {
        "heading": "Compare setup and release positions",
        "cue": (
            "Compare your recorded setup and release poses with another "
            "attempt filmed from the same view. Use the differences as "
            "questions for review, not automatic pass-or-fail scores."
        ),
        "voice_line": (
            "Compare the setup and release frames with another attempt."
        ),
        "what_is_not_known": (
            "Single-camera phase-snapshot angles are not a mechanical "
            "diagnosis or a validated ideal-form reference."
        ),
        "requires_additional_view": False,
    },
}

PRIORITY = (
    "hip_loading",
    "ball_setup",
    "ball_path",
    "ground_balance",
    "posture_setup",
    "individualized_feedback",
)


def _positive_focus_cap(value: int) -> int:
    if type(value) is not int or not 1 <= value <= 6:
        raise ValueError("max_focus must be an integer from 1 to 6")
    return value


def _validate_source_report(report: dict) -> None:
    # This existing Phase 6 validator ensures timing, frame/FPS consistency,
    # source URL safety, no fake endorsements, no grading, no corrections,
    # supported measurement card types, and contiguous shot numbering.
    EnglishVoiceCoaching().build(report)
    if report.get("evidence_explanations_version") is None:
        raise ValueError("Expected Phase 6.3 evidence-enriched input")
    for shot in report["shots"]:
        explanation = shot.get("evidence_explanation")
        if not isinstance(explanation, dict):
            raise ValueError("Missing shot evidence explanation")
        expected = (
            "descriptive_reviews_available"
            if shot["feedback_cards"] else None
        )
        if expected and explanation.get("status") != expected:
            raise ValueError("Shot evidence does not authorize review focuses")
        if not expected and explanation.get("status") not in (
            "insufficient_timing_evidence",
            "no_eligible_measured_reviews",
        ):
            raise ValueError("Missing or invalid no-review evidence status")
        for card in shot["feedback_cards"]:
            e = card.get("evidence_explanation")
            if not isinstance(e, dict) or (
                e.get("status") != "measured_descriptive_only"
                or e.get("can_recommend_correction") is not False
                or e.get("can_grade_form") is not False
            ):
                raise ValueError("Card cannot authorize a technique correction")


def _script(shot_number: int, decisions: list[dict], quality: str) -> str:
    if not decisions:
        if quality == "insufficient_for_reliable_timing":
            return (
                f"Shot {shot_number}. I need a clearer view of your full "
                "shooting preparation before offering a detailed review. "
                "Try filming your setup and release in one continuous view."
            )
        return (
            f"Shot {shot_number}. There are no eligible evidence-backed "
            "coaching focuses for this attempt. Replay your shot, but do "
            "not interpret the missing feedback as a technique mistake."
        )
    lines = [f"Let's review shot {shot_number}."]
    # Speak up to two distinct focuses; the complete list stays on screen.
    for item in decisions[:2]:
        lines.append(FOCUSES[item["principle_id"]]["voice_line"])
    lines.append("These are practice focuses, not confirmed shooting mistakes.")
    text = " ".join(lines)
    if len(text.split()) > 85:
        raise ValueError("Coaching script too long")
    return text


class CoachingDecisionEngine:
    """Create conservative, replay-linked practice focuses.

    Only produces 'review_focus' decisions. It contains NO rule for labeling
    an observed angle or hand position as objectively incorrect.
    """

    def generate(self, report: dict, *, max_focus: int = 3) -> dict:
        _positive_focus_cap(max_focus)
        _validate_source_report(report)

        result = {
            "schema_version": "1.0",
            "method": "evidence_gated_coaching_focus_v1",
            "shot_count": report["shot_count"],
            "fps": report["fps"],
            "frame_origin": report["frame_origin"],
            "video_url": report.get("video_url"),
            "shots": [],
            "practice_focus_count": 0,
            "confirmed_mistakes": 0,
            "intended_form_match": "not_assessed",
            "corrections_generated": 0,
            "made_shots": "not_assessed",
            "missed_shots": "not_assessed",
            "official_endorsement": False,
            "policy": (
                "Coaching cues are replay/practice focuses, not proven flaws. "
                "They do not represent verified body, hand, or ideal-trajectory targets."
            ),
        }
        for shot in report["shots"]:
            by_id = {c["principle_id"]: c for c in shot["feedback_cards"]}
            selected: list[dict] = []
            for principle_id in PRIORITY:
                if len(selected) >= max_focus:
                    break
                card = by_id.get(principle_id)
                if not card:
                    continue
                template = FOCUSES[principle_id]
                selected.append({
                    "principle_id": principle_id,
                    "heading": template["heading"],
                    "finding_status": "review_focus_only",
                    "confirmed_mistake": False,
                    "coaching_cue": template["cue"],
                    "what_is_not_known": template["what_is_not_known"],
                    "requires_additional_view": template["requires_additional_view"],
                    "evidence_kind": "observed_2d_descriptive",
                    "source_support": "published_context_not_player_specific_validation",
                    "source_urls": deepcopy(card["source_urls"]),
                    "replay": deepcopy(card["replay"]),
                    "measurement_count": card["measurement_count"],
                })

            result["practice_focus_count"] += len(selected)
            result["shots"].append({
                "shot_number": shot["shot_number"],
                "arm": shot.get("arm"),
                "replay": deepcopy(shot["replay"]),
                "timing_quality": shot["timing_quality"],
                "evidence_status": shot["evidence_explanation"]["status"],
                "focuses": selected,
                "focus_count": len(selected),
                "confirmed_mistakes": 0,
                "finding_status": (
                    "practice_review_available" if selected
                    else "insufficient_or_unqualified_evidence"
                ),
                "voice_script": _script(
                    shot["shot_number"], selected, shot["timing_quality"]
                ),
                "intended_form_match": "not_assessed",
            })
        return result


def write_json_atomic(path: Path, data: dict, *, overwrite: bool = False,
                      compact: bool = False) -> None:
    """Safely write one complete report without replacing an existing file."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=None if compact else 2, allow_nan=False)
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent,
            prefix="._coaching_", suffix=".json", delete=False
        ) as temp:
            name = temp.name
            temp.write(content)
        os.replace(name, path)
        name = None
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-focus", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        report = json.loads(args.input.read_text(encoding="utf-8"))
        result = CoachingDecisionEngine().generate(
            report, max_focus=args.max_focus
        )
        write_json_atomic(args.output, result, overwrite=args.overwrite)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(
        f"Shots: {result['shot_count']} | "
        f"Practice focuses: {result['practice_focus_count']} | "
        "Confirmed mistakes: 0 | Made/missed: not assessed"
    )
    for shot in result["shots"]:
        print(
            f"Shot {shot['shot_number']}: {shot['focus_count']} focuses; "
            f"evidence: {shot['evidence_status']}"
        )
    print("Saved:", args.output.resolve())


if __name__ == "__main__":
    main()
