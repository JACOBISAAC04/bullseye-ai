"""Tests for evidence-gated Bullseye coaching focuses (no invented errors)."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

from app.coaching.coaching_decision_engine import (
    CoachingDecisionEngine, write_json_atomic,
)
from app.coaching.player_evidence_explanations import PlayerEvidenceExplainer
from test_player_evidence_explanations import make_report


def evidence_report():
    return PlayerEvidenceExplainer().enrich(make_report())


class CoachingDecisionTests(unittest.TestCase):
    def setUp(self):
        self.report = evidence_report()
        self.engine = CoachingDecisionEngine()

    def build(self, report=None, **kwargs):
        return self.engine.generate(
            self.report if report is None else report, **kwargs
        )

    def test_video3_example_two_shots(self):
        result = self.build()
        self.assertEqual(result["shot_count"], 2)
        self.assertEqual([s["focus_count"] for s in result["shots"]], [0, 3])

    def test_practice_priorities(self):
        focuses = self.build()["shots"][1]["focuses"]
        self.assertEqual(
            [x["principle_id"] for x in focuses],
            ["hip_loading", "ball_setup", "ball_path"],
        )

    def test_hand_check_never_claims_contact(self):
        focus = self.build()["shots"][1]["focuses"][1]
        self.assertIn("underneath", focus["coaching_cue"])
        self.assertIn("closer view", focus["coaching_cue"])
        self.assertIn("do not prove", focus["what_is_not_known"])
        self.assertIs(focus["confirmed_mistake"], False)
        self.assertIs(focus["requires_additional_view"], True)

    def test_hip_no_false_correction(self):
        focus = self.build()["shots"][1]["focuses"][0]
        self.assertIn("check", focus["coaching_cue"])
        self.assertIn("cannot show", focus["what_is_not_known"])
        self.assertEqual(focus["finding_status"], "review_focus_only")

    def test_video3_shot1_insufficient(self):
        shot = self.build()["shots"][0]
        self.assertEqual(shot["focus_count"], 0)
        self.assertIn("clearer view", shot["voice_script"])
        self.assertEqual(shot["finding_status"], "insufficient_or_unqualified_evidence")

    def test_voice_is_coach_like_without_numbers(self):
        text = self.build()["shots"][1]["voice_script"]
        self.assertIn("Let's review", text)
        self.assertIn("shooting-hand", text)
        self.assertNotIn("22", text)
        self.assertNotIn("pixel", text)
        self.assertNotIn("wrong", text)
        self.assertLessEqual(len(text.split()), 85)

    def test_replay_and_source_preserved(self):
        focus = self.build()["shots"][1]["focuses"][1]
        card = self.report["shots"][1]["feedback_cards"][3]
        self.assertEqual(focus["source_urls"], card["source_urls"])
        self.assertEqual(focus["replay"], card["replay"])

    def test_no_false_make_miss(self):
        result = self.build()
        self.assertEqual(result["made_shots"], "not_assessed")
        self.assertEqual(result["missed_shots"], "not_assessed")

    def test_no_false_form_or_mistake(self):
        result = self.build()
        self.assertEqual(result["confirmed_mistakes"], 0)
        self.assertEqual(result["intended_form_match"], "not_assessed")
        self.assertEqual(result["corrections_generated"], 0)
        self.assertIs(result["official_endorsement"], False)

    def test_non_mutating(self):
        old = copy.deepcopy(self.report)
        self.build()
        self.assertEqual(self.report, old)

    def test_zero_shots(self):
        report = copy.deepcopy(self.report)
        report["shots"] = []
        report["shot_count"] = 0
        result = self.build(report)
        self.assertEqual(result["shots"], [])

    def test_max_focus_one(self):
        shot = self.build(max_focus=1)["shots"][1]
        self.assertEqual(len(shot["focuses"]), 1)

    def test_max_focus_all(self):
        shot = self.build(max_focus=6)["shots"][1]
        self.assertEqual(len(shot["focuses"]), 6)

    def test_invalid_focus_caps(self):
        for value in (0, 7, 2.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.build(max_focus=value)

    def test_reject_unsourced(self):
        report = copy.deepcopy(self.report)
        report["shots"][1]["feedback_cards"][0]["source_urls"] = []
        with self.assertRaises(ValueError):
            self.build(report)

    def test_reject_claimed_verified_error(self):
        report = copy.deepcopy(self.report)
        report["shots"][1]["feedback_cards"][0]["evidence_explanation"][
            "can_recommend_correction"
        ] = True
        with self.assertRaises(ValueError):
            self.build(report)

    def test_reject_unsafe_grade(self):
        report = copy.deepcopy(self.report)
        report["intended_form_match"] = "perfect"
        with self.assertRaises(ValueError):
            self.build(report)

    def test_reject_missing_enrichment(self):
        with self.assertRaises(ValueError):
            self.build(make_report())

    def test_reject_timing_bypass(self):
        report = copy.deepcopy(self.report)
        report["shots"][1]["timing_quality"] = "insufficient_for_reliable_timing"
        with self.assertRaises(ValueError):
            self.build(report)

    def test_reject_shot_status_mismatch(self):
        report = copy.deepcopy(self.report)
        report["shots"][1]["evidence_explanation"]["status"] = "insufficient_timing_evidence"
        with self.assertRaises(ValueError):
            self.build(report)

    def test_reject_duplicate_topic(self):
        report = copy.deepcopy(self.report)
        card = copy.deepcopy(report["shots"][1]["feedback_cards"][0])
        report["shots"][1]["feedback_cards"].append(card)
        report["shots"][1]["feedback_count"] += 1
        with self.assertRaises(ValueError):
            self.build(report)

    def test_reject_unauthorized_source(self):
        report = copy.deepcopy(self.report)
        report["shots"][1]["feedback_cards"][0]["source_urls"] = [
            "http://unverified.example.org"
        ]
        with self.assertRaises(ValueError):
            self.build(report)

    def test_reject_replay_timing_tamper(self):
        report = copy.deepcopy(self.report)
        report["shots"][1]["feedback_cards"][0]["replay"]["start_seconds"] = 99
        with self.assertRaises(ValueError):
            self.build(report)

    def test_source_urls_deep_copied(self):
        generated = self.build()
        generated["shots"][1]["focuses"][0]["source_urls"].append(
            "https://example.net"
        )
        self.assertNotIn(
            "https://example.net",
            self.report["shots"][1]["feedback_cards"][1]["source_urls"],
        )

    def test_write_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "output.json"
            write_json_atomic(dest, {"a": 1})
            with self.assertRaises(FileExistsError):
                write_json_atomic(dest, {"a": 2})

    def test_write_overwrites_when_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / "output.json"
            write_json_atomic(dest, {"a": 1})
            write_json_atomic(dest, {"a": 2}, overwrite=True)
            self.assertIn('"a": 2', dest.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
