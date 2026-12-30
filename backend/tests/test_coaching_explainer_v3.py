"""Detailed coaching v3: mechanics and shot outcome must stay independent."""
from __future__ import annotations

import copy
import unittest

from app.coaching.coaching_explainer_v3 import (
    DetailedCoachingExplainer, LESSONS,
)
from test_coaching_decision_engine import evidence_report


class DetailedCoachingV3Tests(unittest.TestCase):
    def setUp(self):
        self.report = evidence_report()
        self.engine = DetailedCoachingExplainer()

    def build(self, **kwargs):
        return self.engine.build(self.report, **kwargs)

    def test_shot_two_has_three_detailed_focuses(self):
        shot = self.build()["shots"][1]
        self.assertEqual(shot["focus_count"], 3)
        self.assertEqual([f["principle_id"] for f in shot["focuses"]],
                         ["hip_loading", "ball_setup", "ball_path"])

    def test_each_focus_tells_what_where_why_and_drill(self):
        for focus in self.build()["shots"][1]["focuses"]:
            for key in ("where_to_look", "why_review", "practice_drill",
                        "evidence_limit", "phase"):
                self.assertTrue(focus[key], key)

    def test_detailed_script_no_raw_numbers(self):
        s = self.build()["shots"][1]["voice_script"]
        self.assertGreaterEqual(len(s.split()), 95)
        self.assertLessEqual(len(s), 900)
        self.assertNotIn("pixels", s)
        self.assertNotIn("degrees", s)
        self.assertIn("set position", s)
        self.assertIn("close-range", s)

    def test_no_claim_of_wrong_hand(self):
        shot = self.build()["shots"][1]
        self.assertEqual(shot["technique_assessment"], "review_focus_only")
        self.assertEqual(shot["confirmed_mistakes"], [])
        self.assertTrue(all(f["confirmed_mistake"] is False for f in shot["focuses"]))

    def test_shot_one_does_not_invent_coaching_issue(self):
        shot = self.build()["shots"][0]
        self.assertEqual(shot["focus_count"], 0)
        self.assertEqual(shot["technique_assessment"], "not_assessed")
        self.assertIn("can't give a reliable", shot["voice_script"])

    def test_made_still_gets_form_review(self):
        shot = self.build(verified_outcomes={
            2: {"outcome": "made", "source": "trusted_hoop_outcome_evaluator",
                "evidence_frames": [417]},
        })["shots"][1]
        self.assertEqual(shot["shot_outcome"], "made")
        self.assertEqual(shot["focus_count"], 3)
        self.assertIn("does not prove", shot["voice_script"])

    def test_missed_does_not_imply_wrong_form(self):
        shot = self.build(verified_outcomes={
            2: {"outcome": "missed", "source": "trusted_hoop_outcome_evaluator",
                "evidence_frames": [417]},
        })["shots"][1]
        self.assertEqual(shot["shot_outcome"], "missed")
        self.assertIn("does not prove", shot["voice_script"])
        self.assertEqual(shot["confirmed_mistakes"], [])

    def test_unknown_result_is_not_fabricated(self):
        result = self.build()
        self.assertEqual(result["verified_makes"], 0)
        self.assertEqual(result["verified_misses"], 0)
        self.assertEqual(result["unknown_outcomes"], 2)
        self.assertNotIn("made", result["shots"][1]["voice_script"].lower())

    def test_made_and_missed_both_possible_across_shots(self):
        # Synthetic evidence only. Real result evaluator is not implemented.
        result = self.build(verified_outcomes={
            1: {"outcome": "made", "source": "trusted_hoop_outcome_evaluator",
                "evidence_frames": [130]},
            2: {"outcome": "missed", "source": "trusted_hoop_outcome_evaluator",
                "evidence_frames": [417]},
        })
        self.assertEqual((result["verified_makes"], result["verified_misses"]), (1, 1))
        self.assertEqual(result["unknown_outcomes"], 0)

    def test_untrusted_claim_of_made_is_rejected(self):
        with self.assertRaises(ValueError):
            self.build(verified_outcomes={2: {"outcome": "made"}})

    def test_untrusted_claim_of_missed_is_rejected(self):
        with self.assertRaises(ValueError):
            self.build(verified_outcomes={
                2: {"outcome": "missed", "source": "user_input",
                    "evidence_frames": [417]}
            })

    def test_missing_outcome_frame_rejected(self):
        with self.assertRaises(ValueError):
            self.build(verified_outcomes={
                2: {"outcome": "made", "source": "trusted_hoop_outcome_evaluator",
                    "evidence_frames": []}
            })

    def test_unknown_outcome_is_safe(self):
        result = self.build(verified_outcomes={2: {"outcome": "unknown"}})
        self.assertEqual(result["shots"][1]["shot_outcome"], "unknown")

    def test_outcome_for_nonexistent_shot_rejected(self):
        with self.assertRaises(ValueError):
            self.build(verified_outcomes={99: {"outcome": "unknown"}})

    def test_wrong_outcome_type_rejected(self):
        with self.assertRaises(ValueError):
            self.build(verified_outcomes={2: "made"})

    def test_no_modification_to_input(self):
        original = copy.deepcopy(self.report)
        self.build()
        self.assertEqual(self.report, original)

    def test_source_urls_and_replay_preserved(self):
        original = self.build()
        for f in original["shots"][1]["focuses"]:
            self.assertTrue(f["source_urls"])
            self.assertLessEqual(f["replay"]["start_seconds"], f["replay"]["end_seconds"])

    def test_source_lists_copied(self):
        result = self.build()
        result["shots"][1]["focuses"][0]["source_urls"].append("https://fake.example")
        self.assertNotIn("https://fake.example",
                         str(self.report["shots"][1]["feedback_cards"]))

    def test_invalid_cap(self):
        for value in (0, 4, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.build(max_focus=value)

    def test_less_focus(self):
        result = self.build(max_focus=1)
        self.assertEqual(result["shots"][1]["focus_count"], 1)

    def test_longest_possible_script_within_tts_limit(self):
        # Synthetic focus IDs; every template must fit existing TTS payload.
        from app.coaching.coaching_explainer_v3 import _compose
        ids = list(LESSONS)
        for i in range(len(ids)):
            for j in range(len(ids)):
                for k in range(len(ids)):
                    focus = [
                        {"principle_id": ids[i]}, {"principle_id": ids[j]},
                        {"principle_id": ids[k]},
                    ]
                    s = _compose(2, focus, "made", "sufficient_for_descriptive_timing")
                    self.assertLessEqual(len(s), 900)

    def test_excessive_or_unverified_form_grade_rejected(self):
        report = copy.deepcopy(self.report)
        report["intended_form_match"] = "perfect"
        with self.assertRaises(ValueError):
            self.engine.build(report)

    def test_outcome_technique_matrix(self):
        from app.coaching.coaching_explainer_v3 import classify_shot_case
        self.assertEqual(
            classify_shot_case("made", "confirmed_issue"),
            "made_with_confirmed_issue",
        )
        self.assertEqual(
            classify_shot_case("missed", "not_assessed"),
            "missed_form_not_assessed",
        )
        self.assertEqual(
            classify_shot_case("unknown", "review_focus_only"),
            "unknown_needs_form_review",
        )
        # Only a future validated mechanics engine can authorize confirmed_issue.
        self.assertNotEqual(
            self.build()["shots"][1]["outcome_form_case"],
            "unknown_with_confirmed_issue",
        )

    def test_zero_shots(self):
        report = copy.deepcopy(self.report)
        report["shots"] = []
        report["shot_count"] = 0
        self.assertEqual(self.engine.build(report)["shot_count"], 0)


if __name__ == "__main__":
    unittest.main()
