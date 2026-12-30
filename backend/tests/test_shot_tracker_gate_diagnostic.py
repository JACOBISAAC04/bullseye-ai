"""Read-only diagnostics regression tests; no model or video inference."""
import copy
import unittest

from shot_tracker_gate_diagnostic import (
    analyze_window, closest_wrist_ratio, longest_consecutive
)


def point(frame, x=10.0, y=15.0):
    return {
        "frame": frame,
        "x": x, "y": y,
        "x1": x - 5, "x2": x + 5,
        "y1": y - 5, "y2": y + 5,
        "confidence": 0.8,
    }


def pose(frame, detected=True):
    return {
        "frame": frame,
        "pose_detected": detected,
        "left_wrist": {"x": 10, "y": 15},
        "right_wrist": {"x": 100, "y": 100},
    }


def fixture(direct=(12, 13, 14, 20), pose_ok=True):
    analysis = {"frames": [pose(i, pose_ok) for i in range(1, 61)]}
    report = {
        "fps": 30.0,
        "total_frames": 60,
        "ball_positions": [point(i) for i in direct],
        "rejected_outlier_frames": [15],
    }
    return analysis, report


class GateDiagnosticTests(unittest.TestCase):
    def test_ratio_zero_when_wrist_matches(self):
        self.assertEqual(closest_wrist_ratio(pose(5), point(5)), 0)

    def test_ratio_none_when_pose_missing(self):
        self.assertIsNone(closest_wrist_ratio(pose(5, False), point(5)))

    def test_invalid_wrist_not_used(self):
        p = pose(5)
        p["left_wrist"]["x"] = float("nan")
        result = closest_wrist_ratio(p, point(5))
        self.assertGreater(result, 0)

    def test_consecutive_run(self):
        self.assertEqual(longest_consecutive([4, 5, 6, 10, 12]), 3)

    def test_run_ignores_duplicates(self):
        self.assertEqual(longest_consecutive([4, 4, 5, 5]), 2)

    def test_three_direct_near_wrist_frames(self):
        a, b = fixture()
        result = analyze_window(a, b, .3, .6, .3)
        self.assertEqual(result["longest_direct_near_wrist_run"], 3)
        self.assertTrue(result["at_least_three_consecutive_direct_near_wrist"])
        self.assertEqual(result["rejected_ball_frames"], 1)

    def test_no_pose_does_not_create_near_wrist(self):
        a, b = fixture(pose_ok=False)
        result = analyze_window(a, b, .3, .6, .3)
        self.assertEqual(result["pose_and_accepted_ball_matches"], 0)
        self.assertFalse(result["at_least_three_consecutive_direct_near_wrist"])

    def test_missing_analysis_frames_rejected(self):
        _, b = fixture()
        with self.assertRaisesRegex(ValueError, "analysis.frames"):
            analyze_window({}, b, .3, .6)

    def test_bad_fps_rejected(self):
        a, b = fixture()
        b["fps"] = 0
        with self.assertRaisesRegex(ValueError, "FPS"):
            analyze_window(a, b, .3, .6)

    def test_no_input_mutation(self):
        a, b = fixture()
        orig_a, orig_b = copy.deepcopy(a), copy.deepcopy(b)
        analyze_window(a, b, .3, .6)
        self.assertEqual(a, orig_a)
        self.assertEqual(b, orig_b)

    def test_release_window_no_direct_ball(self):
        a, b = fixture(direct=[3,4,5])
        result = analyze_window(a, b, 1.1, 1.2, .0)
        self.assertEqual(result["direct_ball_frames_inside_release"], 0)


if __name__ == "__main__":
    unittest.main()
