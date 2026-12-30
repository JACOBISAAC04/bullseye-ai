"""Tests for the guarded Video 5 temporal-release prototype."""
from __future__ import annotations

import unittest

from app.analysis.temporal_release import (
    observed_upward_near_hand,
    confirmed_delayed_separation,
)

try:
    from app.analysis.shot_tracker import ShotTracker
except ImportError:
    ShotTracker = None


def fixture(interpolated=()):
    frames = []
    pose = []
    for i in range(18):
        if i <= 9:
            x, y = 100.0, 120.0 - 3.0 * min(i, 6)
        else:
            x, y = 130.0 + 15.0 * (i - 10), 102.0 - 8.0 * (i - 10)
        frames.append({
            "ball_detected": True,
            "interpolated": i in interpolated,
            "ball": {
                "x": x, "y": y, "x1": x - 5.0, "y1": y - 5.0,
                "x2": x + 5.0, "y2": y + 5.0,
                "confidence": 0.0 if i in interpolated else 0.9,
            },
        })
        pose.append({
            "pose_detected": True,
            "left_wrist": {"x": 100.0, "y": 106.0},
            "right_wrist": {"x": 500.0, "y": 300.0},
        })
    return frames, pose


class TemporalReleaseTests(unittest.TestCase):
    def test_direct_rise_near_hand(self):
        frames, _ = fixture()
        self.assertTrue(observed_upward_near_hand(
            frames, 6, 10, 4, 2.5, 0.15, 0.30
        ))

    def test_interpolated_rise_is_rejected(self):
        frames, _ = fixture(interpolated=(6,))
        self.assertFalse(observed_upward_near_hand(
            frames, 6, 10, 4, 2.5, 0.15, 0.30
        ))

    def test_delayed_release_from_direct_ball(self):
        frames, _ = fixture(interpolated=(7, 8))
        self.assertTrue(confirmed_delayed_separation(
            frames, 10, 6, 10, 30, 2.5
        ))

    def test_release_cannot_be_interpolated(self):
        frames, _ = fixture(interpolated=(10,))
        self.assertFalse(confirmed_delayed_separation(
            frames, 10, 6, 10, 30, 2.5
        ))

    def test_large_gap_is_rejected(self):
        frames, _ = fixture()
        self.assertFalse(confirmed_delayed_separation(
            frames, 15, 6, 10, 40, 2.5
        ))

    def test_long_interpolation_run_is_rejected(self):
        frames, _ = fixture(interpolated=(7, 8, 9))
        self.assertFalse(confirmed_delayed_separation(
            frames, 10, 6, 10, 30, 2.5
        ))

    def test_ball_must_be_separated(self):
        frames, _ = fixture()
        self.assertFalse(confirmed_delayed_separation(
            frames, 10, 6, 10, 12, 2.5
        ))

    def test_missing_ball_rejected(self):
        frames, _ = fixture()
        frames[8] = {"ball_detected": False, "ball": None}
        self.assertFalse(confirmed_delayed_separation(
            frames, 10, 6, 10, 30, 2.5
        ))

    @unittest.skipIf(ShotTracker is None, "ShotTracker package not available")
    def test_tracker_recovers_delayed_sequence_with_rim_evidence(self):
        frames, poses = fixture(interpolated=(7, 8))
        rim = [{"x": 175, "y": 78, "w": 20, "h": 20}] * len(frames)
        shots = ShotTracker().detect(
            poses, frames, rim, [False] * len(frames), fps=30
        )["shots"]
        self.assertEqual(len(shots), 1)
        self.assertEqual(shots[0]["release_frame"], 11)

    @unittest.skipIf(ShotTracker is None, "ShotTracker package not available")
    def test_tracker_does_not_count_motion_without_rim_evidence(self):
        frames, poses = fixture(interpolated=(7, 8))
        shots = ShotTracker().detect(
            poses, frames, [None] * len(frames), [False] * len(frames),
            fps=30,
        )["shots"]
        self.assertEqual(len(shots), 0)

    @unittest.skipIf(ShotTracker is None, "ShotTracker package not available")
    def test_tracker_scene_cut_blocks_delayed_release(self):
        frames, poses = fixture(interpolated=(7, 8))
        cuts = [False] * len(frames)
        cuts[9] = True  # separates rise and ball departure
        rim = [{"x": 175, "y": 78, "w": 20, "h": 20}] * len(frames)
        shots = ShotTracker().detect(
            poses, frames, rim, cuts, fps=30
        )["shots"]
        self.assertEqual(len(shots), 0)


if __name__ == "__main__":
    unittest.main()
