"""Phase 39: evidence quality in 2D shooting-arm follow-through.

Since angle-unify the follow-through frame is given (shot_phases); release
is frame 10 and the 30 fps release window ends at frame 15 here.
"""

import pytest

from app.analysis.follow_through_evidence import analyze_follow_through


def frame(number, *, elbow=None, wrist=None, shoulder=None):
    result = {"frame": number, "pose_detected": True}
    if elbow is not None:
        result["right_elbow_angle"] = elbow
    if wrist is not None:
        result["right_wrist"] = wrist
    if shoulder is not None:
        result["right_shoulder"] = shoulder
    return result


def point(x, y, visibility=None):
    result = {"x": x, "y": y}
    if visibility is not None:
        result["visibility"] = visibility
    return result


def analyze(frames, follow=14):
    return analyze_follow_through(
        frames,
        release_frame=10,
        end_frame=15,
        shooting_hand="right",
        follow_through_frame=follow,
        fps=30,
    )


def test_low_visibility_wrist_cannot_prove_displacement():
    result = analyze([
        frame(10, wrist=point(100, 100, 0.95)),
        frame(14, wrist=point(300, 20, 0.1)),
    ])

    assert result["wrist_displacement_pixels"] is None
    assert result["status"] == "insufficient_evidence"


def test_invalid_visibility_cannot_prove_displacement():
    result = analyze([
        frame(10, wrist=point(100, 100, 0.95)),
        frame(14, wrist=point(300, 20, float("nan"))),
    ])

    assert result["wrist_displacement_pixels"] is None


def test_given_frame_without_matching_evidence_is_not_replaced():
    # The latest frame is no longer searched for: frame 13 has a wrist,
    # but the shared follow-through frame (15) has only a shoulder.
    result = analyze([
        frame(10, wrist=point(100, 100)),
        frame(13, wrist=point(110, 80)),
        frame(15, shoulder=point(90, 60)),
    ], follow=15)

    assert result["follow_through_frame"] == 15
    assert result["wrist_displacement_pixels"] is None
    assert result["status"] == "insufficient_evidence"


def test_missing_visibility_remains_backward_compatible():
    # Wrist points without a visibility value (older records) still count.
    result = analyze([
        frame(10, elbow=100, wrist=point(100, 100)),
        frame(14, elbow=145, wrist=point(110, 80)),
    ])

    assert result["status"] == "observed_descriptive_only"
    # Frame 14 is inside the release window, so the release elbow is 145.
    assert result["elbow_angle_release_degrees"] == 145
    assert result["wrist_displacement_pixels"] is not None


def test_unmatched_shoulder_only_frames_are_not_evidence():
    result = analyze([
        frame(10, shoulder=point(100, 100)),
        frame(14, shoulder=point(110, 90)),
    ])

    assert result["status"] == "insufficient_evidence"
    assert result["elbow_angle_release_degrees"] is None