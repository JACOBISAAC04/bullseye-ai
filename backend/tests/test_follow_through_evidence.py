"""follow_through_2d: release rule + shared follow-through frame (angle-unify).

Release = frame 10; at 30 fps the release window is frames 10-15, so the
follow-through frame used here (18) lies outside it.
"""

import pytest

from app.analysis.follow_through_evidence import (
    analyze_follow_through,
)


def pose(frame, arm="right", elbow=150, wrist=None):
    result = {
        "frame": frame,
        "pose_detected": True,
        f"{arm}_elbow_angle": elbow,
    }
    if wrist is not None:
        result[f"{arm}_wrist"] = {
            "x": wrist[0],
            "y": wrist[1],
        }
    return result


def analyze(frames, hand="right", release=10, end=30, follow=18, fps=30):
    return analyze_follow_through(
        frames,
        release_frame=release,
        end_frame=end,
        shooting_hand=hand,
        follow_through_frame=follow,
        fps=fps,
    )


def test_right_arm_elbow_extension():
    result = analyze([
        pose(10, elbow=130),
        pose(18, elbow=160),
    ])
    assert result["status"] == "observed_descriptive_only"
    assert result["elbow_angle_release_degrees"] == 130
    assert result["elbow_angle_follow_through_degrees"] == 160
    assert "elbow_extension_change_degrees" not in result
    assert result["release_angle_frame"] == 10


def test_left_arm_elbow_extension():
    result = analyze([
        pose(10, arm="left", elbow=125),
        pose(18, arm="left", elbow=165),
    ], hand="left")
    assert result["elbow_angle_release_degrees"] == 125
    assert result["elbow_angle_follow_through_degrees"] == 165


def test_release_elbow_uses_the_release_window_max():
    # Same release rule as the overlay, panel and tips: frame 13 (150 deg)
    # is inside the window, so it is the release elbow angle.
    result = analyze([
        pose(10, elbow=110),
        pose(13, elbow=150),
        pose(18, elbow=160),
    ])
    assert result["release_angle_frame"] == 13
    assert result["elbow_angle_release_degrees"] == 150


def test_uses_the_given_follow_through_frame_only():
    result = analyze([
        pose(10, elbow=120),
        pose(18, elbow=150),
        pose(22, elbow=175),
    ])
    assert result["follow_through_frame"] == 18
    assert result["elbow_angle_follow_through_degrees"] == 150


def test_wrist_movement():
    result = analyze([
        pose(10, wrist=(100, 300)),
        pose(18, wrist=(110, 270)),
    ])
    assert result["wrist_displacement_pixels"] > 0
    assert result["wrist_vertical_change_pixels"] == 30


def test_no_follow_through_frame():
    result = analyze([pose(10), pose(18)], follow=None)
    assert result["status"] == "insufficient_evidence"
    assert result["reason"] == "Follow-through frame not detected"


def test_missing_release_pose():
    result = analyze([pose(18)])
    assert result["status"] == "insufficient_evidence"


def test_missing_follow_through_pose():
    result = analyze([pose(10)])
    assert result["status"] == "insufficient_evidence"


def test_pose_detected_false_not_used():
    release = pose(10)
    release["pose_detected"] = False
    result = analyze([release, pose(18)])
    assert result["status"] == "insufficient_evidence"


def test_invalid_elbow_not_used():
    result = analyze([
        pose(10, elbow=250),
        pose(18, elbow=160),
    ])
    assert result["status"] == "insufficient_evidence"


def test_wrist_only_evidence():
    first = pose(10, elbow=None, wrist=(100, 300))
    second = pose(18, elbow=None, wrist=(105, 270))
    result = analyze([first, second])
    assert result["status"] == "observed_descriptive_only"
    assert result["elbow_angle_release_degrees"] is None
    assert result["wrist_vertical_change_pixels"] == 30


def test_duplicate_frame_rejected():
    with pytest.raises(ValueError):
        analyze([pose(10), pose(10), pose(18)])


def test_invalid_hand_rejected():
    with pytest.raises(ValueError):
        analyze([pose(10)], hand="unknown")


@pytest.mark.parametrize("follow", [10, 5, 18.0, True])
def test_invalid_follow_through_frame_rejected(follow):
    with pytest.raises(ValueError):
        analyze([pose(10)], follow=follow)


def test_nonfinite_wrist_rejected():
    result = analyze([
        pose(10, elbow=None, wrist=(float("nan"), 300)),
        pose(18, elbow=None, wrist=(110, 270)),
    ])
    assert result["status"] == "insufficient_evidence"


def test_no_shot_outcome_inference():
    result = analyze([
        pose(10, elbow=130),
        pose(18, elbow=160),
    ])
    assert "shot_outcome" not in result
    assert "made" not in result
    assert "missed" not in result


def test_no_finger_or_thumb_claims():
    result = analyze([
        pose(10, elbow=130),
        pose(18, elbow=160),
    ])
    assert "finger_alignment" not in result
    assert "thumb_thumbing" not in result
    assert "grip_assessment" not in result
