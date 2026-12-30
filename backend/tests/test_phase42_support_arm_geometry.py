"""Conservative release-frame support-arm geometry contract."""

from copy import deepcopy
import math

import pytest


def point(x, y, visibility=0.95):
    return {
        "x": x,
        "y": y,
        "visibility": visibility,
    }


def pose(frame, side="left"):
    return {
        "frame": frame,
        "pose_detected": True,
        f"{side}_shoulder": point(100, 100),
        f"{side}_elbow": point(100, 150),
        f"{side}_wrist": point(150, 150),
    }


def analyze(frames, release_frame, shooting_hand):
    from app.analysis.support_arm_geometry import (
        analyze_support_arm_geometry,
    )

    return analyze_support_arm_geometry(
        frames,
        release_frame=release_frame,
        shooting_hand=shooting_hand,
    )


def test_right_shooter_uses_left_support_arm():
    result = analyze([pose(10, "left")], 10, "right")
    assert result["status"] == "observed_descriptive_only"
    assert result["support_hand"] == "left"
    assert result["evidence_frame"] == 10
    assert result["elbow_angle_2d_degrees"] == pytest.approx(90)


def test_left_shooter_uses_right_support_arm():
    result = analyze([pose(10, "right")], 10, "left")
    assert result["status"] == "observed_descriptive_only"
    assert result["support_hand"] == "right"
    assert result["elbow_angle_2d_degrees"] == pytest.approx(90)


def test_only_exact_release_frame_counts():
    result = analyze([pose(9, "left")], 10, "right")
    assert result["status"] == "insufficient_evidence"
    assert result["evidence_frame"] is None
    assert result["elbow_angle_2d_degrees"] is None


def test_low_visibility_is_not_measured():
    frame = pose(10)
    frame["left_wrist"]["visibility"] = 0.1
    result = analyze([frame], 10, "right")
    assert result["status"] == "insufficient_evidence"
    assert result["elbow_angle_2d_degrees"] is None


def test_missing_visibility_is_not_assumed():
    frame = pose(10)
    del frame["left_elbow"]["visibility"]
    result = analyze([frame], 10, "right")
    assert result["status"] == "insufficient_evidence"


def test_no_pose_detection_is_unknown():
    frame = pose(10)
    frame["pose_detected"] = False
    result = analyze([frame], 10, "right")
    assert result["status"] == "insufficient_evidence"


def test_degenerate_arm_is_unknown():
    frame = pose(10)
    frame["left_wrist"] = point(100, 150)
    result = analyze([frame], 10, "right")
    assert result["status"] == "insufficient_evidence"


def test_nonfinite_coordinate_is_unknown():
    frame = pose(10)
    frame["left_elbow"]["x"] = math.nan
    result = analyze([frame], 10, "right")
    assert result["status"] == "insufficient_evidence"


def test_duplicate_release_frames_are_ambiguous():
    result = analyze(
        [pose(10), pose(10)],
        10,
        "right",
    )
    assert result["status"] == "insufficient_evidence"


def test_no_grip_or_ball_contact_verdict():
    result = analyze([pose(10)], 10, "right")
    assert result["grip_assessment"] is None
    assert result["ball_contact_verified"] is False
    assert result["technique_assessment"] is None
    assert result["coordinate_system"] == "2d_image_pixels"


def test_does_not_mutate_pose_input():
    frames = [pose(10)]
    original = deepcopy(frames)
    analyze(frames, 10, "right")
    assert frames == original


@pytest.mark.parametrize(
    "shooting_hand",
    ["unknown", "", None, "LEFT"],
)
def test_invalid_shooting_hand_rejected(shooting_hand):
    with pytest.raises(ValueError):
        analyze([pose(10)], 10, shooting_hand)


@pytest.mark.parametrize(
    "release_frame",
    [0, -1, True, 10.0],
)
def test_invalid_release_frame_rejected(release_frame):
    with pytest.raises(ValueError):
        analyze([pose(10)], release_frame, "right")


def test_non_list_pose_frames_rejected():
    with pytest.raises(ValueError):
        analyze({}, 10, "right")