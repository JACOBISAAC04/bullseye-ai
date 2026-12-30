"""B3: per-shot set point and follow-through from observed pose and ball evidence."""

import pytest

from app.analysis.shooting_metrics import ShootingMetrics
from app.analysis.shot_phases import detect_shot_phases


def _pose(frame, elbow, wrist_y=100.0, shoulder_y=200.0, visibility=0.9, arm="right"):
    return {
        "frame": frame, "pose_detected": True,
        f"{arm}_elbow_angle": elbow,
        f"{arm}_wrist": {"x": 0.0, "y": wrist_y, "z": 0.0, "visibility": visibility},
        f"{arm}_shoulder": {"x": 0.0, "y": shoulder_y, "z": 0.0},
        f"{arm}_elbow": {"x": 0.0, "y": 150.0, "z": 0.0},
    }


def _frames(angles, total=60, **kwargs):
    """angles: {frame: elbow angle}; other frames have no pose."""
    return [_pose(n, angles[n], **kwargs) if n in angles else {"frame": n, "pose_detected": False}
            for n in range(1, total + 1)]


def _shot(start=10, release=30, end=50, arm="right"):
    return {"shot_number": 1, "start_frame": start, "release_frame": release, "end_frame": end, "arm": arm}


def _ball(frame, y, diameter=20.0, confidence=0.8, interpolated=None):
    ball = {"x": 0.0, "y": y, "x1": -10.0, "x2": 10.0, "y1": y - diameter / 2, "y2": y + diameter / 2,
            "confidence": confidence}
    if interpolated is not None:
        ball["interpolated"] = interpolated
    return {"frame": frame, "ball_detected": True, "ball": ball}


def test_set_is_max_elbow_flexion_before_release():
    angles = {20: 120.0, 21: 100.0, 22: 80.0, 23: 70.0, 24: 75.0, 25: 95.0, 26: 130.0, 30: 170.0}
    result = detect_shot_phases(_shot(), _frames(angles), [], 30.0)
    assert result["set_frame"] == 23
    assert result["phase_detection"]["set"]["status"] == "detected"
    assert result["phase_detection"]["set"]["usable_pose_frames"] == 7  # release frame excluded


def test_ties_go_to_the_frame_closest_to_release():
    angles = {20: 70.0, 21: 70.0, 22: 70.0, 23: 90.0}
    assert detect_shot_phases(_shot(), _frames(angles), [], 30.0)["set_frame"] == 22


def test_wrist_below_shoulder_or_hidden_wrist_is_not_a_set_candidate():
    angles = {20: 60.0, 21: 90.0, 22: 95.0, 23: 100.0, 24: 110.0}
    frames = _frames(angles)
    frames[19] = _pose(20, 60.0, wrist_y=250.0)        # ball still low: wrist below shoulder
    frames[20] = _pose(21, 50.0, visibility=0.2)        # wrist not visible
    assert detect_shot_phases(_shot(), frames, [], 30.0)["set_frame"] == 22


def test_invisible_elbow_angle_is_ignored():
    angles = {20: None, 21: 90.0, 22: 85.0, 23: 100.0}
    assert detect_shot_phases(_shot(), _frames(angles), [], 30.0)["set_frame"] == 22


def test_too_few_pose_frames_gives_null_set():
    result = detect_shot_phases(_shot(), _frames({25: 80.0, 26: 90.0}), [], 30.0)
    assert result["set_frame"] is None
    assert result["phase_detection"]["set"]["status"] == "insufficient_pose_evidence"


def test_set_window_is_limited_by_start_and_0_7_seconds():
    angles = {5: 10.0, 11: 20.0, 25: 80.0, 26: 85.0, 27: 90.0}
    # start=10 excludes frame 5; at 30 fps the window starts at 30 - 21 = 9 -> max(10, 9) = 10.
    result = detect_shot_phases(_shot(start=10), _frames(angles), [], 30.0)
    assert result["phase_detection"]["set"]["window"] == [10, 29] and result["set_frame"] == 11
    # A late start narrows the window: frame 11 is now outside.
    assert detect_shot_phases(_shot(start=20), _frames(angles), [], 30.0)["set_frame"] == 25


def test_follow_through_with_a_clear_peak_and_not_validated():
    angles = {31: 150.0, 32: 172.0, 33: 172.0, 34: 165.0, 50: 179.0}
    result = detect_shot_phases(_shot(), _frames(angles), [], 30.0)
    # Window (30, 45] at 30 fps: frame 50 is outside; tie at 172 -> earliest frame.
    assert result["follow_through_frame"] == 32
    follow = result["phase_detection"]["follow_through"]
    assert follow["validated"] is False and follow["window"] == [31, 45]


def test_follow_through_is_onset_of_the_extension_plateau():
    # Arm holds near-full extension 32-36; the raw maximum (35) is inside the hold.
    angles = {31: 160.0, 32: 174.0, 33: 176.0, 34: 175.0, 35: 178.0, 36: 177.0, 37: 150.0}
    result = detect_shot_phases(_shot(), _frames(angles), [], 30.0)
    assert result["follow_through_frame"] == 32  # first frame >= 178 - 5
    assert result["phase_detection"]["follow_through"]["plateau_degrees"] == 5.0


def test_follow_through_plateau_threshold_is_inclusive():
    angles = {31: 173.0, 32: 178.0}
    assert detect_shot_phases(_shot(), _frames(angles), [], 30.0)["follow_through_frame"] == 31
    angles = {31: 172.9, 32: 178.0}
    assert detect_shot_phases(_shot(), _frames(angles), [], 30.0)["follow_through_frame"] == 32


def test_follow_through_needs_two_pose_frames():
    result = detect_shot_phases(_shot(), _frames({31: 160.0}), [], 30.0)
    assert result["follow_through_frame"] is None
    assert result["phase_detection"]["follow_through"]["status"] == "insufficient_pose_evidence"


def test_ball_pause_is_comparison_only_and_ignores_interpolated_points():
    frames = _frames({22: 80.0, 23: 70.0, 24: 90.0})
    balls = [{"frame": n, "ball_detected": False, "ball": None} for n in range(1, 61)]
    for frame, y in ((24, 300.0), (25, 299.0), (26, 280.0), (27, 279.5), (28, 260.0)):
        balls[frame - 1] = _ball(frame, y)
    balls[28] = _ball(29, 259.0, confidence=0.0)              # interpolation writes confidence 0
    balls[27] = _ball(28, 260.0, interpolated=True)            # explicitly interpolated
    result = detect_shot_phases(_shot(), frames, balls, 30.0)
    assert result["phase_detection"]["set"]["ball_pause_frame"] == 27
    assert result["set_frame"] == 23  # the ball signal never replaces the pose-based set


@pytest.mark.parametrize(
    "shot, fps",
    [(_shot(start=40, release=30), 30.0), (_shot(arm="both"), 30.0), (_shot(), 0.0), (_shot(), float("nan")),
     ({**_shot(), "release_frame": 30.0}, 30.0)],
)
def test_bad_inputs_rejected(shot, fps):
    with pytest.raises(ValueError):
        detect_shot_phases(shot, [], [], fps)


def test_left_arm_uses_left_landmarks():
    angles = {22: 80.0, 23: 70.0, 24: 90.0}
    result = detect_shot_phases(_shot(arm="left"), _frames(angles, arm="left"), [], 30.0)
    assert result["set_frame"] == 23


# ----- ShootingMetrics integration --------------------------------------
def _tracker_shot(**kwargs):
    return {**_shot(**kwargs), "color": (0, 0, 255), "trajectory": []}


def test_metrics_measure_set_and_follow_through_at_detected_frames():
    angles = {22: 80.0, 23: 70.0, 24: 90.0, 31: 150.0, 32: 172.0}
    pose = _frames(angles)
    result = ShootingMetrics().analyze({"shots": [_tracker_shot()]}, {"frames": pose}, {"frames": []}, fps=30)
    shot = result["shots"][0]
    assert (shot["set_frame"], shot["follow_through_frame"]) == (23, 32)
    assert shot["set"]["frame"] == 23 and shot["follow_through"]["frame"] == 32
    assert shot["start_frame"] == 10 and shot["end_frame"] == 50  # tracker frames untouched
    assert shot["phase_detection"]["schema_version"] == "1.1"


def test_metrics_report_null_set_and_follow_through_honestly():
    result = ShootingMetrics().analyze({"shots": [_tracker_shot()]}, {"frames": _frames({})}, {"frames": []}, fps=30)
    shot = result["shots"][0]
    assert shot["set_frame"] is None and shot["follow_through_frame"] is None
    assert shot["set"] == {"frame": None, "status": "insufficient_pose_evidence"}
    assert shot["follow_through"] == {"frame": None, "status": "insufficient_pose_evidence"}
