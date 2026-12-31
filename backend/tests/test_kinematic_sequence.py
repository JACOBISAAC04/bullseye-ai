"""Kinematic sequence: smoothing, peaks, gates and the in-sequence rule."""

import math

import numpy as np
import pytest

from app.analysis import kinematic_sequence as ks

FPS, FRAMES, RELEASE = 30.0, 60, 36
ORDERED = {"knee": 28, "hip": 30, "shoulder": 32, "elbow": 34, "wrist": 35}


REAL_MIN_ORDER_FPS = ks.MIN_ORDER_FPS


@pytest.fixture(autouse=True)
def _judge_order_at_30_fps(monkeypatch):
    """The synthetic shots use 30 fps; the frame-rate rule has its own tests."""
    monkeypatch.setattr(ks, "MIN_ORDER_FPS", 1.0)


def _sweep(centre, start=100.0, end=170.0):
    """Angle that opens smoothly, fastest at frame ``centre``."""
    return [start + (end - start) / (1 + math.exp(-(f - centre) / 1.5)) for f in range(1, FRAMES + 1)]


@pytest.fixture
def angles(monkeypatch):
    """Feed angle series directly: analyze_sequence reads them per frame."""
    series = {joint: _sweep(centre) for joint, centre in ORDERED.items()}
    monkeypatch.setattr(ks, "landmark_signed_angle",
                        lambda pose, side, joint: series[joint][pose["frame"] - 1])
    return series


def _analyze(release=RELEASE, fps=FPS, set_frame=None):
    poses = [{"frame": f, "pose_detected": True} for f in range(1, FRAMES + 1)]
    return ks.analyze_sequence([{"shot_number": 1, "arm": "right", "release_frame": release}], poses, fps,
                               [set_frame])


def test_velocity_matches_a_known_slope_and_sine():
    line = ks.angular_velocity([3.0 * i for i in range(20)], FPS)
    assert line[10] == pytest.approx(90.0)
    times = np.arange(90) / FPS
    wave = ks.angular_velocity(list(30 * np.sin(2 * np.pi * times)), FPS)
    assert wave[45] == pytest.approx(30 * 2 * np.pi * np.cos(2 * np.pi * times[45]), rel=0.03)


def test_gaps_are_never_filled():
    values = [float(i) for i in range(40)]
    values[20] = None
    velocity = ks.angular_velocity(values, FPS)
    half = ks.smoothing_window(FPS) // 2
    assert all(velocity[i] is None for i in range(20 - 2 * half, 21 + 2 * half))
    assert velocity[19 - 2 * half] is not None and velocity[21 + 2 * half] is not None
    assert velocity[half] is not None and velocity[half - 1] is None    # clip start: filter only


def test_spike_where_a_joint_becomes_visible_is_dropped():
    values = [None] * 10 + [100.0, 130.0, 150.0, 160.0] + [161.0] * 26
    seen = [v for v in ks.angular_velocity(values, FPS) if v is not None]
    assert seen and max(abs(v) for v in seen) < 60


def test_last_peak_before_release_wins_over_a_larger_lift(angles):
    angles["elbow"] = [a + b for a, b in zip(_sweep(27, 0.0, 90.0), _sweep(34, 50.0, 80.0))]
    # The lift is fastest at 27; its tail may pull the smoothed peak one frame.
    assert _analyze()["shots"][0]["peaks"]["elbow"]["frame"] in (33, 34)


def test_peak_must_come_after_the_set_point_and_not_after_release(angles):
    shot = _analyze(set_frame=30)["shots"][0]
    assert shot["peak_window"] == [31, RELEASE]
    assert shot["peaks"]["hip"]["state"] == "no_clear_peak"
    assert shot["peaks"]["shoulder"]["frame"] == 32
    angles["elbow"] = _sweep(40)
    assert _analyze()["shots"][0]["peaks"]["elbow"]["state"] == "no_clear_peak"


@pytest.mark.parametrize("left,expected", [
    (0.9, "Arm hidden before release (far side of camera)"), (0.1, "Arm hidden before release")])
def test_arm_note_names_the_far_side_only_when_the_other_arm_is_clearer(angles, left, expected):
    assert _analyze()["shots"][0]["arm_note"] is None
    angles["elbow"] = [None] * FRAMES
    poses = [{"frame": f, "pose_detected": True, "left_elbow": {"visibility": left},
              "right_elbow": {"visibility": 0.3}} for f in range(1, FRAMES + 1)]
    shot = {"shot_number": 1, "arm": "right", "release_frame": RELEASE}
    assert ks.analyze_sequence([shot], poses, FPS)["shots"][0]["arm_note"] == expected


def test_rejected_tracking_is_not_called_hidden(angles):
    bad = range(RELEASE - 5, RELEASE - 1)
    for frame in bad:
        angles["elbow"][frame - 1] = None
    poses = [{"frame": f, "pose_detected": True,
              "right_elbow": {"visibility": 0.0, "rejected": "side_swap"} if f in bad else {"visibility": 0.99}}
             for f in range(1, FRAMES + 1)]
    shot = {"shot_number": 1, "arm": "right", "release_frame": RELEASE}
    report = ks.analyze_sequence([shot], poses, FPS)["shots"][0]
    assert report["peaks"]["elbow"]["state"] == "tracking_unclear"
    assert report["arm_note"] is None and "elbow: tracking unclear" in report["verdict"]


def test_knee_bend_is_the_smallest_observed_angle(angles, monkeypatch):
    monkeypatch.setattr(ks, "landmark_joint_angle", lambda pose, side, joint: 120.0 + abs(pose["frame"] - 25))
    assert _analyze()["shots"][0]["knee_bend"] == {"angle": 120.0, "frame": 25}
    monkeypatch.setattr(ks, "landmark_joint_angle", lambda pose, side, joint: 120.0 + pose["frame"])
    assert _analyze()["shots"][0]["knee_bend"]["angle"] is None     # deepest point not seen
    assert ks.angular_velocity([1.0] * 6, FPS) == [None] * 6     # shorter than the window


def test_angle_through_straight_does_not_fold():
    # 160 -> 200 degrees, stored as signed values (200 is -160).
    signed = [a if a <= 180 else a - 360 for a in (160.0 + 2 * i for i in range(21))]
    assert ks.angular_velocity(signed, FPS)[10] == pytest.approx(60.0)


def test_four_ordered_peaks_are_in_sequence(angles):
    shot = _analyze()["shots"][0]
    assert shot["status"] == "in_sequence"
    assert shot["peak_order"] == ["knee", "hip", "shoulder", "elbow"]
    assert shot["verdict"] == "Knees \u2192 Hips \u2192 Shoulder \u2192 Elbow in order"
    assert [shot["peaks"][j]["frame"] for j in ks.JOINTS] == list(ORDERED.values())
    assert shot["peaks"]["knee"]["seconds_from_release"] == pytest.approx(-8 / FPS, abs=1e-3)


def test_mirrored_joint_direction_gives_the_same_result(angles):
    for joint in ks.JOINTS:
        angles[joint] = [-v for v in angles[joint]]
    assert _analyze()["shots"][0]["status"] == "in_sequence"


@pytest.mark.parametrize("joint", ks.ORDER_JOINTS)
def test_a_hidden_joint_is_left_out_and_named(angles, joint):
    angles[joint] = [None] * FRAMES
    shot = _analyze()["shots"][0]
    assert shot["status"] == "partial_in_sequence"      # never plain "in_sequence"
    assert shot["observed_peak_count"] == 3 and joint not in shot["peak_order"]
    assert shot["peaks"][joint]["state"] == "not_visible"
    assert shot["verdict"].endswith(f"; {ks.VERDICT_NAMES[joint].lower()} not visible")


def test_hidden_arm_verdict(angles):
    angles["elbow"] = angles["wrist"] = [None] * FRAMES
    assert _analyze()["shots"][0]["verdict"] == "Knees \u2192 Hips \u2192 Shoulder in order; arm not visible"
    angles["shoulder"] = [None] * FRAMES
    assert _analyze()["shots"][0]["verdict"] == "Knees \u2192 Hips in order; shoulder and arm not visible"


def test_partial_order_can_be_different(angles):
    angles["elbow"] = [None] * FRAMES
    angles["knee"] = _sweep(31)
    angles["hip"] = _sweep(29)
    shot = _analyze()["shots"][0]
    assert shot["status"] == "different_order"
    assert shot["verdict"].startswith("Order differs (unvalidated): Hips \u2192 Knees \u2192 Shoulder; elbow")


def test_one_or_no_visible_joint_has_no_order(angles):
    for joint in ("hip", "shoulder", "elbow"):
        angles[joint] = [None] * FRAMES
    shot = _analyze()["shots"][0]
    assert shot["status"] == "insufficient_evidence"
    assert shot["verdict"].startswith("Only knees measured, no order; ")
    angles["knee"] = [None] * FRAMES
    assert _analyze()["shots"][0]["verdict"].startswith("No order measured; ")


@pytest.mark.parametrize("wrist", [_sweep(26), _sweep(ORDERED["elbow"]), [None] * FRAMES])
def test_wrist_never_changes_the_verdict(angles, wrist):
    expected = _analyze()["shots"][0]
    angles["wrist"] = wrist
    shot = _analyze()["shots"][0]
    assert (shot["status"], shot["verdict"], shot["peak_order"]) == (
        expected["status"], expected["verdict"], expected["peak_order"])


def test_gap_at_the_peak_is_not_a_peak(angles):
    angles["elbow"][33] = None
    shot = _analyze()["shots"][0]
    assert shot["peaks"]["elbow"]["observed"] is False
    assert shot["status"] == "partial_in_sequence"


def test_other_orders_and_ties(angles):
    angles["elbow"] = _sweep(29)
    assert _analyze()["shots"][0]["status"] == "different_order"
    angles["elbow"] = _sweep(ORDERED["shoulder"])
    shot = _analyze()["shots"][0]
    assert shot["status"] == "order_not_resolved"
    assert shot["verdict"].endswith("Knees \u2192 Hips \u2192 Shoulder + Elbow")


def test_flat_and_implausible_joints_have_no_peak(angles):
    angles["knee"] = [150.0] * FRAMES
    assert _analyze()["shots"][0]["peaks"]["knee"]["reason"] == "No clear extension peak just before release"
    angles["knee"] = [10.0 if f < 28 else 175.0 for f in range(FRAMES)]
    peak = _analyze(fps=120.0)["shots"][0]["peaks"]["knee"]
    assert peak["observed"] is False


def test_release_too_close_to_the_clip_start(angles):
    shot = _analyze(release=9)["shots"][0]
    assert shot["status"] == "insufficient_evidence"
    assert shot["peaks"]["knee"]["state"] == "too_little_video"   # visible, but cut short


def test_shot_without_release_and_missing_pose():
    report = ks.analyze_sequence(
        [{"shot_number": 1, "arm": "right", "release_frame": None},
         {"shot_number": 2, "arm": "left", "release_frame": 5}], [], FPS)
    assert [shot["status"] for shot in report["shots"]] == ["insufficient_evidence"] * 2


@pytest.mark.parametrize("fps,shown", [(30.0, "30"), (23.976, "24"), (50.0, "50")])
def test_no_order_below_60_fps_but_peaks_and_curves_stay(angles, monkeypatch, fps, shown):
    monkeypatch.setattr(ks, "MIN_ORDER_FPS", REAL_MIN_ORDER_FPS)
    shot = _analyze(fps=fps)["shots"][0]
    assert shot["status"] == "frame_rate_too_low"
    assert shot["verdict"] == f"Frame rate too low to resolve order ({shown} fps)"
    assert shot["peak_order"] == []
    assert shot["peaks"]["elbow"]["observed"] and any(shot["curves"]["elbow"])


@pytest.mark.parametrize("fps", [59.94, 60.0, 120.0])
def test_order_is_judged_from_60_fps(angles, monkeypatch, fps):
    monkeypatch.setattr(ks, "MIN_ORDER_FPS", REAL_MIN_ORDER_FPS)
    assert _analyze(fps=fps)["shots"][0]["status"] != "frame_rate_too_low"


def test_set_frames_are_read_from_saved_metrics():
    assert ks.set_frames_of([{"set": {"frame": 5}}, {"set": None}, {}, {"set": {"frame": True}}]) == [5, None, None, None]


def test_report_is_labelled_and_summary_has_no_curves(angles):
    report = _analyze()
    assert report["measurement"] == "2d_image_plane_uncalibrated"
    assert report["status"] == "EXPERIMENTAL"
    summary = ks.shot_summary(report, 0)
    assert "curves" not in summary and summary["limitations"]
    assert len(report["shots"][0]["curves"]["knee"]) == FRAMES


@pytest.mark.parametrize("fps", [0, -1, float("nan"), True, "30", None])
def test_invalid_fps(fps):
    with pytest.raises(ValueError):
        ks.analyze_sequence([], [], fps)
