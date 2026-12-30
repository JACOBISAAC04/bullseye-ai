"""Phase 41: frame-matched shooting-finger evidence in shot reports."""

from copy import deepcopy

import pytest

import app.analysis.single_video_follow_through_report as report_module


def make_hand(frame, side):
    return {
        "frame": frame,
        "handedness": side,
        "coordinate_system": "2d_image_pixels",
        "landmarks": {
            "index_mcp": {"x": 100.0, "y": 100.0},
            "index_tip": {"x": 120.0, "y": 100.0},
            "middle_mcp": {"x": 100.0, "y": 120.0},
            "middle_tip": {"x": 120.0, "y": 120.0},
        },
    }


def make_shot(number, frame, arm):
    return {
        "shot_number": number,
        "release_frame": frame,
        "end_frame": frame + 4,
        "arm": arm,
    }


def run(monkeypatch, shots, hands, rims):
    def fake_base(job_id, shots, pose_frames, ball_frames, fps=None):
        return {
            "shots": [
                {
                    "shot_number": shot["shot_number"],
                    "shot_outcome": "unknown",
                    "mechanics": {
                        "phases": {"follow_through": None},
                        "metrics": {
                            "shooting_finger_alignment": {
                                "status": "not_assessed",
                                "value": None,
                            }
                        }
                    },
                }
                for shot in shots
            ],
            "limitations": [],
        }

    def fake_follow(pose_frames, **kwargs):
        return {
            "status": "insufficient_evidence",
            "release_frame": kwargs["release_frame"],
        }

    monkeypatch.setattr(
        report_module,
        "analyze_single_video_shots",
        fake_base,
    )
    monkeypatch.setattr(
        report_module,
        "analyze_follow_through",
        fake_follow,
    )

    return report_module.analyze_shots_with_follow_through(
        job_id="test-job",
        shots=shots,
        pose_frames=[],
        ball_frames=[],
        hand_observations=hands,
        rim_frames=rims,
    )


def test_right_shooting_hand_uses_release_rim(monkeypatch):
    rims = [None] * 12
    rims[9] = {"x": 190, "y": 90, "w": 20, "h": 20}
    result = run(
        monkeypatch,
        [make_shot(1, 10, "right")],
        [make_hand(10, "right")],
        rims,
    )
    evidence = result["shots"][0]["shooting_finger_evidence"]
    assert evidence["status"] == "observed"
    assert evidence["index_angle_to_rim_degrees"] == pytest.approx(0)


def test_left_shooting_hand_supported(monkeypatch):
    rims = [None] * 12
    rims[9] = {"x": 190, "y": 90, "w": 20, "h": 20}
    result = run(
        monkeypatch,
        [make_shot(1, 10, "left")],
        [make_hand(10, "left")],
        rims,
    )
    assert (
        result["shots"][0]["shooting_finger_evidence"]["status"]
        == "observed"
    )


def test_missing_rim_is_unknown(monkeypatch):
    result = run(
        monkeypatch,
        [make_shot(1, 10, "right")],
        [make_hand(10, "right")],
        [None] * 12,
    )
    evidence = result["shots"][0]["shooting_finger_evidence"]
    assert evidence["status"] == "insufficient_evidence"
    assert evidence["index_angle_to_rim_degrees"] is None


def test_short_rim_sequence_is_unknown(monkeypatch):
    result = run(
        monkeypatch,
        [make_shot(1, 10, "right")],
        [make_hand(10, "right")],
        [None] * 3,
    )
    assert (
        result["shots"][0]["shooting_finger_evidence"]["status"]
        == "insufficient_evidence"
    )


def test_two_shots_use_separate_release_frames(monkeypatch):
    rims = [None] * 20
    rims[9] = {"x": 190, "y": 90, "w": 20, "h": 20}
    rims[14] = {"x": 90, "y": 190, "w": 20, "h": 20}

    result = run(
        monkeypatch,
        [
            make_shot(1, 10, "right"),
            make_shot(2, 15, "left"),
        ],
        [
            make_hand(10, "right"),
            make_hand(15, "left"),
        ],
        rims,
    )

    first, second = result["shots"]
    assert first["shooting_finger_evidence"]["status"] == "observed"
    assert second["shooting_finger_evidence"]["status"] == "observed"
    assert (
        first["shooting_finger_evidence"]["index_angle_to_rim_degrees"]
        != second["shooting_finger_evidence"]["index_angle_to_rim_degrees"]
    )


def test_finger_evidence_does_not_promote_mechanics_metric(monkeypatch):
    rims = [None] * 12
    rims[9] = {"x": 190, "y": 90, "w": 20, "h": 20}
    result = run(
        monkeypatch,
        [make_shot(1, 10, "right")],
        [make_hand(10, "right")],
        rims,
    )
    shot = result["shots"][0]
    assert shot["shooting_finger_evidence"]["technique_assessment"] is None
    assert shot["shooting_finger_evidence"]["alignment_verified"] is False
    assert (
        shot["mechanics"]["metrics"]["shooting_finger_alignment"]["status"]
        == "not_assessed"
    )


def test_input_hands_and_rims_are_not_mutated(monkeypatch):
    rims = [None] * 12
    rims[9] = {"x": 190, "y": 90, "w": 20, "h": 20}
    hands = [make_hand(10, "right")]
    before_hands = deepcopy(hands)
    before_rims = deepcopy(rims)

    run(monkeypatch, [make_shot(1, 10, "right")], hands, rims)

    assert hands == before_hands
    assert rims == before_rims


def test_non_list_rim_frames_rejected(monkeypatch):
    with pytest.raises(ValueError):
        run(
            monkeypatch,
            [make_shot(1, 10, "right")],
            [make_hand(10, "right")],
            {"10": {"x": 190, "y": 90, "w": 20, "h": 20}},
        )


def test_no_rim_argument_is_backward_compatible(monkeypatch):
    monkeypatch.setattr(
        report_module,
        "analyze_single_video_shots",
        lambda *args, **kwargs: {
            "shots": [],
            "limitations": [],
        },
    )

    result = report_module.analyze_shots_with_follow_through(
        job_id="test-job",
        shots=[],
        pose_frames=[],
        ball_frames=[],
        hand_observations=[],
    )

    assert result["shots"] == []