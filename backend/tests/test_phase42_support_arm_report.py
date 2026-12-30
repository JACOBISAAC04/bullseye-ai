"""Phase 42 support-arm report integration contract."""

from copy import deepcopy

import pytest

import app.analysis.single_video_follow_through_report as module


def point(x, y):
    return {"x": x, "y": y, "visibility": 0.95}


def pose(frame, side):
    return {
        "frame": frame,
        "pose_detected": True,
        f"{side}_shoulder": point(100, 100),
        f"{side}_elbow": point(100, 150),
        f"{side}_wrist": point(150, 150),
    }


def shot(number, frame, arm):
    return {
        "shot_number": number,
        "release_frame": frame,
        "end_frame": frame + 4,
        "arm": arm,
    }


def run(monkeypatch, shots, frames):
    def fake_base(job_id, shots, pose_frames, ball_frames, fps=None):
        return {
            "shots": [
                {
                    "shot_number": item["shot_number"],
                    "shot_outcome": "unknown",
                    "mechanics": {
                        "phases": {"follow_through": None},
                        "metrics": {
                            "support_hand_position": {
                                "state": "not_assessed",
                                "value": None,
                            },
                            "grip_assessment": {
                                "state": "not_assessed",
                                "value": None,
                            },
                        }
                    },
                }
                for item in shots
            ],
            "limitations": [],
        }

    monkeypatch.setattr(
        module,
        "analyze_single_video_shots",
        fake_base,
    )

    monkeypatch.setattr(
        module,
        "analyze_follow_through",
        lambda *args, **kwargs: {
            "status": "insufficient_evidence",
        },
    )

    return module.analyze_shots_with_follow_through(
        job_id="test-job",
        shots=shots,
        pose_frames=frames,
        ball_frames=[],
        hand_observations=[],
        rim_frames=[],
    )


def test_right_shooter_gets_left_support_arm(monkeypatch):
    result = run(
        monkeypatch,
        [shot(1, 10, "right")],
        [pose(10, "left")],
    )
    evidence = result["shots"][0]["support_arm_evidence"]
    assert evidence["status"] == "observed_descriptive_only"
    assert evidence["support_hand"] == "left"
    assert evidence["elbow_angle_2d_degrees"] == pytest.approx(90)


def test_left_shooter_gets_right_support_arm(monkeypatch):
    result = run(
        monkeypatch,
        [shot(1, 10, "left")],
        [pose(10, "right")],
    )
    evidence = result["shots"][0]["support_arm_evidence"]
    assert evidence["status"] == "observed_descriptive_only"
    assert evidence["support_hand"] == "right"


def test_each_shot_uses_own_release_frame(monkeypatch):
    result = run(
        monkeypatch,
        [
            shot(1, 10, "right"),
            shot(2, 20, "left"),
        ],
        [
            pose(10, "left"),
            pose(20, "right"),
        ],
    )
    first, second = result["shots"]
    assert first["support_arm_evidence"]["evidence_frame"] == 10
    assert second["support_arm_evidence"]["evidence_frame"] == 20


def test_missing_release_pose_remains_unknown(monkeypatch):
    result = run(
        monkeypatch,
        [shot(1, 10, "right")],
        [pose(9, "left")],
    )
    evidence = result["shots"][0]["support_arm_evidence"]
    assert evidence["status"] == "insufficient_evidence"
    assert evidence["elbow_angle_2d_degrees"] is None


def test_grip_and_support_position_not_promoted(monkeypatch):
    result = run(
        monkeypatch,
        [shot(1, 10, "right")],
        [pose(10, "left")],
    )
    shot_report = result["shots"][0]
    evidence = shot_report["support_arm_evidence"]
    assert evidence["grip_assessment"] is None
    assert evidence["ball_contact_verified"] is False
    assert evidence["technique_assessment"] is None

    metrics = shot_report["mechanics"]["metrics"]
    assert metrics["support_hand_position"]["state"] == "not_assessed"
    assert metrics["grip_assessment"]["state"] == "not_assessed"


def test_does_not_mutate_pose_frames(monkeypatch):
    frames = [pose(10, "left")]
    original = deepcopy(frames)

    run(monkeypatch, [shot(1, 10, "right")], frames)

    assert frames == original


def test_empty_shots_remain_supported(monkeypatch):
    result = run(monkeypatch, [], [])
    assert result["shots"] == []