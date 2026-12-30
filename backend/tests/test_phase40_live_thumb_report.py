"""Phase 40: per-shot support-thumb report integration contract."""

from copy import deepcopy
from unittest.mock import patch

import pytest

from app.analysis.single_video_follow_through_report import (
    analyze_shots_with_follow_through,
)


def hand(side, frame=12):
    return {
        "frame": frame,
        "handedness": side,
        "landmarks": {
            "wrist": {"x": 100.0, "y": 100.0},
            "thumb_cmc": {"x": 110.0, "y": 90.0},
            "thumb_mcp": {"x": 120.0, "y": 80.0},
            "thumb_ip": {"x": 130.0, "y": 70.0},
            "thumb_tip": {"x": 140.0, "y": 60.0},
        },
    }


def fake_report(*args, **kwargs):
    shots = args[1]
    return {
        "shots": [
            {
                "shot_number": shot["shot_number"],
                "shot_outcome": "unknown",
                "mechanics": {
                    "phases": {"follow_through": None},
                    "metrics": {
                        "support_thumb_thumbing": {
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


def fake_follow(*args, **kwargs):
    return {
        "status": "insufficient_evidence",
        "release_frame": kwargs["release_frame"],
        "follow_through_frame": None,
    }


def run_report(shots, observations):
    with patch(
        "app.analysis.single_video_follow_through_report."
        "analyze_single_video_shots",
        side_effect=fake_report,
    ), patch(
        "app.analysis.single_video_follow_through_report."
        "analyze_follow_through",
        side_effect=fake_follow,
    ):
        return analyze_shots_with_follow_through(
            "00000000-0000-4000-8000-000000000001",
            shots,
            [],
            [],
            hand_observations=observations,
        )


def shot(arm="right", number=1):
    return {
        "shot_number": number,
        "arm": arm,
        "release_frame": 12,
        "end_frame": 18,
    }


def test_right_shooter_gets_left_support_thumb_evidence():
    report = run_report([shot()], [hand("left")])
    evidence = report["shots"][0]["support_thumb_evidence"]

    assert evidence["support_hand"] == "left"
    assert evidence["status"] == "observed_descriptive_only"
    assert evidence["thumbing_detected"] is None


def test_left_shooter_gets_right_support_thumb_evidence():
    report = run_report(
        [shot(arm="left")],
        [hand("right")],
    )
    evidence = report["shots"][0]["support_thumb_evidence"]

    assert evidence["support_hand"] == "right"
    assert evidence["status"] == "observed_descriptive_only"
    assert evidence["thumbing_detected"] is None


def test_missing_hand_evidence_stays_unknown():
    report = run_report([shot()], [])
    evidence = report["shots"][0]["support_thumb_evidence"]

    assert evidence["status"] == "insufficient_evidence"
    assert evidence["thumb_landmarks_2d"] is None
    assert evidence["thumbing_detected"] is None


def test_thumb_evidence_does_not_change_mechanics_metric():
    report = run_report([shot()], [hand("left")])
    metric = report["shots"][0]["mechanics"]["metrics"][
        "support_thumb_thumbing"
    ]

    assert metric["status"] == "not_assessed"
    assert metric["value"] is None


def test_input_observations_are_not_mutated():
    observations = [hand("left")]
    original = deepcopy(observations)

    run_report([shot()], observations)

    assert observations == original


def test_two_shots_receive_independent_evidence():
    shots = [
        shot(arm="right", number=1),
        shot(arm="left", number=2),
    ]

    report = run_report(
        shots,
        [hand("left"), hand("right")],
    )

    assert len(report["shots"]) == 2
    assert report["shots"][0]["support_thumb_evidence"][
        "support_hand"
    ] == "left"
    assert report["shots"][1]["support_thumb_evidence"][
        "support_hand"
    ] == "right"


def test_invalid_hand_observations_rejected():
    with pytest.raises(ValueError):
        run_report([shot()], "not a list")