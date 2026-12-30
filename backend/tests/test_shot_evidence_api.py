"""Stage 2G: conservative shot-evidence adapter tests."""

from copy import deepcopy

import pytest

from app.analysis.shot_evidence_api import build_shot_evidence


def reports():
    positions = [
        {
            "frame": frame,
            "x": 120.0,
            "y": y,
            "confidence": 0.95,
            "source": "BallAnalyzer",
            "provenance": "direct_detector_output",
            "accepted_by_existing_outlier_filter": True,
            "interpolated": False,
        }
        for frame, y in enumerate(
            [180.0, 190.0, 210.0, 220.0, 230.0],
            start=1,
        )
    ]

    ball = {
        "schema_version": "1.0",
        "total_frames": 5,
        "ball_positions": positions,
        "shots": [
            {
                "shot_number": 1,
                "start_frame": 1,
                "release_frame": 1,
                "end_frame": 5,
                "ball_positions": deepcopy(positions),
            }
        ],
    }

    hoop = {
        "schema_version": "1.0",
        "total_frames": 5,
        "rim_frames": [
            {"x": 100, "y": 200, "w": 40, "h": 10}
            for _ in range(5)
        ],
        "scene_cuts": [False] * 5,
    }

    return ball, hoop


def test_candidate_crossing_never_becomes_made():
    ball, hoop = reports()
    result = build_shot_evidence(ball, hoop)

    shot = result["shots"][0]
    segment = shot["scene_segments"][0]

    assert shot["outcome"] == "unknown"
    assert segment["outcome"] == "unknown"
    assert len(segment["rim_crossings"]) == 1


def test_scene_cut_prevents_crossing():
    ball, hoop = reports()
    hoop["scene_cuts"][2] = True

    result = build_shot_evidence(ball, hoop)
    segments = result["shots"][0]["scene_segments"]

    assert [(s["start_frame"], s["end_frame"]) for s in segments] == [
        (1, 2),
        (3, 5),
    ]
    assert all(not s["rim_crossings"] for s in segments)
    assert all(s["outcome"] == "unknown" for s in segments)


def test_missing_shots_returns_empty_result():
    ball, hoop = reports()
    ball["shots"] = []

    result = build_shot_evidence(ball, hoop)

    assert result["shot_count"] == 0
    assert result["shots"] == []


def test_interpolated_observation_is_rejected():
    ball, hoop = reports()
    ball["ball_positions"][1]["interpolated"] = True

    with pytest.raises(ValueError):
        build_shot_evidence(ball, hoop)


def test_mismatched_frame_counts_are_rejected():
    ball, hoop = reports()
    hoop["total_frames"] = 6

    with pytest.raises(ValueError):
        build_shot_evidence(ball, hoop)


def test_invalid_scene_cut_flags_are_rejected():
    ball, hoop = reports()
    hoop["scene_cuts"][2] = 1

    with pytest.raises(ValueError):
        build_shot_evidence(ball, hoop)


def test_reports_are_not_mutated():
    ball, hoop = reports()
    original_ball = deepcopy(ball)
    original_hoop = deepcopy(hoop)

    build_shot_evidence(ball, hoop)

    assert ball == original_ball
    assert hoop == original_hoop


def test_tampered_per_shot_observation_is_rejected():
    ball, hoop = reports()

    # Contradicts the direct detector observation at the same frame.
    ball["shots"][0]["ball_positions"][2]["y"] = 999.0

    with pytest.raises(ValueError):
        build_shot_evidence(ball, hoop)
