"""Stage 2F: shot evidence JSON serialization tests."""

import json
from dataclasses import asdict

from fastapi.encoders import jsonable_encoder

from app.analysis.shot_outcome_detector import (
    ShotOutcomeDetector,
)


def make_result(with_crossing=True):
    if with_crossing:
        positions = [
            {"frame": 1, "x": 120, "y": 190, "confidence": 0.95},
            {"frame": 2, "x": 120, "y": 210, "confidence": 0.95},
            {"frame": 3, "x": 120, "y": 220, "confidence": 0.95},
            {"frame": 4, "x": 120, "y": 230, "confidence": 0.95},
        ]
    else:
        positions = [
            {"frame": 1, "x": 120, "y": 210, "confidence": 0.95},
            {"frame": 2, "x": 120, "y": 220, "confidence": 0.95},
        ]

    rims = [
        {"x": 100, "y": 200, "w": 40, "h": 10}
        for _ in positions
    ]

    return ShotOutcomeDetector().analyze(
        {"ball_positions": positions},
        {"rim_frames": rims},
        1,
        len(rims),
    )


def test_dataclass_json_round_trip_with_crossing():
    result = make_result()

    payload = asdict(result)
    decoded = json.loads(
        json.dumps(payload, allow_nan=False)
    )

    assert decoded["outcome"] == "unknown"
    assert len(decoded["rim_crossings"]) == 1
    assert len(decoded["post_crossing_evidence"]) == 1


def test_fastapi_json_round_trip_with_crossing():
    result = make_result()

    payload = jsonable_encoder(result)
    decoded = json.loads(
        json.dumps(payload, allow_nan=False)
    )

    assert decoded["outcome"] == "unknown"
    assert len(decoded["rim_crossings"]) == 1
    assert len(decoded["post_crossing_evidence"]) == 1


def test_fastapi_json_without_crossing():
    result = make_result(with_crossing=False)

    payload = jsonable_encoder(result)
    decoded = json.loads(
        json.dumps(payload, allow_nan=False)
    )

    assert decoded["outcome"] == "unknown"
    assert decoded["rim_crossings"] == []
    assert decoded["post_crossing_evidence"] == []


def test_json_preserves_accepted_and_rejected_frames():
    result = make_result()

    decoded = json.loads(
        json.dumps(jsonable_encoder(result), allow_nan=False)
    )

    assert decoded["accepted_ball_frames"] == [1, 2, 3, 4]
    assert decoded["rejected_ball_frames"] == []
    assert decoded["track_segments"] == [[1, 2, 3, 4]]


def test_json_preserves_trajectory_state():
    result = make_result()

    decoded = json.loads(
        json.dumps(jsonable_encoder(result), allow_nan=False)
    )

    evidence = decoded["post_crossing_evidence"][0]

    assert evidence["state"] == "continued_downward"
    assert evidence["crossing_end_frame"] == 2


def test_serialization_does_not_mutate_result():
    result = make_result()

    before = asdict(result)

    json.dumps(jsonable_encoder(result), allow_nan=False)

    assert asdict(result) == before
    assert result.outcome == "unknown"
