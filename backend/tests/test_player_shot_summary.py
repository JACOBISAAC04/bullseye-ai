import json
from copy import deepcopy
from uuid import uuid4

import pytest
from legacy_auth_client import LegacyAuthClient as TestClient
from app.main import app
from app.api import video
from app.analysis.player_shot_summary import build_player_shot_summary


client = TestClient(app)


def example_review(
    *,
    frames=None,
    stop_reason="excessive_gap",
):
    if frames is None:
        frames = [11, 12]

    return {
        "schema_version": "1.0",
        "shot_number": 1,
        "outcome": "unknown",
        "original_evidence": {
            "shot_number": 1,
            "start_frame": 5,
            "release_frame": 7,
            "end_frame": 10,
            "outcome": "unknown",
        },
        "post_window_evidence": {
            "shot_number": 1,
            "original_end_frame": 10,
            "maximum_inspected_frame": 40,
            "continuation_frames": frames,
            "stop_reason": stop_reason,
            "outcome": "unknown",
        },
    }


def make_reports():
    positions = [
        {
            "frame": frame,
            "x": 120.0,
            "y": float(180 + frame * 10),
            "confidence": 0.95,
            "source": "BallAnalyzer",
            "provenance": "direct_detector_output",
            "accepted_by_existing_outlier_filter": True,
            "interpolated": False,
        }
        for frame in range(1, 6)
    ]

    return (
        {
            "schema_version": "1.0",
            "total_frames": 5,
            "ball_positions": positions,
            "shots": [{
                "shot_number": 1,
                "start_frame": 1,
                "release_frame": 1,
                "end_frame": 5,
                "ball_positions": deepcopy(positions),
            }],
        },
        {
            "schema_version": "1.0",
            "total_frames": 5,
            "rim_frames": [
                {"x": 100, "y": 200, "w": 40, "h": 10}
                for _ in range(5)
            ],
            "scene_cuts": [False] * 5,
        },
    )


def test_summary_is_read_only():
    review = example_review()
    before = deepcopy(review)

    result = build_player_shot_summary(review)

    assert review == before
    assert result["outcome"] == "unknown"
    assert result["additional_observed_frames"] == 2
    assert result["last_additional_frame"] == 12
    assert result["tracking_stop_reason"] == "excessive_gap"


@pytest.mark.parametrize(
    "reason",
    [
        "low_confidence",
        "excessive_gap",
        "excessive_speed",
        "scene_cut",
        "missing_boundary_observation",
        "lookahead_exhausted",
    ],
)
def test_known_stop_reasons(reason):
    result = build_player_shot_summary(
        example_review(stop_reason=reason)
    )
    assert result["tracking_explanation"]
    assert result["outcome"] == "unknown"


@pytest.mark.parametrize(
    "change",
    [
        {"outcome": "made"},
        {"outcome": "missed"},
        {"shot_number": 0},
        {"schema_version": "2.0"},
    ],
)
def test_invalid_top_level_review_rejected(change):
    review = example_review()
    review.update(change)

    with pytest.raises(ValueError):
        build_player_shot_summary(review)


def test_inconsistent_shot_numbers_rejected():
    review = example_review()
    review["post_window_evidence"]["shot_number"] = 2

    with pytest.raises(ValueError):
        build_player_shot_summary(review)


def test_modified_original_boundary_rejected():
    review = example_review()
    review["post_window_evidence"]["original_end_frame"] = 11

    with pytest.raises(ValueError):
        build_player_shot_summary(review)


@pytest.mark.parametrize(
    "frames",
    [[10], [12, 11], [11, 11], [41]],
)
def test_invalid_continuation_frames_rejected(frames):
    with pytest.raises(ValueError):
        build_player_shot_summary(
            example_review(frames=frames)
        )


def test_unknown_stop_reason_rejected():
    with pytest.raises(ValueError):
        build_player_shot_summary(
            example_review(stop_reason="invented")
        )


def test_zero_continuation_frames():
    result = build_player_shot_summary(
        example_review(
            frames=[],
            stop_reason="low_confidence",
        )
    )

    assert result["additional_observed_frames"] == 0
    assert result["last_additional_frame"] is None
    assert result["outcome"] == "unknown"


@pytest.fixture
def isolated_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "ANALYZED_DIR", tmp_path)
    return tmp_path


def endpoint(job_id, shot_number=1):
    return (
        f"/video/results/{job_id}/shots/"
        f"{shot_number}/player-summary"
    )


def write_reports(root, job_id, ball=None, hoop=None):
    directory = root / str(job_id)
    directory.mkdir()

    if ball is not None:
        (directory / "ball_observations.json").write_text(
            json.dumps(ball), encoding="utf-8"
        )

    if hoop is not None:
        (directory / "hoop_observations.json").write_text(
            json.dumps(hoop), encoding="utf-8"
        )

    return directory


def test_player_summary_endpoint_read_only(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    directory = write_reports(
        isolated_reports, job_id, ball, hoop
    )

    paths = [
        directory / "ball_observations.json",
        directory / "hoop_observations.json",
    ]
    before = [path.read_bytes() for path in paths]

    response = client.get(endpoint(job_id))

    assert response.status_code == 200
    result = response.json()

    assert result["shot_number"] == 1
    assert result["outcome"] == "unknown"
    assert result["additional_observed_frames"] == 0
    assert result["end_frame"] == 5
    assert [path.read_bytes() for path in paths] == before


def test_player_summary_missing_reports(isolated_reports):
    assert client.get(endpoint(uuid4())).status_code == 404


def test_player_summary_missing_shot(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    write_reports(isolated_reports, job_id, ball, hoop)

    assert client.get(endpoint(job_id, 99)).status_code == 404


@pytest.mark.parametrize("number", [0, -1])
def test_player_summary_invalid_shot_number(
    isolated_reports, number
):
    assert (
        client.get(endpoint(uuid4(), number)).status_code
        == 422
    )


def test_player_summary_invalid_schema(isolated_reports):
    job_id = uuid4()
    ball, hoop = make_reports()
    ball["schema_version"] = "invalid"
    write_reports(isolated_reports, job_id, ball, hoop)

    assert client.get(endpoint(job_id)).status_code == 422


def test_player_summary_interpolated_rejected(
    isolated_reports,
):
    job_id = uuid4()
    ball, hoop = make_reports()

    ball["ball_positions"][0]["interpolated"] = True
    ball["shots"][0]["ball_positions"][0]["interpolated"] = True

    write_reports(isolated_reports, job_id, ball, hoop)

    assert client.get(endpoint(job_id)).status_code == 422
