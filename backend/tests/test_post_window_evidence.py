import copy

import pytest

from app.analysis.post_window_evidence import (
    collect_post_window_evidence,
)


def observation(frame, x, confidence=0.9):
    return {
        "frame": frame,
        "x": float(x),
        "y": 100.0,
        "confidence": confidence,
        "source": "BallAnalyzer",
        "provenance": "direct_detector_output",
        "accepted_by_existing_outlier_filter": True,
        "interpolated": False,
    }


def reports(
    positions,
    *,
    end=10,
    total=50,
    cuts=(),
    next_shot_start=None,
):
    shots = [
        {
            "shot_number": 1,
            "start_frame": 5,
            "release_frame": 7,
            "end_frame": end,
        }
    ]

    if next_shot_start is not None:
        shots.append(
            {
                "shot_number": 2,
                "start_frame": next_shot_start,
                "release_frame": next_shot_start,
                "end_frame": min(
                    next_shot_start + 3,
                    total,
                ),
            }
        )

    ball = {
        "schema_version": "1.0",
        "total_frames": total,
        "ball_positions": positions,
        "shots": shots,
    }

    scene_cuts = [False] * total

    for frame in cuts:
        scene_cuts[frame - 1] = True

    hoop = {
        "schema_version": "1.0",
        "total_frames": total,
        "scene_cuts": scene_cuts,
    }

    return ball, hoop


def test_continuation_preserves_original_boundary():
    ball, hoop = reports([
        observation(10, 0),
        observation(11, 10),
        observation(12, 20),
    ])

    before = copy.deepcopy((ball, hoop))

    result = collect_post_window_evidence(
        ball, hoop, 1
    )

    assert result["original_end_frame"] == 10
    assert result["continuation_frames"] == [11, 12]
    assert result["outcome"] == "unknown"
    assert (ball, hoop) == before


def test_stops_at_gap_without_reconnecting():
    ball, hoop = reports([
        observation(10, 0),
        observation(11, 10),
        observation(16, 20),
        observation(17, 21),
    ])

    result = collect_post_window_evidence(
        ball, hoop, 1
    )

    assert result["continuation_frames"] == [11]
    assert result["stop_reason"] == "excessive_gap"


def test_stops_at_excessive_speed():
    ball, hoop = reports([
        observation(10, 0),
        observation(11, 66),
        observation(12, 67),
    ])

    result = collect_post_window_evidence(
        ball, hoop, 1
    )

    assert result["continuation_frames"] == []
    assert result["stop_reason"] == "excessive_speed"


def test_stops_at_low_confidence():
    ball, hoop = reports([
        observation(10, 0),
        observation(11, 10),
        observation(12, 20, confidence=0.49),
        observation(13, 30),
    ])

    result = collect_post_window_evidence(
        ball, hoop, 1
    )

    assert result["continuation_frames"] == [11]
    assert result["stop_reason"] == "low_confidence"


def test_stops_before_scene_cut():
    ball, hoop = reports(
        [
            observation(10, 0),
            observation(11, 10),
            observation(12, 20),
        ],
        cuts=(12,),
    )

    result = collect_post_window_evidence(
        ball, hoop, 1
    )

    assert result["continuation_frames"] == [11]
    assert result["stop_reason"] == "scene_cut"


def test_does_not_enter_next_shot():
    ball, hoop = reports(
        [
            observation(10, 0),
            observation(11, 10),
            observation(12, 20),
            observation(13, 30),
        ],
        next_shot_start=12,
    )

    result = collect_post_window_evidence(
        ball, hoop, 1
    )

    assert result["continuation_frames"] == [11]
    assert result["outcome"] == "unknown"


def test_rejects_interpolated_observation():
    positions = [
        observation(10, 0),
        observation(11, 10),
        observation(12, 20),
    ]
    positions[1]["interpolated"] = True

    ball, hoop = reports(positions)
    before = copy.deepcopy((ball, hoop))

    with pytest.raises(
        ValueError,
        match="invalid or untrusted ball observation",
    ):
        collect_post_window_evidence(ball, hoop, 1)

    assert (ball, hoop) == before


def test_respects_lookahead_limit():
    ball, hoop = reports([
        observation(10, 0),
        observation(11, 10),
        observation(12, 20),
        observation(13, 30),
    ])

    result = collect_post_window_evidence(
        ball, hoop, 1,
        max_lookahead_frames=2,
    )

    assert result["continuation_frames"] == [11, 12]
    assert result["outcome"] == "unknown"


def test_missing_boundary_observation_is_not_inferred():
    ball, hoop = reports([
        observation(9, 0),
        observation(11, 10),
    ])

    result = collect_post_window_evidence(
        ball, hoop, 1
    )

    assert result["continuation_frames"] == []
    assert result["stop_reason"] == "missing_boundary_observation"


def test_low_confidence_boundary_prevents_continuation():
    ball, hoop = reports([
        observation(9, 0, confidence=0.79),
        observation(10, 10, confidence=0.3337),
        observation(11, 20, confidence=0.7470),
        observation(12, 30, confidence=0.6889),
    ])

    before = copy.deepcopy((ball, hoop))

    result = collect_post_window_evidence(
        ball, hoop, 1
    )

    assert result["original_end_frame"] == 10
    assert result["continuation_frames"] == []
    assert result["stop_reason"] == "low_confidence"
    assert result["outcome"] == "unknown"
    assert (ball, hoop) == before


def test_rejects_duplicate_unselected_shot_numbers():
    ball, hoop = reports([observation(10, 0)])
    ball["shots"].extend([
        {
            "shot_number": 2,
            "start_frame": 15,
            "release_frame": 16,
            "end_frame": 20,
        },
        {
            "shot_number": 2,
            "start_frame": 25,
            "release_frame": 26,
            "end_frame": 30,
        },
    ])

    with pytest.raises(ValueError):
        collect_post_window_evidence(ball, hoop, 1)


def test_rejects_overlapping_shot_windows():
    ball, hoop = reports(
        [observation(10, 0)],
        next_shot_start=9,
    )

    with pytest.raises(ValueError):
        collect_post_window_evidence(ball, hoop, 1)


@pytest.mark.parametrize(
    "start,release,end",
    [
        (8, 7, 10),
        (5, 11, 10),
        (5, 7, 51),
        (5, True, 10),
    ],
)
def test_rejects_invalid_shot_boundaries(start, release, end):
    ball, hoop = reports([observation(10, 0)])
    ball["shots"][0].update({
        "start_frame": start,
        "release_frame": release,
        "end_frame": end,
    })

    with pytest.raises(ValueError):
        collect_post_window_evidence(ball, hoop, 1)


def test_rejects_invalid_unselected_shot_boundaries():
    ball, hoop = reports(
        [observation(10, 0)],
        next_shot_start=20,
    )
    ball["shots"][1]["release_frame"] = 19

    with pytest.raises(ValueError):
        collect_post_window_evidence(ball, hoop, 1)


def test_rejects_duplicate_observation_frames():
    ball, hoop = reports([
        observation(10, 0),
        observation(11, 10),
        observation(11, 20),
    ])

    with pytest.raises(ValueError):
        collect_post_window_evidence(ball, hoop, 1)


@pytest.mark.parametrize(
    "changes",
    [
        {"interpolated": True},
        {"provenance": "interpolated"},
        {"accepted_by_existing_outlier_filter": False},
        {"confidence": float("nan")},
        {"x": float("inf")},
    ],
)
def test_rejects_invalid_observation_outside_window(changes):
    ball, hoop = reports([
        observation(2, 0),
        observation(10, 10),
        observation(11, 20),
    ])

    ball["ball_positions"][0].update(changes)

    with pytest.raises(ValueError):
        collect_post_window_evidence(ball, hoop, 1)


@pytest.mark.parametrize(
    "report_name",
    ["ball", "hoop"],
)
def test_rejects_invalid_schema_version(report_name):
    ball, hoop = reports([
        observation(10, 0),
        observation(11, 10),
    ])

    ball["schema_version"] = "1.0"
    hoop["schema_version"] = "1.0"

    if report_name == "ball":
        ball["schema_version"] = "unsupported"
    else:
        hoop["schema_version"] = "unsupported"

    with pytest.raises(ValueError):
        collect_post_window_evidence(ball, hoop, 1)


def test_stage_2j_missing_shot_has_typed_exception():
    from app.analysis.post_window_evidence import (
        ShotNotFoundError,
    )

    ball, hoop = reports([
        observation(10, 0),
        observation(11, 10),
    ])

    with pytest.raises(ShotNotFoundError) as caught:
        collect_post_window_evidence(ball, hoop, 99)

    assert isinstance(caught.value, ValueError)
