"""Comprehensive Stage 2A rim-crossing tests."""

import pytest

from app.analysis.rim_crossing_evidence import (
    detect_rim_crossings,
)


def ball(frame, x, y):
    return {"frame": frame, "x": x, "y": y}


def rim(x=100, y=200, w=40, h=10):
    return {"x": x, "y": y, "w": w, "h": h}


def detect(positions, rims, segments, gap=3):
    return detect_rim_crossings(
        positions,
        rims,
        segments,
        max_continuity_gap_frames=gap,
    )


def test_basic_downward_crossing():
    result = detect(
        [ball(1, 120, 190), ball(2, 120, 210)],
        [rim(), rim()],
        ((1, 2),),
    )

    assert len(result) == 1
    assert result[0].start_frame == 1
    assert result[0].end_frame == 2
    assert result[0].crossing_x == 120
    assert result[0].crossing_y == 200
    assert result[0].interpolation_fraction == 0.5


def test_upward_crossing_rejected():
    assert detect(
        [ball(1, 120, 210), ball(2, 120, 190)],
        [rim(), rim()],
        ((1, 2),),
    ) == ()


def test_moving_rim_interpolation():
    result = detect(
        [ball(1, 120, 190), ball(2, 130, 220)],
        [rim(x=100, y=200), rim(x=110, y=210)],
        ((1, 2),),
    )

    assert len(result) == 1
    assert result[0].crossing_x == pytest.approx(125)
    assert result[0].crossing_y == pytest.approx(205)
    assert result[0].interpolation_fraction == pytest.approx(0.5)


def test_frame_alignment_uses_one_based_ball_frames():
    result = detect(
        [ball(2, 120, 190), ball(3, 120, 210)],
        [
            rim(y=500),
            rim(y=200),
            rim(y=200),
        ],
        ((2, 3),),
    )

    assert len(result) == 1
    assert result[0].start_frame == 2
    assert result[0].end_frame == 3


def test_disconnected_segments_do_not_cross():
    assert detect(
        [ball(1, 120, 190), ball(2, 120, 210)],
        [rim(), rim()],
        ((1,), (2,)),
    ) == ()


def test_excessive_gap_suppresses_crossing():
    assert detect(
        [ball(1, 120, 190), ball(5, 120, 210)],
        [rim()] * 5,
        ((1, 5),),
    ) == ()


def test_exact_gap_threshold_allowed():
    result = detect(
        [ball(1, 120, 190), ball(4, 120, 210)],
        [rim()] * 4,
        ((1, 4),),
    )

    assert len(result) == 1


def test_invalid_rim_suppresses_crossing():
    assert detect(
        [ball(1, 120, 190), ball(2, 120, 210)],
        [rim(), rim(w=0)],
        ((1, 2),),
    ) == ()


def test_duplicate_ball_frame_suppresses_crossing():
    assert detect(
        [
            ball(1, 120, 190),
            ball(1, 125, 190),
            ball(2, 120, 210),
        ],
        [rim(), rim()],
        ((1, 2),),
    ) == ()


def test_missing_observation_suppresses_crossing():
    assert detect(
        [ball(1, 120, 190)],
        [rim(), rim()],
        ((1, 2),),
    ) == ()


def test_nan_coordinate_suppresses_crossing():
    assert detect(
        [ball(1, float("nan"), 190), ball(2, 120, 210)],
        [rim(), rim()],
        ((1, 2),),
    ) == ()


def test_empty_inputs_return_no_crossing():
    assert detect([], [], ()) == ()


@pytest.mark.parametrize(
    "gap",
    [0, -1, 1.5, True],
)
def test_invalid_gap_rejected(gap):
    with pytest.raises(ValueError):
        detect([], [], (), gap=gap)


def test_inputs_are_not_mutated():
    positions = [
        ball(1, 120, 190),
        ball(2, 120, 210),
    ]
    rims = [rim(), rim()]

    original_positions = [dict(p) for p in positions]
    original_rims = [dict(r) for r in rims]

    detect(positions, rims, ((1, 2),))

    assert positions == original_positions
    assert rims == original_rims


def test_horizontal_boundary_is_inclusive():
    result = detect(
        [ball(1, 100, 190), ball(2, 100, 210)],
        [rim(), rim()],
        ((1, 2),),
    )

    assert len(result) == 1


def test_outside_horizontal_boundary_rejected():
    assert detect(
        [ball(1, 99, 190), ball(2, 99, 210)],
        [rim(), rim()],
        ((1, 2),),
    ) == ()
