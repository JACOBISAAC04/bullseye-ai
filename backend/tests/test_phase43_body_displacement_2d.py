"""Conservative image-space hip-center displacement evidence."""

import math

import pytest


def pose(frame, left=(100, 200), right=(140, 200), visibility=0.9):
    return {
        "frame": frame,
        "pose_detected": True,
        "left_hip": {
            "x": left[0],
            "y": left[1],
            "visibility": visibility,
        },
        "right_hip": {
            "x": right[0],
            "y": right[1],
            "visibility": visibility,
        },
    }


def analyze(frames, start=10, end=20):
    from app.analysis.body_displacement_2d import analyze_body_displacement_2d

    return analyze_body_displacement_2d(
        frames,
        start_frame=start,
        end_frame=end,
    )


def test_stationary_hip_center():
    result = analyze([pose(10), pose(20)])

    assert result["status"] == "observed_descriptive_only"
    assert result["dx_2d_pixels"] == 0
    assert result["dy_2d_pixels"] == 0
    assert result["distance_2d_pixels"] == 0


def test_horizontal_displacement():
    result = analyze([
        pose(10),
        pose(20, left=(130, 200), right=(170, 200)),
    ])

    assert result["dx_2d_pixels"] == 30
    assert result["dy_2d_pixels"] == 0
    assert result["distance_2d_pixels"] == 30


def test_vertical_displacement_uses_image_coordinates():
    result = analyze([
        pose(10),
        pose(20, left=(100, 180), right=(140, 180)),
    ])

    assert result["dx_2d_pixels"] == 0
    assert result["dy_2d_pixels"] == -20
    assert result["distance_2d_pixels"] == 20


def test_diagonal_displacement():
    result = analyze([
        pose(10),
        pose(20, left=(103, 204), right=(143, 204)),
    ])

    assert result["distance_2d_pixels"] == 5


def test_both_hips_required():
    frames = [pose(10), pose(20)]
    del frames[1]["right_hip"]

    result = analyze(frames)

    assert result["status"] == "insufficient_evidence"
    assert result["distance_2d_pixels"] is None


def test_visibility_required():
    result = analyze([pose(10), pose(20, visibility=0.2)])

    assert result["status"] == "insufficient_evidence"
    assert result["distance_2d_pixels"] is None


def test_missing_visibility_is_not_trusted():
    frames = [pose(10), pose(20)]
    del frames[1]["left_hip"]["visibility"]

    result = analyze(frames)

    assert result["status"] == "insufficient_evidence"


def test_missing_exact_frame_not_interpolated():
    result = analyze([pose(10), pose(19)])

    assert result["status"] == "insufficient_evidence"
    assert result["end_frame"] == 20


def test_undetected_pose_not_used():
    frames = [pose(10), pose(20)]
    frames[1]["pose_detected"] = False

    result = analyze(frames)

    assert result["status"] == "insufficient_evidence"


def test_nonfinite_coordinates_rejected():
    frames = [pose(10), pose(20)]
    frames[1]["left_hip"]["x"] = math.nan

    result = analyze(frames)

    assert result["status"] == "insufficient_evidence"


def test_duplicate_frame_rejected():
    result = analyze([pose(10), pose(10), pose(20)])

    assert result["status"] == "insufficient_evidence"
    assert result["distance_2d_pixels"] is None


def test_not_a_physical_jump_height_or_landing_verdict():
    result = analyze([pose(10), pose(20)])

    assert result["coordinate_system"] == "2d_image_pixels"
    assert result["jump_height"] is None
    assert result["landing_assessment"] is None
    assert result["court_direction"] is None


@pytest.mark.parametrize(
    "start,end",
    [(0, 20), (10, 0), (20, 10), (True, 20), (10, 10)],
)
def test_invalid_frame_boundaries(start, end):
    with pytest.raises(ValueError):
        analyze([pose(10), pose(20)], start=start, end=end)


def test_invalid_pose_collection():
    with pytest.raises(ValueError):
        analyze(None)


def test_input_not_mutated():
    frames = [pose(10), pose(20)]
    original = repr(frames)

    analyze(frames)

    assert repr(frames) == original