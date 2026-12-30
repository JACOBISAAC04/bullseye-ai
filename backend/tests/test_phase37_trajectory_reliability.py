"""Phase 37 trajectory reliability regression tests."""

from app.analysis.observed_ball_arc import analyze_observed_arc


def _frame(number, x, y, confidence=0.95, interpolated=False):
    return {
        "frame": number,
        "ball_detected": True,
        "interpolated": interpolated,
        "ball": {
            "x": x,
            "y": y,
            "confidence": confidence,
            "interpolated": interpolated,
        },
    }


def test_clean_parabola_remains_observed():
    frames = [
        _frame(i + 1, 100 + 12 * i, 300 - 28 * i + 3 * i * i)
        for i in range(8)
    ]
    result = analyze_observed_arc(
        frames, release_frame=1, end_frame=8
    )
    assert result["status"] == "observed_descriptive_only"
    assert result["trajectory_fit"]["rmse_pixels"] < 0.01
    assert result["physical_angle_calibrated"] is False


def test_interpolated_points_do_not_count_as_evidence():
    frames = [
        _frame(1, 100, 300),
        _frame(2, 112, 275, interpolated=True),
        _frame(3, 124, 255, interpolated=True),
        _frame(4, 136, 240),
    ]
    result = analyze_observed_arc(
        frames, release_frame=1, end_frame=4
    )
    assert result["status"] == "insufficient_evidence"
    assert len(result["observed_points"]) == 2


def test_single_extreme_false_detection_must_not_certify_arc():
    frames = [
        _frame(i + 1, 100 + 12 * i, 300 - 28 * i + 3 * i * i)
        for i in range(8)
    ]
    frames[4] = _frame(5, 800, 25, confidence=0.99)

    result = analyze_observed_arc(
        frames, release_frame=1, end_frame=8
    )

    assert result["status"] != "observed_descriptive_only", (
        "A high-confidence trajectory outlier must not "
        "produce an accepted arc without reliability checks"
    )


def test_irregular_noisy_trajectory_must_not_certify_arc():
    ys = [300, 270, 360, 210, 390, 180, 410, 150]
    frames = [
        _frame(i + 1, 100 + 12 * i, y)
        for i, y in enumerate(ys)
    ]

    result = analyze_observed_arc(
        frames, release_frame=1, end_frame=8
    )

    assert result["status"] != "observed_descriptive_only", (
        "A visibly inconsistent trajectory must be "
        "reported as insufficient evidence"
    )