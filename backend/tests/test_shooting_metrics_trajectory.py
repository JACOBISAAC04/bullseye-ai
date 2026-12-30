"""B2: flight velocities use only observed ball points after release."""

import pytest

from app.analysis.shooting_metrics import ShootingMetrics


def _point(frame, x, y, interpolated=False):
    return {"frame": frame, "x": float(x), "y": float(y), "interpolated": interpolated, "confidence": 0.9}


def test_possession_points_before_release_are_ignored():
    # Fast hand movement before release (frames 1-3) must not count.
    trajectory = [_point(1, 0, 0), _point(2, 300, 0), _point(3, 600, 0),
                  _point(10, 0, 0), _point(11, 3, 4), _point(12, 6, 8)]
    result = ShootingMetrics()._calculate_trajectory(trajectory, 10, 30, None)
    assert result["velocity_pair_count"] == 2
    assert result["average_velocity_pixels_per_second"] == pytest.approx(150.0)
    assert result["peak_velocity_pixels_per_second"] == pytest.approx(150.0)
    assert result["initial_velocity_pixels_per_second"] == pytest.approx(150.0)
    assert (result["point_count"], result["flight_point_count"], result["observed_flight_point_count"]) == (6, 3, 3)


def test_interpolated_points_never_contribute():
    trajectory = [_point(10, 0, 0), _point(11, 30, 40, interpolated=True), _point(12, 60, 80),
                  _point(13, 63, 84)]
    result = ShootingMetrics()._calculate_trajectory(trajectory, 10, 30, 100.0)
    # Only the observed 12 -> 13 pair is adjacent; 10 -> 12 spans an estimated point.
    assert result["velocity_pair_count"] == 1
    assert result["initial_velocity_pixels_per_second"] == pytest.approx(150.0)
    assert result["average_velocity_meters_per_second"] == pytest.approx(1.5)
    assert result["observed_flight_point_count"] == 3


def test_gaps_between_observed_points_are_not_bridged():
    trajectory = [_point(10, 0, 0), _point(13, 90, 120)]
    result = ShootingMetrics()._calculate_trajectory(trajectory, 10, 30, 100.0)
    assert result["velocity_pair_count"] == 0
    assert "average_velocity_pixels_per_second" not in result
    assert result["velocity_basis"] == "observed_adjacent_frames_after_release"


def test_no_flight_points():
    result = ShootingMetrics()._calculate_trajectory([_point(1, 0, 0)], 5, 30, None)
    assert result == {"point_count": 1, "flight_point_count": 0, "observed_flight_point_count": 0,
                      "velocity_pair_count": 0, "velocity_basis": "observed_adjacent_frames_after_release"}


def test_meters_are_none_without_scale():
    trajectory = [_point(10, 0, 0), _point(11, 3, 4)]
    result = ShootingMetrics()._calculate_trajectory(trajectory, 10, 30, None)
    assert result["peak_velocity_meters_per_second"] is None


def test_analyze_passes_release_frame(monkeypatch):
    metrics = ShootingMetrics()
    monkeypatch.setattr(metrics, "_calculate_set_metrics", lambda *a, **k: {})
    monkeypatch.setattr(metrics, "_find_release_ball", lambda release, *a, **k: (None, release, None))
    monkeypatch.setattr(metrics, "_calculate_release_metrics", lambda *a, **k: {})
    monkeypatch.setattr(metrics, "_calculate_follow_through", lambda *a, **k: {})
    shot = {"shot_number": 1, "start_frame": 1, "release_frame": 10, "end_frame": 12, "arm": "right",
            "color": (0, 0, 255),
            "trajectory": [_point(1, 0, 0), _point(2, 500, 0), _point(10, 0, 0), _point(11, 3, 4)]}
    result = metrics.analyze({"shots": [shot]}, {"frames": []}, {"frames": []}, rim_frames=None, fps=30)
    trajectory = result["shots"][0]["trajectory"]
    assert trajectory["velocity_pair_count"] == 1
    assert trajectory["peak_velocity_pixels_per_second"] == pytest.approx(150.0)
