"""Phase 40: bounded release-window hand observation contract."""

import pytest

from app.analysis.release_window_hands import (
    select_release_window_frames,
    observe_release_window_hands,
)


def test_selects_three_frames_each_side_of_release():
    selected = select_release_window_frames(
        [{"release_frame": 12}],
        total_frames=30,
        window_frames=3,
    )

    assert selected == [9, 10, 11, 12, 13, 14, 15]


def test_clamps_window_to_video_bounds():
    selected = select_release_window_frames(
        [{"release_frame": 2}],
        total_frames=5,
        window_frames=3,
    )

    assert selected == [1, 2, 3, 4, 5]


def test_deduplicates_overlapping_shot_windows():
    selected = select_release_window_frames(
        [
            {"release_frame": 10},
            {"release_frame": 12},
        ],
        total_frames=30,
        window_frames=2,
    )

    assert selected == [8, 9, 10, 11, 12, 13, 14]


def test_no_shots_selects_no_frames():
    assert select_release_window_frames(
        [],
        total_frames=100,
    ) == []


def test_invalid_release_frame_rejected():
    with pytest.raises(ValueError):
        select_release_window_frames(
            [{"release_frame": 0}],
            total_frames=30,
        )


def test_release_outside_video_rejected():
    with pytest.raises(ValueError):
        select_release_window_frames(
            [{"release_frame": 31}],
            total_frames=30,
        )


def test_invalid_window_rejected():
    with pytest.raises(ValueError):
        select_release_window_frames(
            [{"release_frame": 12}],
            total_frames=30,
            window_frames=-1,
        )


def test_missing_video_returns_no_observations(tmp_path):
    missing = tmp_path / "missing.mp4"

    result = observe_release_window_hands(
        str(missing),
        shots=[{"release_frame": 12}],
        pose_frames=[],
        total_frames=30,
    )

    assert result == []


def test_no_shots_does_not_open_video(tmp_path):
    missing = tmp_path / "missing.mp4"

    result = observe_release_window_hands(
        str(missing),
        shots=[],
        pose_frames=[],
        total_frames=30,
    )

    assert result == []


def test_invalid_pose_frames_rejected(tmp_path):
    with pytest.raises(ValueError):
        observe_release_window_hands(
            str(tmp_path / "missing.mp4"),
            shots=[{"release_frame": 12}],
            pose_frames="not a list",
            total_frames=30,
        )