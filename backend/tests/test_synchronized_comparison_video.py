
import cv2
import numpy as np
import pytest

from app.analysis.synchronized_comparison_video import (
    render_synchronized_comparison,
)


def make_video(path, fps, color, count=40):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (64, 48),
    )

    assert writer.isOpened()

    for index in range(count):
        frame = np.full(
            (48, 64, 3),
            color,
            dtype=np.uint8,
        )

        cv2.putText(
            frame,
            str(index),
            (5, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

        writer.write(frame)

    writer.release()


@pytest.fixture
def videos(tmp_path):
    player = tmp_path / "player.mp4"
    reference = tmp_path / "reference.mp4"

    make_video(player, 20.0, 70)
    make_video(reference, 10.0, 150)

    return player, reference


def test_synchronized_video_created(videos, tmp_path):
    player, reference = videos
    output = tmp_path / "comparison.mp4"

    result = render_synchronized_comparison(
        player,
        reference,
        20,
        10,
        output,
        seconds_before=0.5,
        seconds_after=0.5,
        output_fps=10,
        panel_width=160,
        panel_height=120,
    )

    assert output.is_file()
    assert result["alignment"] == (
        "independent_release_frame"
    )
    assert result["outcome"] == "unknown"

    capture = cv2.VideoCapture(str(output))

    try:
        assert capture.isOpened()
        assert int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        ) == 320
        assert int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        ) == 120
    finally:
        capture.release()


def test_inputs_are_read_only(videos, tmp_path):
    player, reference = videos

    before = (
        player.read_bytes(),
        reference.read_bytes(),
    )

    render_synchronized_comparison(
        player,
        reference,
        20,
        10,
        tmp_path / "result.mp4",
        seconds_before=0.2,
        seconds_after=0.2,
        panel_width=160,
        panel_height=120,
    )

    assert (
        player.read_bytes(),
        reference.read_bytes(),
    ) == before


def test_refuses_overwrite(videos, tmp_path):
    player, reference = videos

    output = tmp_path / "existing.mp4"
    output.write_bytes(b"existing")

    with pytest.raises(FileExistsError):
        render_synchronized_comparison(
            player,
            reference,
            20,
            10,
            output,
        )

    assert output.read_bytes() == b"existing"


def test_invalid_release_frame(videos, tmp_path):
    player, reference = videos

    with pytest.raises(ValueError):
        render_synchronized_comparison(
            player,
            reference,
            -1,
            10,
            tmp_path / "bad.mp4",
        )


def test_out_of_range_release_frame(videos, tmp_path):
    player, reference = videos

    with pytest.raises(ValueError):
        render_synchronized_comparison(
            player,
            reference,
            999,
            10,
            tmp_path / "bad.mp4",
        )


def test_duration_limit(videos, tmp_path):
    player, reference = videos

    with pytest.raises(ValueError):
        render_synchronized_comparison(
            player,
            reference,
            20,
            10,
            tmp_path / "bad.mp4",
            seconds_before=100,
            seconds_after=100,
        )
