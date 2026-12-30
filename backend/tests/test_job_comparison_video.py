
import json
from uuid import uuid4

import cv2
import numpy as np
import pytest

from app.analysis.job_comparison_video import (
    create_job_comparison_video,
)


def make_video(path, fps, value, frames=40):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (64, 48),
    )

    assert writer.isOpened()

    try:
        for _ in range(frames):
            writer.write(
                np.full(
                    (48, 64, 3),
                    value,
                    dtype=np.uint8,
                )
            )
    finally:
        writer.release()


@pytest.fixture
def jobs(tmp_path):
    analyzed = tmp_path / "analyzed"
    output = tmp_path / "comparisons"

    analyzed.mkdir()
    output.mkdir()

    player = uuid4()
    reference = uuid4()

    for job, fps, angle, color in (
        (player, 20.0, 80, 70),
        (reference, 10.0, 90, 150),
    ):
        directory = analyzed / str(job)
        directory.mkdir()

        payload = {
            "shots": [{
                "shot_number": 1,
                "release_frame": 10,
                "release": {
                    "elbow_angle": angle,
                },
            }]
        }

        (directory / "shooting_metrics.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

        make_video(
            directory / "shooting_analysis.mp4",
            fps,
            color,
        )

    return analyzed, output, player, reference


def call(jobs, **kwargs):
    analyzed, output, player, reference = jobs

    return create_job_comparison_video(
        analyzed,
        output,
        player,
        1,
        reference,
        1,
        **kwargs,
    )


def test_real_job_layout_renders_video(jobs):
    result = call(
        jobs,
        coach_approved=True,
        seconds_before=0.2,
        seconds_after=0.2,
    )

    output = result["video_path"]

    assert result["coach_approval_confirmed"]
    assert result["outcome"] == "unknown"
    assert result["render"]["alignment"] == (
        "independent_release_frame"
    )

    capture = cv2.VideoCapture(output)

    try:
        assert capture.isOpened()
        assert int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        ) > 0
    finally:
        capture.release()


def test_existing_artifacts_unchanged(jobs):
    analyzed, _, _, _ = jobs

    before = {
        str(path): path.read_bytes()
        for path in analyzed.rglob("*")
        if path.is_file()
    }

    call(
        jobs,
        coach_approved=True,
        seconds_before=0.2,
        seconds_after=0.2,
    )

    after = {
        str(path): path.read_bytes()
        for path in analyzed.rglob("*")
        if path.is_file()
    }

    assert before == after


def test_approval_required(jobs):
    with pytest.raises(ValueError):
        call(jobs)


def test_same_job_rejected(jobs):
    analyzed, output, player, _ = jobs

    with pytest.raises(ValueError):
        create_job_comparison_video(
            analyzed,
            output,
            player,
            1,
            player,
            1,
            coach_approved=True,
        )


def test_missing_shot_rejected(jobs):
    analyzed, output, player, reference = jobs

    with pytest.raises(ValueError):
        create_job_comparison_video(
            analyzed,
            output,
            player,
            99,
            reference,
            1,
            coach_approved=True,
        )


def test_invalid_shot_number(jobs):
    analyzed, output, player, reference = jobs

    with pytest.raises(ValueError):
        create_job_comparison_video(
            analyzed,
            output,
            player,
            0,
            reference,
            1,
            coach_approved=True,
        )


def test_out_of_range_release_rejected(jobs):
    analyzed, output, player, reference = jobs

    metrics_path = (
        analyzed
        / str(player)
        / "shooting_metrics.json"
    )

    payload = json.loads(
        metrics_path.read_text(encoding="utf-8")
    )

    payload["shots"][0]["release_frame"] = 999

    metrics_path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        create_job_comparison_video(
            analyzed,
            output,
            player,
            1,
            reference,
            1,
            coach_approved=True,
        )

    assert list(output.iterdir()) == []


def test_missing_video_rejected(jobs):
    analyzed, output, player, reference = jobs

    (
        analyzed
        / str(player)
        / "shooting_analysis.mp4"
    ).unlink()

    with pytest.raises(FileNotFoundError):
        create_job_comparison_video(
            analyzed,
            output,
            player,
            1,
            reference,
            1,
            coach_approved=True,
        )

    assert list(output.iterdir()) == []
