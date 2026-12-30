
import json
from uuid import uuid4

import cv2
import numpy as np
import pytest

from app.analysis.side_by_side_review import (
    inspect_side_by_side_jobs,
    render_release_preview,
)


def make_video(path, value):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        20.0,
        (64, 48),
    )

    assert writer.isOpened()

    for _ in range(5):
        writer.write(
            np.full(
                (48, 64, 3),
                value,
                dtype=np.uint8,
            )
        )

    writer.release()


def metrics(angle):
    return {
        "shots": [{
            "shot_number": 1,
            "release_frame": 2,
            "release": {
                "elbow_angle": angle,
            },
        }]
    }


@pytest.fixture
def jobs(tmp_path):
    player = uuid4()
    reference = uuid4()

    for job, angle, color in (
        (player, 80, 70),
        (reference, 90, 150),
    ):
        directory = tmp_path / str(job)
        directory.mkdir()

        (directory / "shooting_metrics.json").write_text(
            json.dumps(metrics(angle)),
            encoding="utf-8",
        )

        make_video(
            directory / "analyzed.mp4",
            color,
        )

    return tmp_path, player, reference


def test_inspection_is_read_only(jobs):
    root, player, reference = jobs

    paths = list(root.rglob("*"))
    files = [p for p in paths if p.is_file()]

    before = {
        str(path): path.read_bytes()
        for path in files
    }

    result = inspect_side_by_side_jobs(
        root,
        player,
        reference,
        1,
        coach_approved=True,
    )

    assert result["coach_approval_confirmed"]
    assert len(result["player_videos"]) == 1
    assert len(result["reference_videos"]) == 1
    assert result["comparison"]["shots"][0][
        "outcome"
    ] == "unknown"

    assert {
        str(path): path.read_bytes()
        for path in files
    } == before


def test_approval_required(jobs):
    root, player, reference = jobs

    with pytest.raises(ValueError):
        inspect_side_by_side_jobs(
            root, player, reference, 1
        )


def test_same_job_rejected(jobs):
    root, player, _ = jobs

    with pytest.raises(ValueError):
        inspect_side_by_side_jobs(
            root,
            player,
            player,
            1,
            coach_approved=True,
        )


def test_missing_reference_shot(jobs):
    root, player, reference = jobs

    with pytest.raises(ValueError):
        inspect_side_by_side_jobs(
            root,
            player,
            reference,
            99,
            coach_approved=True,
        )


def test_preview_output(jobs, tmp_path):
    root, player, reference = jobs

    output = tmp_path / "preview.png"

    result = render_release_preview(
        root / str(player) / "analyzed.mp4",
        root / str(reference) / "analyzed.mp4",
        2,
        2,
        output,
    )

    assert output.is_file()
    assert result["width"] == 960
    assert result["height"] == 540


def test_preview_does_not_overwrite(jobs, tmp_path):
    root, player, reference = jobs

    output = tmp_path / "preview.png"
    output.write_bytes(b"existing")

    with pytest.raises(FileExistsError):
        render_release_preview(
            root / str(player) / "analyzed.mp4",
            root / str(reference) / "analyzed.mp4",
            2,
            2,
            output,
        )

    assert output.read_bytes() == b"existing"


def test_invalid_frame_rejected(jobs, tmp_path):
    root, player, reference = jobs

    with pytest.raises(ValueError):
        render_release_preview(
            root / str(player) / "analyzed.mp4",
            root / str(reference) / "analyzed.mp4",
            -1,
            2,
            tmp_path / "preview.png",
        )
