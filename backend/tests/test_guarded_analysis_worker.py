from pathlib import Path
from uuid import uuid4

import pytest

from app.analysis.guarded_analysis_worker import (
    make_guarded_analysis_worker,
)
from app.analysis.leased_job_queue import LeasedJobQueue
from app.analysis.leased_job_worker import process_one_leased
from app.analysis.video_output_guard import OutputAlreadyLocked


def setup(tmp_path):
    videos = tmp_path / "videos"
    output = tmp_path / "analyzed"
    videos.mkdir()
    output.mkdir()
    video = videos / "example.mp4"
    video.write_bytes(b"fake-video-bytes")
    return videos, output, video


def test_fake_analysis_succeeds(tmp_path):
    videos, output, video = setup(tmp_path)
    job = str(uuid4())
    seen = []

    def fake(path, job_id):
        seen.append((path, job_id))
        return {"shot_count": 2}

    worker = make_guarded_analysis_worker(
        output,
        analysis_function=fake,
        allowed_video_root=videos,
    )
    result = worker({"video_path": str(video), "job_id": job})
    assert result == {"shot_count": 2}
    assert seen == [(video.resolve(), job)]
    assert not list(output.glob(".bullseye-writing-*"))


def test_existing_output_is_never_overwritten(tmp_path):
    videos, output, video = setup(tmp_path)
    job = str(uuid4())
    directory = output / job
    directory.mkdir()
    marker = directory / "keep.txt"
    marker.write_text("DO NOT CHANGE", encoding="utf-8")
    called = []

    worker = make_guarded_analysis_worker(
        output,
        analysis_function=lambda *args: called.append(True) or {},
        allowed_video_root=videos,
    )
    with pytest.raises(FileExistsError):
        worker({"video_path": str(video), "job_id": job})

    assert marker.read_text(encoding="utf-8") == "DO NOT CHANGE"
    assert called == []


def test_existing_guard_blocks_analysis(tmp_path):
    videos, output, video = setup(tmp_path)
    job = str(uuid4())
    guard = output / (".bullseye-writing-" + job)
    guard.mkdir()

    worker = make_guarded_analysis_worker(
        output,
        analysis_function=lambda *args: {},
        allowed_video_root=videos,
    )
    with pytest.raises(OutputAlreadyLocked):
        worker({"video_path": str(video), "job_id": job})
    assert guard.is_dir()


def test_rejects_video_outside_upload_root(tmp_path):
    videos, output, video = setup(tmp_path)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"fake")
    worker = make_guarded_analysis_worker(
        output,
        analysis_function=lambda *args: {},
        allowed_video_root=videos,
    )
    with pytest.raises(ValueError):
        worker({
            "video_path": str(outside),
            "job_id": str(uuid4()),
        })


def test_rejects_extra_payload_fields(tmp_path):
    videos, output, video = setup(tmp_path)
    worker = make_guarded_analysis_worker(
        output,
        analysis_function=lambda *args: {},
        allowed_video_root=videos,
    )
    with pytest.raises(ValueError):
        worker({
            "video_path": str(video),
            "job_id": str(uuid4()),
            "unexpected": "field",
        })


def test_requires_explicit_analysis_function(tmp_path):
    videos, output, video = setup(tmp_path)
    with pytest.raises(TypeError):
        make_guarded_analysis_worker(
            output,
            analysis_function=None,
        )


def test_invalid_result_rejected(tmp_path):
    videos, output, video = setup(tmp_path)
    worker = make_guarded_analysis_worker(
        output,
        analysis_function=lambda *args: [],
        allowed_video_root=videos,
    )
    with pytest.raises(ValueError):
        worker({
            "video_path": str(video),
            "job_id": str(uuid4()),
        })


def test_end_to_end_fake_queue_worker(tmp_path):
    videos, output, video = setup(tmp_path)
    queue = LeasedJobQueue(tmp_path / "jobs.db")
    job = str(uuid4())

    worker = make_guarded_analysis_worker(
        output,
        analysis_function=lambda path, job_id: {
            "job_id": job_id,
            "shot_count": 4,
        },
        allowed_video_root=videos,
    )

    queue_id = queue.enqueue({
        "video_path": str(video),
        "job_id": job,
    })
    record = process_one_leased(
        queue,
        worker,
        lease_seconds=5,
        heartbeat_interval=1,
    )

    assert record["job_id"] == queue_id
    assert record["state"] == "completed"
    assert record["result"]["job_id"] == job
    assert record["result"]["shot_count"] == 4


def test_missing_video_fails_before_analysis(tmp_path):
    videos, output, video = setup(tmp_path)
    video.unlink()
    worker = make_guarded_analysis_worker(
        output,
        analysis_function=lambda *args: {},
        allowed_video_root=videos,
    )
    with pytest.raises(FileNotFoundError):
        worker({
            "video_path": str(video),
            "job_id": str(uuid4()),
        })