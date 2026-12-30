"""Tests for the isolated Bullseye worker adapter foundation."""

from uuid import uuid4

import pytest

from app.analysis.worker_adapter import execute_worker_analysis, validate_worker_inputs


def test_accepts_valid_video_and_job_id(tmp_path):
    video = tmp_path / "shot.mp4"
    video.write_bytes(b"test")

    path, job_id = validate_worker_inputs(video, str(uuid4()))

    assert path == video
    assert job_id


def test_rejects_missing_video(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_worker_inputs(tmp_path / "missing.mp4", str(uuid4()))


def test_rejects_unsupported_extension(tmp_path):
    video = tmp_path / "shot.txt"
    video.write_bytes(b"test")

    with pytest.raises(ValueError, match="Unsupported"):
        validate_worker_inputs(video, str(uuid4()))


def test_rejects_invalid_job_id(tmp_path):
    video = tmp_path / "shot.mp4"
    video.write_bytes(b"test")

    with pytest.raises(ValueError, match="UUID"):
        validate_worker_inputs(video, "not-a-uuid")


def test_rejects_non_v4_uuid(tmp_path):
    video = tmp_path / "shot.mp4"
    video.write_bytes(b"test")

    with pytest.raises(ValueError, match="UUIDv4"):
        validate_worker_inputs(video, "00000000-0000-1000-8000-000000000000")


def test_executes_fake_analysis(tmp_path):
    video = tmp_path / "shot.mp4"
    video.write_bytes(b"test")

    expected_id = str(uuid4())
    calls = []

    def fake_analysis(path, job_id):
        calls.append((path, job_id))
        return {"shot_count": 3}

    result = execute_worker_analysis(
        video, expected_id, analysis_function=fake_analysis
    )

    assert result == {"shot_count": 3}
    assert calls == [(video, expected_id)]


def test_rejects_invalid_inputs_before_fake_analysis(tmp_path):
    calls = []

    def fake_analysis(path, job_id):
        calls.append((path, job_id))

    with pytest.raises(FileNotFoundError):
        execute_worker_analysis(
            tmp_path / "missing.mp4",
            str(uuid4()),
            analysis_function=fake_analysis,
        )

    assert calls == []