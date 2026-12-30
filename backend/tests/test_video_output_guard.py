import threading
from uuid import uuid4

import pytest

from app.analysis.video_output_guard import (
    OutputAlreadyLocked,
    exclusive_video_output,
)


def test_guard_yields_job_directory_without_creating_it(tmp_path):
    job = str(uuid4())
    with exclusive_video_output(tmp_path, job) as output:
        assert output == tmp_path / job
        assert not output.exists()
    assert not (tmp_path / (".bullseye-writing-" + job)).exists()


def test_duplicate_writer_blocked(tmp_path):
    job = str(uuid4())
    with exclusive_video_output(tmp_path, job):
        with pytest.raises(OutputAlreadyLocked):
            with exclusive_video_output(tmp_path, job):
                pass


def test_other_job_allowed(tmp_path):
    first, second = str(uuid4()), str(uuid4())
    with exclusive_video_output(tmp_path, first):
        with exclusive_video_output(tmp_path, second):
            pass


def test_exception_releases_guard(tmp_path):
    job = str(uuid4())
    with pytest.raises(RuntimeError):
        with exclusive_video_output(tmp_path, job):
            raise RuntimeError("fake failure")
    with exclusive_video_output(tmp_path, job):
        pass


def test_existing_guard_is_not_removed(tmp_path):
    job = str(uuid4())
    guard = tmp_path / (".bullseye-writing-" + job)
    guard.mkdir()
    with pytest.raises(OutputAlreadyLocked):
        with exclusive_video_output(tmp_path, job):
            pass
    assert guard.is_dir()


def test_invalid_job_rejected(tmp_path):
    for job in ("../../outside", "not-a-uuid", str(uuid4()).upper()):
        with pytest.raises(ValueError):
            with exclusive_video_output(tmp_path, job):
                pass


def test_missing_root_does_not_create_it(tmp_path):
    root = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        with exclusive_video_output(root, str(uuid4())):
            pass
    assert not root.exists()


def test_competing_threads_only_one_writer(tmp_path):
    job = str(uuid4())
    entered = threading.Event()
    release = threading.Event()
    outcomes = []

    def first_writer():
        with exclusive_video_output(tmp_path, job):
            entered.set()
            assert release.wait(timeout=5)

    thread = threading.Thread(target=first_writer)
    thread.start()
    try:
        assert entered.wait(timeout=5)
        try:
            with exclusive_video_output(tmp_path, job):
                outcomes.append("unexpected")
        except OutputAlreadyLocked:
            outcomes.append("blocked")
    finally:
        release.set()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert outcomes == ["blocked"]