import concurrent.futures
import tempfile
import uuid
from pathlib import Path

import pytest

from app.analysis.persistent_job_queue import PersistentJobQueue


def test_enqueue_and_read(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({"video_id": "example"})
    assert q.get(job)["state"] == "queued"
    assert q.get(job)["payload"]["video_id"] == "example"


def test_persistence_and_windows_cleanup():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "jobs.db"
        first = PersistentJobQueue(path)
        job = first.enqueue({"video_id": "v1"})
        second = PersistentJobQueue(path)
        assert second.get(job)["state"] == "queued"
        assert second.claim_next()["job_id"] == job
        second.complete(job, {"ok": True})
        assert first.get(job)["state"] == "completed"
    assert not path.exists()


def test_claim_complete(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    assert q.claim_next()["attempts"] == 1
    q.complete(job, {"shot_count": 2})
    assert q.get(job)["result"]["shot_count"] == 2
    assert q.claim_next() is None


def test_failure(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    q.claim_next()
    q.fail(job, "worker error")
    assert q.get(job)["state"] == "failed"


def test_unclaimed_cannot_complete(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    with pytest.raises(ValueError):
        q.complete(job, {})


def test_cannot_complete_twice(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    q.claim_next()
    q.complete(job, {})
    with pytest.raises(ValueError):
        q.complete(job, {})


def test_invalid_payload(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    with pytest.raises(ValueError):
        q.enqueue(["bad"])


def test_non_json_payload(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    with pytest.raises(TypeError):
        q.enqueue({"bad": object()})


def test_oversized_payload(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    with pytest.raises(ValueError):
        q.enqueue({"text": "x" * 70000})


def test_invalid_id(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    assert q.get("../../etc/passwd") is None
    assert q.get(str(uuid.uuid4()).upper()) is None


def test_concurrent_claim(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({"video_id": "v1"})
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: q.claim_next(), range(4)))
    claimed = [r for r in results if r is not None]
    assert len(claimed) == 1
    assert claimed[0]["job_id"] == job


def test_fifo(tmp_path):
    q = PersistentJobQueue(tmp_path / "jobs.db")
    ids = [q.enqueue({"n": n}) for n in range(3)]
    assert [q.claim_next()["job_id"] for _ in range(3)] == ids


def test_database_can_be_deleted_after_use(tmp_path):
    path = tmp_path / "jobs.db"
    q = PersistentJobQueue(path)
    q.enqueue({})
    path.unlink()
    assert not path.exists()