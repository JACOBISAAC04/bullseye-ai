import pytest

from app.analysis.background_job_worker import (
    process_batch,
    process_one,
)
from app.analysis.persistent_job_queue import PersistentJobQueue


def test_empty_queue(tmp_path):
    queue = PersistentJobQueue(tmp_path / "jobs.db")
    called = []
    assert process_one(queue, lambda payload: called.append(payload)) is None
    assert called == []


def test_success(tmp_path):
    queue = PersistentJobQueue(tmp_path / "jobs.db")
    job_id = queue.enqueue({"video_id": "v1"})
    seen = []

    def fake_worker(payload):
        seen.append(payload["video_id"])
        return {"shot_count": 3}

    result = process_one(queue, fake_worker)

    assert seen == ["v1"]
    assert result["job_id"] == job_id
    assert result["state"] == "completed"
    assert result["result"] == {"shot_count": 3}
    assert result["attempts"] == 1


def test_worker_failure(tmp_path):
    queue = PersistentJobQueue(tmp_path / "jobs.db")
    job_id = queue.enqueue({})

    def failing_worker(payload):
        raise RuntimeError("private path or secret")

    result = process_one(queue, failing_worker)
    assert result["job_id"] == job_id
    assert result["state"] == "failed"
    assert result["error"] == "RuntimeError"
    assert "secret" not in result["error"]


def test_invalid_worker_result(tmp_path):
    queue = PersistentJobQueue(tmp_path / "jobs.db")
    queue.enqueue({})
    result = process_one(queue, lambda payload: ["invalid"])
    assert result["state"] == "failed"
    assert result["error"] == "ValueError"


def test_batch_limit(tmp_path):
    queue = PersistentJobQueue(tmp_path / "jobs.db")
    ids = [queue.enqueue({"n": n}) for n in range(4)]
    results = process_batch(
        queue,
        lambda payload: {"n": payload["n"]},
        limit=2,
    )
    assert [record["job_id"] for record in results] == ids[:2]
    assert queue.get(ids[2])["state"] == "queued"


def test_batch_stops_when_empty(tmp_path):
    queue = PersistentJobQueue(tmp_path / "jobs.db")
    queue.enqueue({})
    results = process_batch(queue, lambda payload: {}, limit=10)
    assert len(results) == 1


@pytest.mark.parametrize("limit", [0, -1, 101, 1.5, True, "2"])
def test_invalid_batch_limits(tmp_path, limit):
    queue = PersistentJobQueue(tmp_path / "jobs.db")
    with pytest.raises(ValueError):
        process_batch(queue, lambda payload: {}, limit=limit)


def test_invalid_worker_does_not_claim(tmp_path):
    queue = PersistentJobQueue(tmp_path / "jobs.db")
    job_id = queue.enqueue({})
    with pytest.raises(TypeError):
        process_one(queue, None)
    assert queue.get(job_id)["state"] == "queued"


def test_worker_receives_only_payload(tmp_path):
    queue = PersistentJobQueue(tmp_path / "jobs.db")
    queue.enqueue({"video_id": "example"})
    received = []
    process_one(
        queue,
        lambda payload: received.append(payload.copy()) or {},
    )
    assert received == [{"video_id": "example"}]


def test_persists_completed_job_across_instances(tmp_path):
    path = tmp_path / "jobs.db"
    first = PersistentJobQueue(path)
    job_id = first.enqueue({"video_id": "example"})
    process_one(first, lambda payload: {"ok": True})
    second = PersistentJobQueue(path)
    assert second.get(job_id)["state"] == "completed"
    assert second.get(job_id)["result"] == {"ok": True}