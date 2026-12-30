from uuid import UUID, uuid4

import pytest

from app.analysis.identity_bound_queue import (
    IdentityBoundLeasedJobQueue,
    make_identity_bound_worker,
)
from app.analysis.leased_job_worker import process_one_leased


def make_queue(tmp_path):
    return IdentityBoundLeasedJobQueue(tmp_path / "jobs.sqlite3")


def test_queue_assigns_authoritative_id(tmp_path):
    queue = make_queue(tmp_path)
    job_id = queue.enqueue({"video_path": "example.mp4"})
    assert str(UUID(job_id)) == job_id
    record = queue.get(job_id)
    assert record["payload"] == {"video_path": "example.mp4"}


def test_caller_cannot_supply_job_id(tmp_path):
    queue = make_queue(tmp_path)
    with pytest.raises(ValueError):
        queue.enqueue({
            "video_path": "example.mp4",
            "job_id": str(uuid4()),
        })


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"video_path": ""},
        {"video_path": 123},
        {"video_path": "x.mp4", "extra": True},
        "not-a-dict",
    ],
)
def test_rejects_invalid_payload(tmp_path, payload):
    queue = make_queue(tmp_path)
    with pytest.raises(ValueError):
        queue.enqueue(payload)


def test_claim_injects_real_queue_id(tmp_path):
    queue = make_queue(tmp_path)
    job_id = queue.enqueue({"video_path": "example.mp4"})
    claimed = queue.claim_next()
    assert claimed["job_id"] == job_id
    assert claimed["payload"] == {
        "video_path": "example.mp4",
        "job_id": job_id,
    }


def test_fake_worker_completes_with_bound_identity(tmp_path):
    queue = make_queue(tmp_path)
    job_id = queue.enqueue({"video_path": "example.mp4"})
    observed = []

    def fake_analysis(payload):
        observed.append(dict(payload))
        return {"job_id": payload["job_id"], "fake": True}

    worker = make_identity_bound_worker(fake_analysis)
    result = process_one_leased(
        queue,
        worker,
        lease_seconds=30,
        heartbeat_interval=1,
    )

    assert result["state"] == "completed"
    assert result["job_id"] == job_id
    assert result["result"]["job_id"] == job_id
    assert observed == [{
        "video_path": "example.mp4",
        "job_id": job_id,
    }]


def test_malformed_legacy_payload_fails_closed(tmp_path):
    queue = make_queue(tmp_path)
    # Simulate a record created by the older queue class.
    from app.analysis.leased_job_queue import LeasedJobQueue

    legacy = LeasedJobQueue(tmp_path / "jobs.sqlite3")
    job_id = legacy.enqueue({
        "video_path": "example.mp4",
        "job_id": str(uuid4()),
    })

    calls = []
    worker = make_identity_bound_worker(
        lambda payload: calls.append(payload) or {"ok": True}
    )

    result = process_one_leased(
        queue,
        worker,
        lease_seconds=30,
        heartbeat_interval=1,
    )
    assert result["job_id"] == job_id
    assert result["state"] == "failed"
    assert calls == []


def test_empty_queue_returns_none(tmp_path):
    queue = make_queue(tmp_path)
    worker = make_identity_bound_worker(
        lambda payload: {"ok": True}
    )
    assert process_one_leased(queue, worker) is None


def test_rejects_non_callable_worker():
    with pytest.raises(TypeError):
        make_identity_bound_worker(None)