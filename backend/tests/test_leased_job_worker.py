import threading
import time

import pytest

from app.analysis.leased_job_queue import LeasedJobQueue
from app.analysis.leased_job_worker import (
    LeaseOwnershipLost,
    process_one_leased,
)


def test_empty_queue(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    assert process_one_leased(q, lambda payload: {}) is None


def test_success(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({"video_id": "v1"})
    record = process_one_leased(
        q,
        lambda payload: {"processed": payload["video_id"]},
    )
    assert record["job_id"] == job
    assert record["state"] == "completed"
    assert record["result"] == {"processed": "v1"}


def test_failure(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    q.enqueue({})

    def fail(payload):
        raise RuntimeError("sensitive exception message")

    record = process_one_leased(q, fail)
    assert record["state"] == "failed"
    assert record["error"] == "RuntimeError"
    assert "sensitive" not in record["error"]


def test_invalid_result(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    q.enqueue({})
    record = process_one_leased(q, lambda payload: [])
    assert record["state"] == "failed"
    assert record["error"] == "ValueError"


def test_heartbeat_prevents_reclaim(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    entered = threading.Event()
    release = threading.Event()
    records = []
    errors = []

    def slow_worker(payload):
        entered.set()
        if not release.wait(timeout=5):
            raise RuntimeError("test timeout")
        return {"ok": True}

    def run():
        try:
            records.append(process_one_leased(
                q,
                slow_worker,
                lease_seconds=1,
                heartbeat_interval=0.1,
            ))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()

    try:
        assert entered.wait(timeout=5)
        time.sleep(1.3)
        assert q.claim_next(lease_seconds=1) is None
    finally:
        release.set()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert errors == []
    assert records[0]["job_id"] == job
    assert records[0]["state"] == "completed"


def test_stale_owner_cannot_complete(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})

    def steal_lease(payload):
        with q._connect() as connection:
            connection.execute(
                """
                UPDATE leased_jobs
                SET owner_token = 'different-owner'
                WHERE job_id = ?
                """,
                (job,),
            )
        return {"ok": True}

    with pytest.raises(LeaseOwnershipLost):
        process_one_leased(q, steal_lease)

    assert q.get(job)["state"] == "running"


def test_heartbeat_failure_detected(tmp_path, monkeypatch):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    q.enqueue({})

    def broken_heartbeat(*args, **kwargs):
        raise ValueError("ownership lost")

    monkeypatch.setattr(q, "heartbeat", broken_heartbeat)

    def slow_worker(payload):
        time.sleep(0.2)
        return {"ok": True}

    with pytest.raises(LeaseOwnershipLost):
        process_one_leased(
            q,
            slow_worker,
            lease_seconds=1,
            heartbeat_interval=0.05,
        )


@pytest.mark.parametrize(
    "lease,interval",
    [
        (0, None),
        (True, None),
        (1, 1),
        (1, 2),
        (1, 0),
        (1, True),
        (1, "invalid"),
    ],
)
def test_invalid_configuration(tmp_path, lease, interval):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    with pytest.raises(ValueError):
        process_one_leased(
            q,
            lambda payload: {},
            lease_seconds=lease,
            heartbeat_interval=interval,
        )
    assert q.get(job)["state"] == "queued"


def test_queue_persistence(tmp_path):
    path = tmp_path / "jobs.db"
    q = LeasedJobQueue(path)
    job = q.enqueue({"video_id": "v1"})
    process_one_leased(q, lambda payload: {"ok": True})
    fresh = LeasedJobQueue(path)
    assert fresh.get(job)["state"] == "completed"