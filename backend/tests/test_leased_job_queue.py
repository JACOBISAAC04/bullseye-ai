import concurrent.futures
import tempfile
from pathlib import Path

import pytest

from app.analysis.leased_job_queue import LeasedJobQueue


class Clock:
    def __init__(self):
        self.value = 1000.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


def test_enqueue(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({"video_id": "v1"})
    assert q.get(job)["state"] == "queued"


def test_claim_complete(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    claimed = q.claim_next()
    assert claimed["job_id"] == job
    assert claimed["attempts"] == 1
    q.complete(job, claimed["owner_token"], {"ok": True})
    assert q.get(job)["state"] == "completed"


def test_expired_lease_reclaimed(tmp_path):
    clock = Clock()
    q = LeasedJobQueue(tmp_path / "jobs.db", clock=clock)
    job = q.enqueue({})
    first = q.claim_next(lease_seconds=10)
    clock.advance(11)
    second = q.claim_next(lease_seconds=10)
    assert second["job_id"] == job
    assert second["owner_token"] != first["owner_token"]
    assert second["attempts"] == 2


def test_stale_worker_cannot_complete(tmp_path):
    clock = Clock()
    q = LeasedJobQueue(tmp_path / "jobs.db", clock=clock)
    job = q.enqueue({})
    first = q.claim_next(lease_seconds=10)
    clock.advance(11)
    second = q.claim_next(lease_seconds=10)

    with pytest.raises(ValueError):
        q.complete(job, first["owner_token"], {"stale": True})

    q.complete(job, second["owner_token"], {"ok": True})
    assert q.get(job)["result"] == {"ok": True}


def test_heartbeat_extends_lease(tmp_path):
    clock = Clock()
    q = LeasedJobQueue(tmp_path / "jobs.db", clock=clock)
    job = q.enqueue({})
    first = q.claim_next(lease_seconds=10)
    clock.advance(7)
    q.heartbeat(job, first["owner_token"], lease_seconds=10)
    clock.advance(7)
    assert q.claim_next(lease_seconds=10) is None
    q.complete(job, first["owner_token"], {"ok": True})


def test_expired_owner_cannot_heartbeat(tmp_path):
    clock = Clock()
    q = LeasedJobQueue(tmp_path / "jobs.db", clock=clock)
    job = q.enqueue({})
    first = q.claim_next(lease_seconds=10)
    clock.advance(11)
    with pytest.raises(ValueError):
        q.heartbeat(job, first["owner_token"], lease_seconds=10)


def test_wrong_owner_cannot_fail(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    q.claim_next()
    with pytest.raises(ValueError):
        q.fail(job, "not-the-owner", "RuntimeError")


def test_valid_failure(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    claimed = q.claim_next()
    q.fail(job, claimed["owner_token"], "RuntimeError")
    assert q.get(job)["state"] == "failed"


def test_concurrent_claim_only_once(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    job = q.enqueue({})
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: q.claim_next(), range(4)))
    claimed = [result for result in results if result]
    assert len(claimed) == 1
    assert claimed[0]["job_id"] == job


def test_persistence_and_cleanup():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "jobs.db"
        first = LeasedJobQueue(path)
        job = first.enqueue({})
        second = LeasedJobQueue(path)
        assert second.get(job)["state"] == "queued"
    assert not path.exists()


@pytest.mark.parametrize("duration", [0, -1, 86401, True, "10"])
def test_invalid_lease_duration(tmp_path, duration):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    with pytest.raises(ValueError):
        q.claim_next(lease_seconds=duration)


def test_invalid_payload(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    with pytest.raises(ValueError):
        q.enqueue(["invalid"])


def test_missing_job(tmp_path):
    q = LeasedJobQueue(tmp_path / "jobs.db")
    assert q.get("invalid") is None