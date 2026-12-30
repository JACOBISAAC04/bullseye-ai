"""Explicit, single-job worker runner for the persistent queue.

No daemon is started and no untrusted code is executed.
The caller supplies a trusted, synchronous worker callback.
"""

from collections.abc import Callable

from app.analysis.persistent_job_queue import PersistentJobQueue


def process_one(queue: PersistentJobQueue, worker: Callable):
    """Claim and process at most one job.

    Returns None when the queue is empty, otherwise the final job record.
    """
    if not isinstance(queue, PersistentJobQueue):
        raise TypeError("queue must be a PersistentJobQueue")

    if not callable(worker):
        raise TypeError("worker must be callable")

    job = queue.claim_next()
    if job is None:
        return None

    job_id = job["job_id"]

    try:
        result = worker(job["payload"])

        if not isinstance(result, dict):
            raise ValueError("Worker result must be a dictionary")

        queue.complete(job_id, result)

    except Exception as exc:
        # Avoid recording exception details that might contain secrets
        # or local filesystem paths.
        error_code = type(exc).__name__
        queue.fail(job_id, error_code)

    return queue.get(job_id)


def process_batch(queue: PersistentJobQueue, worker: Callable, limit=1):
    """Process up to limit jobs; never runs indefinitely."""
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer from 1 to 100")

    completed = []

    for _ in range(limit):
        record = process_one(queue, worker)
        if record is None:
            break
        completed.append(record)

    return completed