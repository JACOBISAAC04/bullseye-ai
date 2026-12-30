"""Lease-aware single-job runner with automatic heartbeat.

This module does not start a daemon or execute video analysis itself.
Worker callbacks must be trusted and their side effects idempotent.
"""

import threading
from collections.abc import Callable

from app.analysis.leased_job_queue import LeasedJobQueue


class LeaseOwnershipLost(RuntimeError):
    """The worker could not safely retain its job lease."""


def process_one_leased(
    queue: LeasedJobQueue,
    worker: Callable,
    *,
    lease_seconds=300,
    heartbeat_interval=None,
):
    if not isinstance(queue, LeasedJobQueue):
        raise TypeError("queue must be a LeasedJobQueue")
    if not callable(worker):
        raise TypeError("worker must be callable")
    if type(lease_seconds) not in (int, float):
        raise ValueError("Invalid lease duration")
    if not 1 <= lease_seconds <= 86400:
        raise ValueError("Invalid lease duration")

    if heartbeat_interval is None:
        heartbeat_interval = lease_seconds / 3

    if type(heartbeat_interval) not in (int, float):
        raise ValueError("Invalid heartbeat interval")
    if not 0 < heartbeat_interval < lease_seconds:
        raise ValueError("Heartbeat must be shorter than lease")

    job = queue.claim_next(lease_seconds=lease_seconds)
    if job is None:
        return None

    job_id = job["job_id"]
    token = job["owner_token"]

    stop = threading.Event()
    lease_errors = []

    def renew():
        while not stop.wait(heartbeat_interval):
            try:
                queue.heartbeat(
                    job_id,
                    token,
                    lease_seconds=lease_seconds,
                )
            except Exception as exc:
                lease_errors.append(type(exc).__name__)
                stop.set()
                break

    heartbeat_thread = threading.Thread(
        target=renew,
        name="bullseye-lease-heartbeat",
        daemon=True,
    )
    heartbeat_thread.start()

    worker_error = None
    result = None

    try:
        result = worker(job["payload"])
        if not isinstance(result, dict):
            raise ValueError("Worker result must be a dictionary")
    except Exception as exc:
        worker_error = type(exc).__name__
    finally:
        stop.set()
        heartbeat_thread.join()

    if lease_errors:
        # Do not overwrite a job that another worker may have reclaimed.
        raise LeaseOwnershipLost(
            "Heartbeat failed; job ownership may have been lost"
        )

    if worker_error is not None:
        try:
            queue.fail(job_id, token, worker_error)
        except ValueError as exc:
            raise LeaseOwnershipLost(
                "Lease expired before failure could be recorded"
            ) from exc
    else:
        try:
            queue.complete(job_id, token, result)
        except ValueError as exc:
            raise LeaseOwnershipLost(
                "Lease expired before completion could be recorded"
            ) from exc

    return queue.get(job_id)