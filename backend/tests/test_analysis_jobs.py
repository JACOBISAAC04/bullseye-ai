"""Queued analysis store and worker (no video, no models)."""

import threading
import uuid

import pytest

from app.analysis import analysis_jobs as aj


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


def new_id():
    return str(uuid.uuid4())


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    return aj.AnalysisJobStore(tmp_path / "jobs.sqlite3", clock=clock, daily_limit=3, queue_limit=2)


def submit(store, user="u1", job=None):
    job = job or new_id()
    store.submit(job, user, f"data/videos/{job}.mp4")
    return job


def test_jobs_run_in_upload_order(store, clock):
    first = submit(store, "u1")
    clock.now += 1
    second = submit(store, "u2")
    assert store.status(first)["queue_position"] == 1
    assert store.status(second)["queue_position"] == 2

    claimed = store.claim_next()
    assert claimed["job_id"] == first and claimed["state"] == "running"
    assert store.status(first)["queue_position"] is None
    assert store.status(second)["queue_position"] == 1
    store.complete(first)
    assert store.claim_next()["job_id"] == second
    assert store.claim_next() is None


def test_one_active_job_per_user(store):
    job = submit(store, "u1")
    with pytest.raises(aj.ActiveJobLimit) as err:
        submit(store, "u1")
    assert err.value.status_code == 409
    with pytest.raises(aj.ActiveJobLimit):
        store.check_can_submit("u1")
    store.claim_next()
    with pytest.raises(aj.ActiveJobLimit):
        submit(store, "u1")  # running still counts
    store.complete(job)
    submit(store, "u1")


def test_daily_limit_is_rolling_24_hours(store, clock):
    for _ in range(3):
        job = submit(store, "u1")
        store.claim_next()
        store.complete(job)
        clock.now += 60
    with pytest.raises(aj.DailyJobLimit) as err:
        store.check_can_submit("u1")
    assert err.value.status_code == 429 and "3 videos per day" in err.value.user_message
    clock.now += aj.DAY_SECONDS - 3 * 60 + 1  # first job is now older than 24 h
    submit(store, "u1")


def test_queue_cap_counts_waiting_jobs_only(store):
    submit(store, "a")
    submit(store, "b")
    with pytest.raises(aj.QueueFull) as err:
        submit(store, "c")
    assert err.value.status_code == 503
    store.claim_next()  # a is running, one waiting
    submit(store, "c")


def test_failed_limit_check_does_not_insert(store):
    job = submit(store, "u1")
    with pytest.raises(aj.ActiveJobLimit):
        store.submit(new_id(), "u1", "x.mp4")
    store.claim_next()
    store.complete(job)
    assert store.claim_next() is None


def test_rejects_bad_ids(store):
    with pytest.raises(ValueError):
        store.submit("not-a-uuid", "u1", "x.mp4")
    with pytest.raises(ValueError):
        store.submit(new_id().upper(), "u1", "x.mp4")
    with pytest.raises(ValueError):
        store.submit(new_id(), "", "x.mp4")
    with pytest.raises(ValueError):
        store.submit(new_id(), "u1", "x.mp4", request_id="nope")
    assert store.claim_next() is None  # nothing was inserted


def test_finish_requires_running(store):
    job = submit(store)
    with pytest.raises(ValueError):
        store.complete(job)
    store.claim_next()
    store.fail(job, "x" * 300, "m" * 1000)
    status = store.status(job)
    assert status["state"] == "failed"
    assert len(status["error"]["code"]) == 100
    assert len(status["error"]["message"]) == aj.MAX_MESSAGE_CHARS
    with pytest.raises(ValueError):
        store.complete(job)


def test_interrupted_jobs_fail_on_service_start(tmp_path, clock):
    path = tmp_path / "jobs.sqlite3"
    store = aj.AnalysisJobStore(path, clock=clock)
    running = submit(store, "u1")
    waiting = submit(store, "u2")
    store.claim_next()

    calls = []
    service = aj.AnalysisJobService(aj.AnalysisJobStore(path, clock=clock),
                                    lambda job: calls.append(job["job_id"]), start_worker=False)
    status = service.store.status(running)
    assert status["state"] == "failed" and status["error"]["code"] == "interrupted"
    assert service.store.status(waiting)["state"] == "queued"
    service.worker.run_one()
    assert calls == [waiting]


def test_worker_records_success_known_and_generic_failures(store):
    class Rejected(Exception):
        code = "resolution_too_low"
        user_message = "Too small."

    outcomes = iter([None, Rejected(), RuntimeError("secret /path")])

    def runner(job):
        outcome = next(outcomes)
        if outcome is not None:
            raise outcome

    worker = aj.AnalysisWorker(store, runner)
    jobs = []
    for user in ("a", "b"):
        jobs.append(submit(store, user))
    worker.run_one()
    worker.run_one()
    jobs.append(submit(store, "c"))
    worker.run_one()
    assert worker.run_one() is None

    assert store.status(jobs[0])["state"] == "completed"
    assert store.status(jobs[1])["error"] == {"code": "resolution_too_low", "message": "Too small."}
    assert store.status(jobs[2])["error"] == {"code": aj.GENERIC_FAILURE[0], "message": aj.GENERIC_FAILURE[1]}


def test_background_thread_drains_queue(tmp_path):
    done = threading.Event()
    service = aj.AnalysisJobService(
        aj.AnalysisJobStore(tmp_path / "jobs.sqlite3"),
        lambda job: done.set(),
        idle_seconds=0.05,
    )
    job = new_id()
    service.submit(job, "u1", "x.mp4")
    assert done.wait(5)
    for _ in range(100):
        if service.store.status(job)["state"] == "completed":
            break
        threading.Event().wait(0.02)
    assert service.store.status(job)["state"] == "completed"


def test_limits_from_env():
    assert aj.limits_from_env({}) == (aj.DEFAULT_DAILY_LIMIT, aj.DEFAULT_QUEUE_LIMIT)
    assert aj.limits_from_env({"BULLSEYE_DAILY_JOB_LIMIT": "4", "BULLSEYE_QUEUE_LIMIT": "2"}) == (4, 2)
    for bad in ("0", "x", "1001", "2.5"):
        with pytest.raises(ValueError):
            aj.limits_from_env({"BULLSEYE_QUEUE_LIMIT": bad})


def test_constructor_validates_limits(tmp_path):
    with pytest.raises(ValueError):
        aj.AnalysisJobStore(tmp_path / "j.sqlite3", daily_limit=0)
    with pytest.raises(ValueError):
        aj.AnalysisJobStore(tmp_path / "j.sqlite3", queue_limit=True)


# ----- declared shooting hand column (2026-12-16) -------------------------

def test_submit_stores_shooting_hand_and_status_reports_it(store):
    job = new_id()
    store.submit(job, "u1", "data/videos/x.mp4", shooting_hand="left")
    assert store.get(job)["shooting_hand"] == "left"
    assert store.status(job)["shooting_hand"] == "left"
    other = submit(store, user="u2")
    assert store.status(other)["shooting_hand"] is None


@pytest.mark.parametrize("bad", ["both", "Right", "", 1, True])
def test_submit_rejects_invalid_shooting_hand(store, bad):
    with pytest.raises(ValueError):
        store.submit(new_id(), "u1", "data/videos/x.mp4", shooting_hand=bad)


def test_existing_database_gains_the_column_and_keeps_its_jobs(tmp_path, clock):
    import sqlite3
    path = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE analysis_jobs (job_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, "
                 "state TEXT NOT NULL CHECK (state IN ('queued', 'running', 'completed', 'failed')), "
                 "video_path TEXT NOT NULL, request_id TEXT, error_code TEXT, error_message TEXT, "
                 "created_at REAL NOT NULL, started_at REAL, finished_at REAL)")
    old = new_id()
    conn.execute("INSERT INTO analysis_jobs (job_id, user_id, state, video_path, created_at) "
                 "VALUES (?, 'u1', 'completed', 'v.mp4', 1.0)", (old,))
    conn.commit(); conn.close()
    store = aj.AnalysisJobStore(path, clock=clock)
    assert store.status(old)["state"] == "completed"
    assert store.status(old)["shooting_hand"] is None
    aj.AnalysisJobStore(path, clock=clock)  # second start: column already there


def test_exports_share_the_order_but_not_the_user_limits(store, clock):
    first, export = submit(store, "a"), new_id()
    clock.now += 1
    assert store.submit_export(export)["queue_position"] == 2
    clock.now += 1
    last = submit(store, "b")
    assert store.status(last)["queue_position"] == 3
    order = [store.claim_next() for _ in range(3)]
    assert [(j["kind"], j["job_id"]) for j in order] == [
        ("analysis", first), ("export", export), ("analysis", last)]
    # the export of an analysis has the same id: each kind is finished on its own
    store.complete(export, kind="export")
    assert store.status(export) is None
    assert store.status(export, kind="export")["state"] == "completed"


def test_worker_never_runs_two_jobs_at_once(tmp_path):
    lock, seen, overlaps, done = threading.Lock(), [], [], threading.Event()

    def runner(job):
        if not lock.acquire(blocking=False):
            overlaps.append(job)
            return
        threading.Event().wait(0.03)
        seen.append(job["kind"])
        lock.release()
        if len(seen) == 6:
            done.set()

    service = aj.AnalysisJobService(aj.AnalysisJobStore(tmp_path / "jobs.sqlite3"), runner, idle_seconds=0.05)
    submits = [lambda n=n: service.submit(new_id(), f"u{n}", "x.mp4") for n in range(3)]
    submits += [lambda: service.submit_export(new_id())] * 3
    threads = [threading.Thread(target=call) for call in submits]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert done.wait(10)
    assert not overlaps and sorted(seen) == ["analysis"] * 3 + ["export"] * 3


def test_interrupted_export_fails_and_can_be_queued_again(tmp_path, clock):
    path, job = tmp_path / "jobs.sqlite3", new_id()
    store = aj.AnalysisJobStore(path, clock=clock)
    store.submit_export(job)
    store.claim_next()
    service = aj.AnalysisJobService(aj.AnalysisJobStore(path, clock=clock), lambda job: None, start_worker=False)
    status = service.store.status(job, kind="export")
    assert status["state"] == "failed" and "9:16" in status["error"]["message"]
    assert service.worker.run_one() is None
    assert service.submit_export(job)["state"] == "queued"


def test_failed_export_gets_the_export_message(store):
    def runner(job):
        raise RuntimeError("secret /path")
    job = new_id()
    store.submit_export(job)
    aj.AnalysisWorker(store, runner).run_one()
    assert store.status(job, kind="export")["error"]["code"] == "export_failed"
