"""Verify successful authenticated uploads create isolated job ownership."""

import tempfile
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.api.accounts import _store, _csrf_for_session
from app.api import video as video_api
from app.auth_storage import AuthStorage
from app.main import app


@pytest.fixture
def environment(monkeypatch):
    with tempfile.TemporaryDirectory(
        prefix="bullseye_owned_upload_"
    ) as directory:
        root = Path(directory)

        upload_dir = root / "uploads"
        analyzed_dir = root / "analyzed"

        upload_dir.mkdir()
        analyzed_dir.mkdir()

        monkeypatch.setattr(
            video_api,
            "UPLOAD_DIR",
            upload_dir,
        )

        monkeypatch.setattr(
            video_api,
            "ANALYZED_DIR",
            analyzed_dir,
        )

        store = AuthStorage(root / "auth.sqlite3")
        store.initialize()

        player = store.register(
            "success-player@example.test",
            "SuccessPlayerPassword123!",
            "player",
        )

        other = store.register(
            "success-other@example.test",
            "SuccessOtherPassword123!",
            "player",
        )

        coach = store.register(
            "success-coach@example.test",
            "SuccessCoachPassword123!",
            "coach",
        )

        foreign_coach = store.register(
            "success-foreign-coach@example.test",
            "SuccessForeignPassword123!",
            "coach",
        )

        profile = store.create_player(
            coach["id"],
            "Named Athlete",
        )

        foreign_profile = store.create_player(
            foreign_coach["id"],
            "Foreign Athlete",
        )

        analyzed_jobs = []
        declared_hands = {}

        def fake_analysis(video_path, job_id, progress_callback=None, shooting_hand=None):
            declared_hands[job_id] = shooting_hand
            assert video_path.is_file()
            assert video_path.read_bytes() == b"mock video payload"
            assert str(UUID(job_id)) == job_id

            analyzed_jobs.append(job_id)

            # Required by the real /video/analyze response builder.
            # Mock analysis does not generate measured coaching data.
            return {
                "shot_count": 1,
                "measured_coaching_summary": {
                    "status": "unavailable",
                },
            }

        monkeypatch.setattr(
            video_api,
            "run_full_analysis",
            fake_analysis,
        )

        # Queued analysis: a private job database and a worker driven by the
        # test (run_one), so no background thread runs the fake pipeline.
        from app.analysis import analysis_jobs

        jobs = analysis_jobs.AnalysisJobService(
            analysis_jobs.AnalysisJobStore(root / "jobs.sqlite3"),
            video_api._run_analysis_job,
            start_worker=False,
        )
        monkeypatch.setattr(video_api, "_analysis_jobs", lambda: jobs)

        # The mock payload is not a real video; the upload length check
        # probes it before analysis. 10 s at 30 fps is within the limit.
        probe = {"width": 1280, "height": 720, "fps": 30.0, "frame_count": 300}
        monkeypatch.setattr(
            video_api.input_quality,
            "probe_video",
            lambda path: dict(probe),
        )

        previous = app.dependency_overrides.get(_store)

        app.dependency_overrides[_store] = lambda: store

        try:
            with TestClient(app) as client:
                yield {
                    "client": client,
                    "store": store,
                    "player": player,
                    "other": other,
                    "coach": coach,
                    "foreign_coach": foreign_coach,
                    "profile": profile,
                    "foreign_profile": foreign_profile,
                    "analyzed_jobs": analyzed_jobs,
                    "declared_hands": declared_hands,
                    "jobs": jobs,
                }
        finally:
            if previous is None:
                app.dependency_overrides.pop(_store, None)
            else:
                app.dependency_overrides[_store] = previous


def upload_as(env, user, player_id=None, shooting_hand=None):
    client = env["client"]
    store = env["store"]

    client.cookies.clear()

    client.cookies.set(
        "bullseye_session",
        store.create_session(user["id"]),
    )

    client.cookies.set(
        "bullseye_csrf",
        _csrf_for_session(client.cookies["bullseye_session"]),
    )

    data = (
        {"player_id": player_id}
        if player_id is not None
        else {}
    )
    if shooting_hand is not None:
        data["shooting_hand"] = shooting_hand

    return client.post(
        "/video/analyze",
        files={
            "file": (
                "one-shot.mp4",
                b"mock video payload",
                "video/mp4",
            )
        },
        data=data,
        headers={
            "x-bullseye-csrf": client.cookies["bullseye_csrf"],
        },
    )


def test_player_success_creates_private_job(environment):
    env = environment

    response = upload_as(
        env,
        env["player"],
    )

    assert response.status_code == 202, response.text[:1000]

    payload = response.json()
    job_id = payload["job_id"]

    assert str(UUID(job_id)) == job_id
    assert payload["state"] == "queued"
    assert payload["status_url"] == f"/video/results/{job_id}/status"
    assert env["analyzed_jobs"] == []

    status = env["client"].get(payload["status_url"]).json()
    assert status["state"] == "queued" and status["queue_position"] == 1

    env["jobs"].worker.run_one()
    status = env["client"].get(payload["status_url"]).json()
    assert status["state"] == "completed" and status["error"] is None

    assert env["store"].owns_job(
        env["player"]["id"],
        job_id,
    )

    assert not env["store"].owns_job(
        env["other"]["id"],
        job_id,
    )

    assert not env["store"].owns_job(
        env["coach"]["id"],
        job_id,
    )

    assert env["analyzed_jobs"] == [job_id]

    # Another player must not access this job.
    client = env["client"]
    client.cookies.clear()

    client.cookies.set(
        "bullseye_session",
        env["store"].create_session(
            env["other"]["id"]
        ),
    )

    denied = client.get(
        f"/video/results/{job_id}/metrics"
    )

    assert denied.status_code == 404


def test_coach_success_attaches_job_to_private_profile(environment):
    env = environment

    response = upload_as(
        env,
        env["coach"],
        env["profile"]["id"],
    )

    assert response.status_code == 202, response.text[:1000]

    payload = response.json()
    job_id = payload["job_id"]

    assert str(UUID(job_id)) == job_id
    env["jobs"].worker.run_one()

    assert env["store"].owns_job(
        env["coach"]["id"],
        job_id,
    )

    assert not env["store"].owns_job(
        env["foreign_coach"]["id"],
        job_id,
    )

    assert not env["store"].owns_job(
        env["player"]["id"],
        job_id,
    )

    roster_jobs = env["store"].list_player_jobs(
        env["coach"]["id"],
        env["profile"]["id"],
    )

    assert any(
        job["job_id"] == job_id
        for job in roster_jobs
    )

    assert env["store"].list_player_jobs(
        env["foreign_coach"]["id"],
        env["foreign_profile"]["id"],
    ) == []

    assert env["analyzed_jobs"] == [job_id]

    # A different coach must not access this job.
    client = env["client"]
    client.cookies.clear()

    client.cookies.set(
        "bullseye_session",
        env["store"].create_session(
            env["foreign_coach"]["id"]
        ),
    )

    denied = client.get(
        f"/video/results/{job_id}/metrics"
    )

    assert denied.status_code == 404

def test_input_quality_rejection_returns_422_with_safe_message(environment, monkeypatch):
    env = environment

    def rejecting_analysis(video_path, job_id, progress_callback=None, shooting_hand=None):
        raise video_api.VideoQualityError(
            "resolution_too_low", "The video is 320x240. Bullseye needs at least 360p."
        )

    monkeypatch.setattr(video_api, "run_full_analysis", rejecting_analysis)

    response = upload_as(env, env["player"])
    assert response.status_code == 202, response.text[:1000]
    job_id = response.json()["job_id"]

    env["jobs"].worker.run_one()

    status = env["client"].get(f"/video/results/{job_id}/status").json()
    assert status["state"] == "failed"
    assert status["error"] == {
        "code": "resolution_too_low",
        "message": "The video is 320x240. Bullseye needs at least 360p.",
    }
    assert list(video_api.UPLOAD_DIR.iterdir()) == []
    assert list(video_api.ANALYZED_DIR.iterdir()) == []


def test_upload_longer_than_limit_is_rejected_before_analysis(environment, monkeypatch):
    env = environment
    monkeypatch.setenv("BULLSEYE_MAX_VIDEO_SECONDS", "5")

    response = upload_as(env, env["player"])

    assert response.status_code == 422, response.text[:1000]
    assert response.json()["detail"]["code"] == "video_too_long"
    assert env["analyzed_jobs"] == []
    assert list(video_api.UPLOAD_DIR.iterdir()) == []


def test_unopenable_upload_is_rejected_before_analysis(environment, monkeypatch):
    env = environment

    def cannot_open(path):
        raise ValueError("could not open video")

    monkeypatch.setattr(video_api.input_quality, "probe_video", cannot_open)

    response = upload_as(env, env["player"])

    assert response.status_code == 422, response.text[:1000]
    assert response.json()["detail"]["code"] == "unreadable_video"
    assert env["analyzed_jobs"] == []


def test_unexpected_pipeline_error_gives_generic_failure(environment, monkeypatch):
    env = environment

    def crashing_analysis(video_path, job_id, progress_callback=None, shooting_hand=None):
        raise RuntimeError("internal detail /secret/path")

    monkeypatch.setattr(video_api, "run_full_analysis", crashing_analysis)
    job_id = upload_as(env, env["player"]).json()["job_id"]
    env["jobs"].worker.run_one()

    status = env["client"].get(f"/video/results/{job_id}/status").json()
    assert status["state"] == "failed"
    assert status["error"]["code"] == "analysis_failed"
    assert "secret" not in status["error"]["message"]
    assert list(video_api.UPLOAD_DIR.iterdir()) == []


def test_second_upload_while_active_is_refused(environment):
    env = environment
    assert upload_as(env, env["player"]).status_code == 202

    second = upload_as(env, env["player"])

    assert second.status_code == 409, second.text[:1000]
    assert second.json()["detail"]["code"] == "job_in_progress"
    assert len(list(video_api.UPLOAD_DIR.iterdir())) == 1

    # Another user is not blocked by it.
    assert upload_as(env, env["other"]).status_code == 202


def test_daily_limit_and_queue_cap(environment):
    env = environment
    env["jobs"].store.daily_limit = 2
    for _ in range(2):
        assert upload_as(env, env["player"]).status_code == 202
        env["jobs"].worker.run_one()

    third = upload_as(env, env["player"])
    assert third.status_code == 429
    assert third.json()["detail"]["code"] == "daily_limit"

    env["jobs"].store.queue_limit = 1
    assert upload_as(env, env["other"]).status_code == 202
    busy = upload_as(env, env["coach"], env["profile"]["id"])
    assert busy.status_code == 503
    assert busy.json()["detail"]["code"] == "queue_full"


def test_status_of_foreign_job_is_hidden(environment):
    env = environment
    job_id = upload_as(env, env["player"]).json()["job_id"]
    client = env["client"]
    client.cookies.clear()
    client.cookies.set("bullseye_session", env["store"].create_session(env["other"]["id"]))
    assert client.get(f"/video/results/{job_id}/status").status_code == 404


# ----- declared shooting hand (2026-12-16) ---------------------------------

def test_shooting_hand_defaults_to_right_and_reaches_the_pipeline(environment):
    env = environment
    response = upload_as(env, env["player"])
    assert response.status_code == 202, response.text[:500]
    job_id = response.json()["job_id"]
    assert env["client"].get(f"/video/results/{job_id}/status").json()["shooting_hand"] == "right"
    env["jobs"].worker.run_one()
    assert env["declared_hands"][job_id] == "right"


def test_declared_left_hand_is_stored_on_the_job_record(environment):
    env = environment
    response = upload_as(env, env["coach"], env["profile"]["id"], shooting_hand="left")
    assert response.status_code == 202, response.text[:500]
    job_id = response.json()["job_id"]
    assert env["jobs"].store.get(job_id)["shooting_hand"] == "left"
    env["jobs"].worker.run_one()
    assert env["declared_hands"][job_id] == "left"


@pytest.mark.parametrize("bad", ["both", "RIGHT", "ambidextrous"])  # "" = not sent -> default right
def test_invalid_shooting_hand_is_rejected_before_queueing(environment, bad):
    env = environment
    response = upload_as(env, env["player"], shooting_hand=bad)
    assert response.status_code in (400, 422)
    assert env["analyzed_jobs"] == []


# ----- B16: rejected uploads leave no ownership / history row (2026-12-19) --

@pytest.mark.parametrize("reject", ["unreadable", "too_long"])
@pytest.mark.parametrize("role", ["player", "coach"])
def test_rejected_upload_creates_no_ownership_row(environment, monkeypatch, reject, role):
    env = environment
    if reject == "unreadable":
        def cannot_open(path):
            raise ValueError("could not open video")
        monkeypatch.setattr(video_api.input_quality, "probe_video", cannot_open)
    else:
        monkeypatch.setenv("BULLSEYE_MAX_VIDEO_SECONDS", "5")

    if role == "player":
        response = upload_as(env, env["player"])
        history = env["store"].list_user_jobs(env["player"]["id"])
    else:
        response = upload_as(env, env["coach"], env["profile"]["id"])
        history = env["store"].list_player_jobs(env["coach"]["id"], env["profile"]["id"])
        history += env["store"].list_user_jobs(env["coach"]["id"])

    assert response.status_code == 422, response.text[:500]
    assert history == []
    assert env["jobs"].store.claim_next() is None
    assert list(video_api.UPLOAD_DIR.iterdir()) == []


def test_accepted_upload_still_records_ownership_before_queueing(environment):
    env = environment
    job_id = upload_as(env, env["player"]).json()["job_id"]
    assert env["store"].owns_job(env["player"]["id"], job_id)
    assert [j["job_id"] for j in env["store"].list_user_jobs(env["player"]["id"])] == [job_id]
