"""Per-user analysis history: GET /video/history (block B, 2026-12-16)."""

import json
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api import history
from app.api import video as video_api
from app.api.accounts import _store
from app.auth_storage import AuthStorage
from app.main import app


def write_job(root, job_id, shots=None, tips=None):
    folder = Path(root) / job_id
    folder.mkdir(parents=True)
    if shots is not None:
        (folder / "shooting_metrics.json").write_text(
            json.dumps({"shots": [{"shot_number": n + 1} for n in range(shots)]}),
            encoding="utf-8",
        )
    if tips is not None:
        (folder / "shot_tips.json").write_text(json.dumps(tips), encoding="utf-8")
    return folder


# --- summarize_job / build_history (pure) ---

def test_summary_with_tips(tmp_path):
    folder = write_job(tmp_path, "a", shots=4, tips={"status": "available", "tip_count": 2})
    assert history.summarize_job(folder) == {
        "results_available": True, "shot_count": 4,
        "tips_status": "available", "tip_count": 2,
    }


def test_summary_not_enough_shots_has_no_tip_count(tmp_path):
    folder = write_job(tmp_path, "a", shots=1,
                       tips={"status": "not_enough_shots", "tip_count": 0})
    summary = history.summarize_job(folder)
    assert summary["tips_status"] == "not_enough_shots"
    assert summary["tip_count"] is None


def test_summary_without_tips_file_is_unavailable(tmp_path):
    folder = write_job(tmp_path, "a", shots=2)
    summary = history.summarize_job(folder)
    assert summary["tips_status"] == "unavailable"
    assert summary["tip_count"] is None


@pytest.mark.parametrize("tips", [
    {"status": "available"},
    {"status": "available", "tip_count": -1},
    {"status": "available", "tip_count": True},
    {"status": "weird", "tip_count": 3},
])
def test_summary_with_malformed_tips_is_unavailable(tmp_path, tips):
    folder = write_job(tmp_path, "a", shots=3, tips=tips)
    assert history.summarize_job(folder)["tips_status"] == "unavailable"


def test_summary_with_corrupt_json_does_not_raise(tmp_path):
    folder = write_job(tmp_path, "a")
    (folder / "shooting_metrics.json").write_text("{not json", encoding="utf-8")
    summary = history.summarize_job(folder)
    assert summary["results_available"] is False
    assert summary["shot_count"] is None


def test_unfinished_jobs_show_no_summary(tmp_path):
    write_job(tmp_path, "a", shots=3, tips={"status": "available", "tip_count": 1})
    result = history.build_history(
        [{"job_id": "a", "created_at": 1}], tmp_path, lambda _id: "running"
    )
    entry = result["jobs"][0]
    assert entry["state"] == "running"
    assert entry["shot_count"] is None
    assert entry["tip_count"] is None


def test_jobs_without_queue_row_use_saved_files(tmp_path):
    write_job(tmp_path, "old", shots=2)
    result = history.build_history(
        [{"job_id": "old", "created_at": 1}, {"job_id": "lost", "created_at": 0}],
        tmp_path, lambda _id: None,
    )
    assert [e["state"] for e in result["jobs"]] == ["completed", "unknown"]
    assert result["schema_version"] == "1.0"
    assert result["limitations"]


# --- storage ---

def test_list_user_jobs_validates_limit(tmp_path):
    store = AuthStorage(tmp_path / "auth.sqlite3")
    store.initialize()
    for bad in (0, 201, True, "5"):
        with pytest.raises(ValueError):
            store.list_user_jobs("x", limit=bad)


# --- route ---

class FakeQueue:
    def __init__(self, states):
        self.states = states

    def status(self, job_id):
        state = self.states.get(job_id)
        return {"state": state} if state else None


class FakeService:
    def __init__(self, states):
        self.store = FakeQueue(states)


@pytest.fixture
def setup(monkeypatch, tmp_path):
    with tempfile.TemporaryDirectory() as folder:
        store = AuthStorage(Path(folder) / "auth.sqlite3")
        store.initialize()
        player = store.register("p@example.test", "PlayerPassword123!", "player")
        other = store.register("o@example.test", "OtherPassword123!", "player")
        coach = store.register("c@example.test", "CoachPassword123!", "coach")
        profile = store.create_player(coach["id"], "Sam")

        mine_old, mine_new, foreign, coached = (str(uuid4()) for _ in range(4))
        store.assign_job(mine_old, player["id"])
        store.assign_job(foreign, other["id"])
        store.assign_job(coached, coach["id"], profile["id"])
        import time as _time
        _time.sleep(1.1)  # created_at has 1 s resolution
        store.assign_job(mine_new, player["id"])

        write_job(tmp_path, mine_old, shots=4, tips={"status": "available", "tip_count": 2})
        write_job(tmp_path, mine_new, shots=1, tips={"status": "not_enough_shots", "tip_count": 0})
        write_job(tmp_path, foreign, shots=5, tips={"status": "available", "tip_count": 9})
        write_job(tmp_path, coached, shots=3)

        monkeypatch.setattr(video_api, "ANALYZED_DIR", tmp_path)
        monkeypatch.setattr(video_api, "_analysis_jobs", lambda: FakeService({
            mine_old: "completed", mine_new: "completed",
            foreign: "completed", coached: "completed",
        }))

        previous = app.dependency_overrides.get(_store)
        app.dependency_overrides[_store] = lambda: store
        try:
            with TestClient(app) as client:
                yield store, client, player, coach, dict(
                    mine_old=mine_old, mine_new=mine_new,
                    foreign=foreign, coached=coached,
                )
        finally:
            if previous is None:
                app.dependency_overrides.pop(_store, None)
            else:
                app.dependency_overrides[_store] = previous


def test_history_requires_sign_in(setup):
    _store_, client, *_ = setup
    client.cookies.clear()
    assert client.get("/video/history").status_code == 401


def test_history_lists_only_own_jobs_newest_first_with_tip_counts(setup):
    store, client, player, _coach, jobs = setup
    client.cookies.set("bullseye_session", store.create_session(player["id"]))
    body = client.get("/video/history").json()
    assert [e["job_id"] for e in body["jobs"]] == [jobs["mine_new"], jobs["mine_old"]]
    newest, oldest = body["jobs"]
    assert (newest["tips_status"], newest["tip_count"], newest["shot_count"]) == (
        "not_enough_shots", None, 1)
    assert (oldest["tips_status"], oldest["tip_count"], oldest["shot_count"]) == (
        "available", 2, 4)
    assert jobs["foreign"] not in json.dumps(body)


def test_coach_history_includes_player_name(setup):
    store, client, _player, coach, jobs = setup
    client.cookies.set("bullseye_session", store.create_session(coach["id"]))
    body = client.get("/video/history").json()
    assert [(e["job_id"], e["player_name"], e["tips_status"]) for e in body["jobs"]] == [
        (jobs["coached"], "Sam", "unavailable")
    ]


def test_history_is_not_a_guarded_result_route():
    from app.api.result_access import result_routes
    assert "/video/history" not in {r.path for r in result_routes(app)}
