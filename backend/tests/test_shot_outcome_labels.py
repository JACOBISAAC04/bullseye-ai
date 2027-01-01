"""Owner-entered made/missed labels (branch made-missed, 2026-12-19)."""

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.api import shot_statistics
from app.api.accounts import _csrf_for_session, _store
from app.auth_storage import AuthStorage
from app.main import app


def _write_report(root: Path, job: str, shots):
    folder = root / job
    folder.mkdir()
    (folder / "shooting_metrics.json").write_text(
        json.dumps({"shot_count": len(shots), "shots": shots}),
        encoding="utf-8",
    )


def _shot(number, start=10, end=40):
    return {"shot_number": number, "start_frame": start, "end_frame": end}


def _login(client, store, user):
    token = store.create_session(user["id"])
    client.cookies.set("bullseye_session", token)
    client.cookies.set("bullseye_csrf", _csrf_for_session(token))


def _csrf(client):
    return {"x-bullseye-csrf": client.cookies.get("bullseye_csrf", "")}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(shot_statistics, "ANALYZED_ROOT", tmp_path)
    # Owner/admin labelling (2026-12-21): owner and coach are allowlisted,
    # "other" is a normal user. Spacing and case are normalised.
    monkeypatch.setenv(
        "BULLSEYE_OUTCOME_LABELLERS", " Owner@Example.test ,coach@example.test,, "
    )
    with tempfile.TemporaryDirectory() as folder:
        store = AuthStorage(Path(folder) / "auth.sqlite3")
        store.initialize()
        owner = store.register("owner@example.test", "OwnerPassword123!", "player")
        other = store.register("other@example.test", "OtherPassword123!", "player")
        coach = store.register("coach@example.test", "CoachPassword123!", "coach")

        job = str(uuid4())
        store.assign_job(job, owner["id"])
        _write_report(tmp_path, job, [_shot(1), _shot(2), _shot(3)])

        previous = app.dependency_overrides.get(_store)
        app.dependency_overrides[_store] = lambda: store
        try:
            with TestClient(app) as mine, TestClient(app) as theirs, \
                    TestClient(app) as coach_client, TestClient(app) as anon:
                _login(mine, store, owner)
                _login(theirs, store, other)
                _login(coach_client, store, coach)
                yield {
                    "root": tmp_path, "store": store, "job": job,
                    "owner": owner, "other": other, "coach": coach,
                    "mine": mine, "theirs": theirs,
                    "coach_client": coach_client, "anon": anon,
                }
        finally:
            if previous is None:
                app.dependency_overrides.pop(_store, None)
            else:
                app.dependency_overrides[_store] = previous


def _put(client, job, number, outcome, headers=None):
    return client.put(
        f"/api/jobs/{job}/shots/{number}/outcome",
        json={"outcome": outcome},
        headers=_csrf(client) if headers is None else headers,
    )


# --- storage -------------------------------------------------------------

def test_store_saves_overwrites_and_clears(env):
    store, job, owner = env["store"], env["job"], env["owner"]
    store.set_shot_outcome(job, owner["id"], 2, "made")
    store.set_shot_outcome(job, owner["id"], 2, "missed")
    labels = store.list_shot_outcomes(job)
    assert list(labels) == [2]
    assert labels[2]["outcome"] == "missed"
    assert labels[2]["reviewer_id"] == owner["id"]

    store.set_shot_outcome(job, owner["id"], 2, "unknown")
    assert store.list_shot_outcomes(job) == {}


def test_store_refuses_non_owner_and_bad_values(env):
    store, job = env["store"], env["job"]
    with pytest.raises(PermissionError):
        store.set_shot_outcome(job, env["other"]["id"], 1, "made")
    for number, outcome in ((0, "made"), (True, "made"), (1, "scored")):
        with pytest.raises(ValueError):
            store.set_shot_outcome(job, env["owner"]["id"], number, outcome)
    assert store.list_shot_outcomes(job) == {}


def test_database_rejects_unknown_rows(env):
    with closing(sqlite3.connect(env["store"].database)) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO shot_outcome_labels VALUES (?, 1, 'unknown', ?, 0)",
                (env["job"], env["owner"]["id"]),
            )


def test_labels_are_deleted_with_the_account(env):
    store, job, owner = env["store"], env["job"], env["owner"]
    store.set_shot_outcome(job, owner["id"], 1, "made")
    with closing(store._connect()) as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (owner["id"],))
        conn.commit()
    assert store.list_shot_outcomes(job) == {}


def test_initialize_is_repeatable_on_an_existing_database(env):
    store = env["store"]
    store.set_shot_outcome(env["job"], env["owner"]["id"], 1, "made")
    store.initialize()
    assert store.list_shot_outcomes(env["job"])[1]["outcome"] == "made"


# --- API -----------------------------------------------------------------

def test_owner_labels_fill_the_statistics(env):
    mine, job = env["mine"], env["job"]

    before = mine.get(f"/api/jobs/{job}/shot-statistics").json()
    assert before["shooting_percentage"] is None
    assert before["unknown"] == 3

    assert _put(mine, job, 1, "made").status_code == 200
    assert _put(mine, job, 2, "made").status_code == 200
    response = _put(mine, job, 3, "missed")
    assert response.status_code == 200

    result = response.json()
    assert (result["made"], result["missed"], result["unknown"]) == (2, 1, 0)
    assert result["shooting_percentage"] == 66.67
    assert result["all_attempts_classified"] is True
    assert result["outcome_policy"] == "human_review_only"
    assert [s["outcome"] for s in result["shots"]] == ["made", "made", "missed"]
    assert all(s["verified"] for s in result["shots"])
    assert mine.get(f"/api/jobs/{job}/shot-statistics").json() == result


def test_unknown_clears_a_label(env):
    mine, job = env["mine"], env["job"]
    _put(mine, job, 1, "made")
    result = _put(mine, job, 1, "unknown").json()
    assert result["made"] == 0
    assert result["unknown"] == 3
    assert result["shooting_percentage"] is None


def test_coach_owner_can_label(env):
    store, coach = env["store"], env["coach"]
    player = store.create_player(coach["id"], "Sam")
    job = str(uuid4())
    store.assign_job(job, coach["id"], player["id"])
    _write_report(env["root"], job, [_shot(1)])

    result = _put(env["coach_client"], job, 1, "missed").json()
    assert result["missed"] == 1
    assert result["shooting_percentage"] == 0.0


def test_other_account_cannot_label_or_read(env):
    job, theirs = env["job"], env["theirs"]
    assert _put(theirs, job, 1, "made").status_code == 404
    assert theirs.get(f"/api/jobs/{job}/shot-statistics").status_code == 404
    assert env["store"].list_shot_outcomes(job) == {}


def test_owner_not_on_the_allowlist_cannot_label(env):
    store, theirs = env["store"], env["theirs"]
    job = str(uuid4())
    store.assign_job(job, env["other"]["id"])
    _write_report(env["root"], job, [_shot(1)])

    response = _put(theirs, job, 1, "made")
    assert response.status_code == 403
    assert "email" not in response.text.lower()
    assert store.list_shot_outcomes(job) == {}
    # Reading the (empty) statistics of their own job still works.
    stats = theirs.get(f"/api/jobs/{job}/shot-statistics")
    assert stats.status_code == 200
    assert stats.json()["made"] == 0


def test_empty_allowlist_blocks_everyone(env, monkeypatch):
    monkeypatch.delenv("BULLSEYE_OUTCOME_LABELLERS", raising=False)
    assert _put(env["mine"], env["job"], 1, "made").status_code == 403
    monkeypatch.setenv("BULLSEYE_OUTCOME_LABELLERS", " , ")
    assert _put(env["mine"], env["job"], 1, "made").status_code == 403
    assert env["store"].list_shot_outcomes(env["job"]) == {}


def test_existing_labels_still_count_after_removal_from_allowlist(env, monkeypatch):
    assert _put(env["mine"], env["job"], 1, "made").status_code == 200
    monkeypatch.setenv("BULLSEYE_OUTCOME_LABELLERS", "coach@example.test")
    assert _put(env["mine"], env["job"], 1, "missed").status_code == 403
    stats = env["mine"].get(f"/api/jobs/{env['job']}/shot-statistics").json()
    assert stats["made"] == 1


def test_auth_me_reports_the_labeller_flag(env):
    assert env["mine"].get("/auth/me").json()["can_label_outcomes"] is True
    assert env["coach_client"].get("/auth/me").json()["can_label_outcomes"] is True
    assert env["theirs"].get("/auth/me").json()["can_label_outcomes"] is False


def test_can_label_outcomes_rejects_bad_users(monkeypatch):
    from app.api.accounts import can_label_outcomes
    monkeypatch.setenv("BULLSEYE_OUTCOME_LABELLERS", "a@example.test")
    assert can_label_outcomes({"email": "A@example.test "}) is True
    for user in (None, {}, {"email": None}, {"email": ""}, {"email": 5},
                 {"email": "b@example.test"}, {"email": "a@example.test.evil"}):
        assert can_label_outcomes(user) is False


def test_anonymous_cannot_label(env):
    response = _put(env["anon"], env["job"], 1, "made", headers={})
    assert response.status_code == 401
    assert env["store"].list_shot_outcomes(env["job"]) == {}


def test_label_requires_csrf(env):
    response = _put(env["mine"], env["job"], 1, "made", headers={})
    assert response.status_code == 403
    wrong = _put(env["mine"], env["job"], 1, "made",
                 headers={"x-bullseye-csrf": "not-the-token"})
    assert wrong.status_code == 403
    assert env["store"].list_shot_outcomes(env["job"]) == {}


@pytest.mark.parametrize("body", [
    {"outcome": "scored"},
    {"outcome": "MADE"},
    {"outcome": None},
    {},
    {"outcome": "made", "reviewer": "someone-else"},
])
def test_invalid_body_is_rejected(env, body):
    response = env["mine"].put(
        f"/api/jobs/{env['job']}/shots/1/outcome",
        json=body,
        headers=_csrf(env["mine"]),
    )
    assert response.status_code == 422
    assert env["store"].list_shot_outcomes(env["job"]) == {}


@pytest.mark.parametrize("number", ["0", "-1", "abc", "10001"])
def test_invalid_shot_number_is_rejected(env, number):
    assert _put(env["mine"], env["job"], number, "made").status_code == 422


def test_shot_not_in_report_is_404(env):
    assert _put(env["mine"], env["job"], 4, "made").status_code == 404
    assert env["store"].list_shot_outcomes(env["job"]) == {}


def test_shot_without_evidence_frames_cannot_be_verified(env):
    store, owner = env["store"], env["owner"]
    job = str(uuid4())
    store.assign_job(job, owner["id"])
    _write_report(env["root"], job, [{"shot_number": 1}])
    assert _put(env["mine"], job, 1, "made").status_code == 422
    assert _put(env["mine"], job, 1, "unknown").status_code == 200


def test_missing_report_is_404(env):
    store, owner = env["store"], env["owner"]
    job = str(uuid4())
    store.assign_job(job, owner["id"])
    assert _put(env["mine"], job, 1, "made").status_code == 404


def test_report_outcomes_are_still_ignored(env):
    """An "outcome" field inside the saved report is not a human label."""
    store, owner = env["store"], env["owner"]
    job = str(uuid4())
    store.assign_job(job, owner["id"])
    shot = _shot(1)
    shot["outcome"] = "made"
    _write_report(env["root"], job, [shot])
    result = env["mine"].get(f"/api/jobs/{job}/shot-statistics").json()
    assert result["made"] == 0 and result["unknown"] == 1


def test_label_for_a_removed_shot_number_is_ignored(env):
    store, owner, job = env["store"], env["owner"], env["job"]
    store.set_shot_outcome(job, owner["id"], 9, "made")
    result = env["mine"].get(f"/api/jobs/{job}/shot-statistics").json()
    assert result["made"] == 0 and result["shot_attempts"] == 3
