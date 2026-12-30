import json
import uuid

from legacy_auth_client import LegacyAuthClient as TestClient
from app.main import app
from app.api import shot_statistics


def test_actual_http_route_exists():
    client = TestClient(app)
    response = client.get(
        "/api/jobs/not-a-uuid/shot-statistics"
    )
    assert response.status_code == 422


def test_real_app_statistics(tmp_path, monkeypatch):
    monkeypatch.setattr(shot_statistics, "ANALYZED_ROOT", tmp_path)

    job = str(uuid.uuid4())
    folder = tmp_path / job
    folder.mkdir()

    (folder / "shooting_metrics.json").write_text(
        json.dumps({
            "shot_count": 2,
            "shots": [
                {"shot_number": 1},
                {"shot_number": 2},
            ],
        }),
        encoding="utf-8",
    )

    response = TestClient(app).get(
        f"/api/jobs/{job}/shot-statistics"
    )

    assert response.status_code == 200

    result = response.json()

    assert result["shot_attempts"] == 2
    assert result["made"] == 0
    assert result["missed"] == 0
    assert result["unknown"] == 2
    assert result["shooting_percentage"] is None


def test_missing_report(tmp_path, monkeypatch):
    monkeypatch.setattr(shot_statistics, "ANALYZED_ROOT", tmp_path)

    job = str(uuid.uuid4())

    response = TestClient(app).get(
        f"/api/jobs/{job}/shot-statistics"
    )

    assert response.status_code == 404


def test_untrusted_outcome_stays_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(shot_statistics, "ANALYZED_ROOT", tmp_path)

    job = str(uuid.uuid4())
    folder = tmp_path / job
    folder.mkdir()

    (folder / "shooting_metrics.json").write_text(
        json.dumps({
            "shot_count": 1,
            "shots": [
                {"shot_number": 1, "outcome": "made"}
            ],
        }),
        encoding="utf-8",
    )

    response = TestClient(app).get(
        f"/api/jobs/{job}/shot-statistics"
    )

    assert response.status_code == 200
    assert response.json()["made"] == 0
    assert response.json()["unknown"] == 1