
from uuid import uuid4

from legacy_auth_client import LegacyAuthClient as TestClient
from app.main import app
from app.api import video


def test_browser_video_registered():
    assert (
        "/video/results/{job_id}/browser-video"
        in app.openapi()["paths"]
    )


def test_browser_video_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(
        video,
        "ANALYZED_DIR",
        tmp_path / "analyzed",
    )

    response = TestClient(app).get(
        f"/video/results/{uuid4()}/browser-video"
    )

    assert response.status_code == 404


def test_browser_video_range(monkeypatch, tmp_path):
    monkeypatch.setattr(
        video,
        "ANALYZED_DIR",
        tmp_path,
    )

    job = uuid4()
    folder = tmp_path / str(job)
    folder.mkdir()

    payload = b"0123456789" * 100

    (folder / "shooting_analysis_browser.mp4").write_bytes(
        payload
    )

    response = TestClient(app).get(
        f"/video/results/{job}/browser-video",
        headers={"Range": "bytes=0-99"},
    )

    assert response.status_code == 206
    assert response.content == payload[:100]
    assert response.headers["content-range"] == (
        "bytes 0-99/1000"
    )
    assert response.headers["content-type"].startswith(
        "video/mp4"
    )


def test_original_video_endpoint_preserved():
    assert (
        "/video/results/{job_id}/video"
        in app.openapi()["paths"]
    )
