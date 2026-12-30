import json
from uuid import uuid4

import pytest

from app.api import video as video_api
from app.analysis.isolated_real_analysis import (
    invoke_isolated_analysis,
    real_child,
    validate_isolated_root,
)


def setup_paths(tmp_path):
    videos = tmp_path / "videos"
    output = tmp_path / "isolated"
    videos.mkdir()
    output.mkdir()
    video = videos / "sample.mp4"
    video.write_bytes(b"fake-video")
    return video, output


def test_child_redirects_and_restores_global(tmp_path, monkeypatch):
    video, output = setup_paths(tmp_path)
    job = str(uuid4())
    original = video_api.ANALYZED_DIR

    def fake_analysis(path, job_id):
        target = video_api.ANALYZED_DIR / job_id
        target.mkdir()
        (target / "shooting_metrics.json").write_text(
            '{"shot_count": 1}', encoding="utf-8"
        )
        return {"shot_count": 1}

    monkeypatch.setattr(
        video_api, "run_full_analysis", fake_analysis
    )
    result = real_child(video, job, output)

    assert result["completed"] is True
    assert video_api.ANALYZED_DIR == original
    assert (output / job / "shooting_metrics.json").is_file()


def test_child_restores_global_on_failure(tmp_path, monkeypatch):
    video, output = setup_paths(tmp_path)
    original = video_api.ANALYZED_DIR

    monkeypatch.setattr(
        video_api,
        "run_full_analysis",
        lambda *args: None,
    )
    with pytest.raises(ValueError):
        real_child(video, str(uuid4()), output)

    assert video_api.ANALYZED_DIR == original


def test_child_rejects_existing_output(tmp_path):
    video, output = setup_paths(tmp_path)
    job = str(uuid4())
    (output / job).mkdir()
    with pytest.raises(FileExistsError):
        real_child(video, job, output)


def test_parent_rejects_existing_output(tmp_path):
    video, output = setup_paths(tmp_path)
    job = str(uuid4())
    (output / job).mkdir()
    with pytest.raises(FileExistsError):
        invoke_isolated_analysis(video, job, output)


def test_parent_rejects_missing_video(tmp_path):
    _, output = setup_paths(tmp_path)
    with pytest.raises(FileNotFoundError):
        invoke_isolated_analysis(
            tmp_path / "missing.mp4", str(uuid4()), output
        )


def test_parent_rejects_invalid_job(tmp_path):
    video, output = setup_paths(tmp_path)
    with pytest.raises(ValueError):
        invoke_isolated_analysis(video, "../escape", output)


def test_parent_rejects_invalid_timeout(tmp_path):
    video, output = setup_paths(tmp_path)
    with pytest.raises(ValueError):
        invoke_isolated_analysis(
            video, str(uuid4()), output, timeout=0
        )


def test_parent_rejects_production_root(tmp_path, monkeypatch):
    video, _ = setup_paths(tmp_path)
    monkeypatch.chdir(tmp_path)
    production = tmp_path / "data" / "analyzed"
    production.mkdir(parents=True)

    with pytest.raises(ValueError):
        invoke_isolated_analysis(
            video, str(uuid4()), production
        )


def test_child_rejects_production_root(tmp_path, monkeypatch):
    video, _ = setup_paths(tmp_path)
    monkeypatch.chdir(tmp_path)
    production = tmp_path / "data" / "analyzed"
    production.mkdir(parents=True)

    with pytest.raises(ValueError):
        real_child(video, str(uuid4()), production)


def test_parent_rejects_production_ancestor(tmp_path, monkeypatch):
    video, _ = setup_paths(tmp_path)
    monkeypatch.chdir(tmp_path)
    production_parent = tmp_path / "data"
    production_parent.mkdir()

    with pytest.raises(ValueError):
        invoke_isolated_analysis(
            video, str(uuid4()), production_parent
        )


def test_parent_rejects_boolean_timeout(tmp_path):
    video, output = setup_paths(tmp_path)
    with pytest.raises(ValueError):
        invoke_isolated_analysis(
            video, str(uuid4()), output, timeout=True
        )