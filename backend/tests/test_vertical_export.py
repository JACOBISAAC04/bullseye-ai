"""9:16 export: made from saved data, atomic, never overwrites, own route."""

import json
from uuid import uuid4

import cv2
import numpy as np
import pytest

from app.analysis import analysis_jobs as aj
from app.analysis import vertical_export as ve
from app.analysis.kinematic_sequence import analyze_sequence
from app.api import video
from app.api.accounts import _csrf_for_session
from app.main import app
from legacy_auth_client import LegacyAuthClient as TestClient

FRAMES = 20


def _source(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (160, 96))
    for _ in range(FRAMES):
        writer.write(np.zeros((96, 160, 3), np.uint8))
    writer.release()


def _job(root, job_id="job"):
    uploads, job = root / "uploads", root / "analyzed" / job_id
    uploads.mkdir(parents=True)
    job.mkdir(parents=True)
    _source(uploads / "clip.avi")
    shots = [{"shot_number": 1, "arm": "right", "start_frame": 2, "release_frame": 6, "end_frame": 12,
              "color": (0, 255, 0), "trajectory": [
                  {"frame": f, "x": np.float32(10 * f), "y": 40, "interpolated": False} for f in range(6, 13)]}]
    poses = [{"pose_detected": False}] * FRAMES
    data = ve.build_overlay_data(
        source_name="clip.avi", fps=30.0, shots=shots, metrics={"shots": [{"set": {"frame": None}}]},
        pose_frames=poses, rim_frames=[None] * FRAMES,
        sequence_report=analyze_sequence(shots, poses, 30.0), layout={})
    (job / ve.OVERLAY_FILENAME).write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
    return uploads, job


def test_export_is_created_once_and_reused(tmp_path):
    uploads, job = _job(tmp_path)
    path = ve.create_vertical_video(job, uploads)
    capture = cv2.VideoCapture(str(path))
    assert (capture.get(3), capture.get(4)) == (1080, 1920)
    capture.release()
    before = path.stat().st_mtime_ns
    assert ve.create_vertical_video(job, uploads) == path
    assert path.stat().st_mtime_ns == before
    assert sorted(p.name for p in job.iterdir()) == [ve.OVERLAY_FILENAME, ve.VERTICAL_FILENAME]


def test_older_sequence_data_is_worked_out_again(tmp_path):
    uploads, job = _job(tmp_path)
    overlay = job / ve.OVERLAY_FILENAME
    data = json.loads(overlay.read_text(encoding="utf-8"))
    data["kinematic_sequence"] = {"schema_version": "1.0", "shots": [{"peaks": {}}]}
    overlay.write_text(json.dumps(data), encoding="utf-8")
    assert ve.create_vertical_video(job, uploads).stat().st_size > 0


def test_failed_render_leaves_no_file(tmp_path, monkeypatch):
    uploads, job = _job(tmp_path)
    def fail(*args, **kwargs):
        raise RuntimeError("encoder")
    monkeypatch.setattr(ve.ShootingAnalysisRenderer, "render", fail)
    with pytest.raises(RuntimeError):
        ve.create_vertical_video(job, uploads)
    assert [p.name for p in job.iterdir()] == [ve.OVERLAY_FILENAME]


def test_missing_inputs_and_unsafe_source_name(tmp_path):
    uploads, job = _job(tmp_path)
    with pytest.raises(FileNotFoundError):
        ve.create_vertical_video(tmp_path / "none", uploads)
    with pytest.raises(FileNotFoundError):
        ve.create_vertical_video(job, tmp_path)
    overlay = job / ve.OVERLAY_FILENAME
    data = json.loads(overlay.read_text(encoding="utf-8"))
    overlay.write_text(json.dumps({**data, "source_video": "../clip.avi"}), encoding="utf-8")
    with pytest.raises(ValueError):
        ve.create_vertical_video(job, uploads)


def test_rounding_never_lifts_a_landmark_over_the_visibility_gate():
    pose = ve._compact_pose({"pose_detected": True, "right_knee": {"x": 1.234, "y": 2, "visibility": 0.49996}})
    assert pose["right_knee"]["visibility"] < 0.5


@pytest.fixture
def site(monkeypatch, tmp_path):
    """The routes on a temporary queue whose worker the test steps by hand."""
    job_id = str(uuid4())
    uploads, folder = _job(tmp_path, job_id)
    service = aj.AnalysisJobService(aj.AnalysisJobStore(tmp_path / "jobs.sqlite3", queue_limit=1),
                                    video._run_queued_job, start_worker=False)
    monkeypatch.setattr(video, "ANALYZED_DIR", tmp_path / "analyzed")
    monkeypatch.setattr(video, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(video, "_analysis_jobs", lambda: service)
    client = TestClient(app)
    token = _csrf_for_session(client.cookies["bullseye_session"])
    client.cookies.set("bullseye_csrf", token)
    client.headers["x-bullseye-csrf"] = token
    return client, service, f"/video/results/{job_id}/vertical-video", folder, uploads


def test_export_is_queued_then_served(site):
    client, service, url, _, _ = site
    assert client.get(f"{url}/status").json()["state"] == "not_requested"
    assert client.get(url).status_code == 404                     # GET never renders
    response = client.post(url)
    assert response.status_code == 202
    assert (response.json()["state"], response.json()["queue_position"]) == ("queued", 1)
    assert client.post(url).json()["queue_position"] == 1         # asking twice changes nothing
    service.worker.run_one()
    assert service.worker.run_one() is None
    assert client.get(f"{url}/status").json()["state"] == "completed"
    served = client.get(url)
    assert served.status_code == 200 and served.headers["content-type"] == "video/mp4"
    assert client.post(url).json()["state"] == "completed"        # nothing queued again
    assert service.worker.run_one() is None


def test_export_waits_for_the_analysis_before_it(site, monkeypatch):
    client, service, url, _, _ = site
    seen = []
    monkeypatch.setattr(video, "_run_analysis_job",
                        lambda job: seen.append(client.get(f"{url}/status").json()["state"]))
    service.submit(str(uuid4()), "u1", "x.mp4")
    assert client.post(url).json()["queue_position"] == 2
    service.worker.run_one()
    assert seen == ["queued"]
    service.worker.run_one()
    assert client.get(f"{url}/status").json()["state"] == "completed"


def test_export_errors_are_reported_and_can_be_retried(site, monkeypatch):
    client, service, url, _, uploads = site
    monkeypatch.setattr(video, "UPLOAD_DIR", uploads / "gone")
    client.post(url)
    service.worker.run_one()
    assert client.get(f"{url}/status").json()["error"]["code"] == "source_missing"
    monkeypatch.setattr(video, "UPLOAD_DIR", uploads)
    assert client.post(url).json()["state"] == "queued"
    service.worker.run_one()
    assert client.get(f"{url}/status").json()["state"] == "completed"


def test_export_refusals(site):
    client, service, url, _, _ = site
    assert client.post(url, headers={"x-bullseye-csrf": "wrong"}).status_code == 403
    assert service.worker.run_one() is None
    assert client.post(f"/video/results/{uuid4()}/vertical-video").status_code == 404
    service.store.submit_export(str(uuid4()))                     # queue_limit is 1
    response = client.post(url)
    assert response.status_code == 503 and response.json()["detail"]["code"] == "queue_full"


def test_comparison_uses_only_the_main_part(tmp_path):
    from app.analysis.synchronized_comparison_video import _main_part
    info = {"frames": 100, "width": 640, "height": 532}
    path = tmp_path / "shooting_analysis.mp4"
    assert _main_part(path, info) == (100, None)            # older analysis
    layout = {"main_frames": 60, "video_rect": [0, 0, 640, 360], "size": [640, 532]}
    overlay = tmp_path / ve.OVERLAY_FILENAME
    overlay.write_text(json.dumps({"layout": layout}), encoding="utf-8")
    assert _main_part(path, info) == (60, [0, 0, 640, 360])
    overlay.write_text(json.dumps({"layout": {**layout, "video_rect": [0, 0, 900, 360]}}), encoding="utf-8")
    assert _main_part(path, info) == (100, None)
