"""Orientation normalisation: rotation-tagged video becomes upright, once."""

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pytest

from app.analysis import video_orientation
from app.analysis.analysis_jobs import AnalysisJobStore, AnalysisWorker
from app.analysis.input_quality import VideoQualityError
from app.analysis.shooting_analysis_renderer import ShootingAnalysisRenderer
from app.analysis.video_orientation import normalize_analysis_video

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
# OpenCV rotation metadata -> ffmpeg -display_rotation (anticlockwise) that produces it.
DISPLAY_ROTATION = {90: -90, 180: 180, 270: 90}
FRAMES = 5
WIDTH, HEIGHT = 64, 48


def _video(path: Path, rotation: int, encode_args=()) -> Path:
    """H.264 clip, 64x48 stored, bright top-left corner, tagged with ``rotation``."""
    raw = path.parent / f"{path.stem}_raw.avi"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (WIDTH, HEIGHT))
    for _ in range(FRAMES):
        image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        image[:16, :16] = 255
        writer.write(image)
    writer.release()
    plain = path.parent / f"{path.stem}_plain.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(raw), *encode_args, "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(plain)], check=True)
    if rotation == 0:
        plain.rename(path)
        return path
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-display_rotation", str(DISPLAY_ROTATION[rotation]),
                    "-i", str(plain), "-c", "copy", str(path)], check=True)
    return path


def _read(path: Path):
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    meta = capture.get(cv2.CAP_PROP_ORIENTATION_META)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = capture.read()
    capture.release()
    assert ok
    return meta, count, frame


def _bright_corner(frame) -> str:
    h, w = frame.shape[:2]
    corners = {
        "top_left": frame[: h // 4, : w // 4],
        "top_right": frame[: h // 4, -w // 4:],
        "bottom_left": frame[-h // 4:, : w // 4],
        "bottom_right": frame[-h // 4:, -w // 4:],
    }
    return max(corners, key=lambda name: corners[name].mean())


def test_unrotated_video_is_returned_unchanged(tmp_path):
    source = _video(tmp_path / "plain.mp4", 0)
    job = tmp_path / "job"
    job.mkdir()
    assert normalize_analysis_video(source, job) == source
    assert list(job.iterdir()) == []


@pytest.mark.parametrize(
    "rotation, shape, corner",
    [(90, (WIDTH, HEIGHT), "top_right"), (180, (HEIGHT, WIDTH), "bottom_right"),
     (270, (WIDTH, HEIGHT), "bottom_left")],
)
def test_rotated_video_becomes_upright(tmp_path, rotation, shape, corner):
    source = _video(tmp_path / f"rot{rotation}.mp4", rotation)
    assert _read(source)[0] == rotation  # fixture really carries the tag
    source_bytes = source.read_bytes()
    job = tmp_path / "job"
    job.mkdir()
    target = normalize_analysis_video(source, job)
    assert target == job / "orientation_normalized.mp4"
    meta, count, frame = _read(target)
    assert meta == 0
    assert count == FRAMES  # frame numbering is preserved exactly
    assert frame.shape[:2] == shape
    assert _bright_corner(frame) == corner
    assert source.read_bytes() == source_bytes  # upload untouched
    assert sorted(p.name for p in job.iterdir()) == ["orientation_normalized.mp4"]


def test_refuses_to_overwrite(tmp_path):
    source = _video(tmp_path / "rot90.mp4", 90)
    job = tmp_path / "job"
    job.mkdir()
    (job / "orientation_normalized.mp4").write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        normalize_analysis_video(source, job)
    assert (job / "orientation_normalized.mp4").read_bytes() == b"existing"


def test_unsupported_rotation_fails_closed(tmp_path, monkeypatch):
    source = _video(tmp_path / "plain.mp4", 0)
    real = video_orientation._properties
    monkeypatch.setattr(video_orientation, "_properties", lambda path: {**real(path), "rotation": 45.0})
    with pytest.raises(VideoQualityError) as caught:
        normalize_analysis_video(source, tmp_path)
    assert caught.value.code == "unsupported_rotation"
    assert "upright" in caught.value.user_message


def test_frame_count_change_fails_and_cleans_up(tmp_path, monkeypatch):
    source = _video(tmp_path / "rot90.mp4", 90)
    job = tmp_path / "job"
    job.mkdir()
    real = video_orientation._properties

    def fake(path):
        props = real(path)
        if Path(path).parent == job:
            props["frames"] -= 1  # even a one-frame change would shift every label
        return props

    monkeypatch.setattr(video_orientation, "_properties", fake)
    with pytest.raises(VideoQualityError) as caught:
        normalize_analysis_video(source, job)
    assert caught.value.code == "orientation_failed"
    assert "frame count" not in caught.value.user_message  # no internals shown
    assert list(job.iterdir()) == []


# 12 frames at 10 fps with a 0.17 s gap after frame 6, like a phone clip with
# uneven timing. The ffmpeg 7.0.2 build bundled in the Linux imageio-ffmpeg
# wheel turned this into 13 frames (constant-rate output, one duplicate);
# that is the production failure on player2.mp4 (873 -> 874 frames).
GAP_ARGS = ["-vf", "setpts='(N*0.1+if(gte(N,6),0.17,0))/TB'", "-fps_mode", "vfr",
            "-video_track_timescale", "1000"]


def test_uneven_timing_keeps_every_frame(tmp_path):
    source = _video(tmp_path / "gap90.mp4", 90, GAP_ARGS)
    capture = cv2.VideoCapture(str(source))
    source_frames = 0
    while capture.read()[0]:
        source_frames += 1
    capture.release()
    assert source_frames == FRAMES
    job = tmp_path / "job"
    job.mkdir()
    target = normalize_analysis_video(source, job)
    capture = cv2.VideoCapture(str(target))
    decoded = 0
    while capture.read()[0]:
        decoded += 1
    capture.release()
    assert decoded == FRAMES
    assert _read(target)[1] == FRAMES


def test_reencode_passes_frame_timestamps_through(tmp_path, monkeypatch):
    # Guards the fix on platforms whose ffmpeg would not duplicate frames anyway.
    source = _video(tmp_path / "rot90.mp4", 90)
    job = tmp_path / "job"
    job.mkdir()
    calls = []
    real = video_orientation._run_ffmpeg
    monkeypatch.setattr(video_orientation, "_run_ffmpeg", lambda args: (calls.append(list(args)), real(args))[1])
    normalize_analysis_video(source, job)
    encode = next(args for args in calls if "libx264" in args)
    position = encode.index("-fps_mode")
    assert encode[position + 1] == "passthrough"
    assert position < encode.index(str(job / "orientation_stage1.partial.mp4"))


def test_ffmpeg_failure_is_a_clear_rejection_and_cleans_up(tmp_path, monkeypatch):
    source = _video(tmp_path / "rot90.mp4", 90)
    job = tmp_path / "job"
    job.mkdir()

    class Failed:
        returncode = 1
        stderr = "Invalid data found when processing input"

    monkeypatch.setattr(video_orientation.subprocess, "run", lambda *a, **k: Failed())
    with pytest.raises(VideoQualityError) as caught:
        normalize_analysis_video(source, job)
    assert caught.value.code == "orientation_failed"
    assert "Invalid data" not in caught.value.user_message
    assert list(job.iterdir()) == []


def test_internal_failures_stay_generic(tmp_path):
    source = _video(tmp_path / "rot90.mp4", 90)
    with pytest.raises(RuntimeError, match="output directory missing"):
        normalize_analysis_video(source, tmp_path / "missing")


def test_worker_shows_the_orientation_rejection(tmp_path, monkeypatch):
    source = _video(tmp_path / "rot90.mp4", 90)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    real = video_orientation._properties
    monkeypatch.setattr(
        video_orientation, "_properties",
        lambda path: {**real(path), "frames": real(path)["frames"] + (Path(path).parent == job_dir)},
    )
    store = AnalysisJobStore(tmp_path / "jobs.sqlite3")
    job_id = "6f1c2f9e-3d1b-4c55-9d6e-0d6f0c1c9a11"
    store.submit(job_id=job_id, user_id="1", video_path=str(source))
    worker = AnalysisWorker(store, lambda job: normalize_analysis_video(source, job_dir))
    worker.run_one()
    status = store.status(job_id)
    assert status["state"] == "failed"
    assert status["error"]["code"] == "orientation_failed"
    assert status["error"]["message"] == video_orientation.ORIENTATION_REJECTION_MESSAGE


@pytest.mark.parametrize("rotation", [0, 90])
def test_renderer_does_not_rotate_normalised_video_again(tmp_path, rotation):
    source = _video(tmp_path / f"rot{rotation}.mp4", rotation)
    job = tmp_path / "job"
    job.mkdir()
    analysed = normalize_analysis_video(source, job)
    output = job / "rendered.mp4"
    renderer = ShootingAnalysisRenderer()
    renderer.render(str(analysed), {"shots": []}, {"shots": []}, str(output))
    meta, count, frame = _read(output)
    x, y, w, h = renderer.layout_info["video_rect"]   # the chart panel is below
    frame = frame[y:y + h, x:x + w]
    expected = (WIDTH, HEIGHT) if rotation == 90 else (HEIGHT, WIDTH)
    assert frame.shape[:2] == expected
    assert _bright_corner(frame) == ("top_right" if rotation == 90 else "top_left")
    assert count == FRAMES
