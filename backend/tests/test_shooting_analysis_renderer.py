"""Rendered-video overlay: flight path, current-shot emphasis, layout,
shooter-only skeleton, replays.

Synthetic black video; checks pixel colours in the rendered output (lossy
H.264, so colour checks use tolerances)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.analysis.shooting_analysis_renderer import (
    ShootingAnalysisRenderer as R,
    shooter_frames,
)

W, H, FRAMES, FPS = 640, 360, 60, 30.0
GREEN, RED = (0, 255, 0), (0, 0, 255)


def _video(path: Path) -> str:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for _ in range(FRAMES):
        writer.write(np.zeros((H, W, 3), dtype=np.uint8))
    writer.release()
    return str(path)


def _points(frames, x0, x1, y):
    frames = list(frames)
    step = (x1 - x0) / max(1, len(frames) - 1)
    return [{"frame": f, "x": x0 + i * step, "y": y, "interpolated": False, "confidence": 0.9}
            for i, f in enumerate(frames)]


def _shot(number, start, release, end, color, possession_y, flight_y):
    # Possession (start..release-1) on one row, flight (release..end) on another.
    return {
        "shot_number": number, "arm": "right", "color": color,
        "start_frame": start, "release_frame": release, "end_frame": end,
        "trajectory": _points(range(start, release), 400, 600, possession_y)
        + _points(range(release, end + 1), 400, 600, flight_y),
    }


def _render(tmp_path, shots):
    out = tmp_path / "out.mp4"
    R().render(_video(tmp_path / "in.avi"), {"shots": shots}, {"shots": [{} for _ in shots]}, str(out))
    cap = cv2.VideoCapture(str(out))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    return frames


def _channel_max(frame, y, x0=420, x1=580, channel=1):
    return int(frame[y - 3:y + 4, x0:x1, channel].max())


def test_flight_points_exclude_possession_and_future():
    shot = _shot(1, 1, 10, 20, GREEN, 340, 320)
    assert R._flight_points(shot, 9) == []
    pts = R._flight_points(shot, 15)
    assert [p["frame"] for p in pts] == list(range(10, 16))
    assert [p["frame"] for p in R._flight_points(shot, 40)] == list(range(10, 21))


def test_flight_falls_back_to_start_without_release():
    shot = _shot(1, 1, 10, 20, GREEN, 340, 320)
    shot["release_frame"] = None
    assert R._flight_points(shot, 5)[0]["frame"] == 1


def test_current_shot_is_latest_in_flight():
    shots = [_shot(1, 1, 10, 20, GREEN, 340, 320), _shot(2, 25, 35, 45, RED, 300, 280)]
    assert R._current_shot_index(shots, 5) is None
    assert R._current_shot_index(shots, 12) == 0
    assert R._current_shot_index(shots, 30) == 0  # shot 2 still in possession
    assert R._current_shot_index(shots, 36) == 1


def test_rendered_path_has_no_possession_points(tmp_path):
    frames = _render(tmp_path, [_shot(1, 1, 10, 20, GREEN, 340, 320)])
    late = frames[30]
    assert _channel_max(late, 320) > 180          # flight drawn
    assert _channel_max(late, 340) < 40           # possession row stays black


def test_earlier_shot_stays_full_strength_when_next_shot_flies(tmp_path):
    assert R.FADED_PATH_ALPHA == 1.0
    shots = [_shot(1, 1, 10, 20, GREEN, 345, 330), _shot(2, 25, 35, 45, RED, 300, 290)]
    frames = _render(tmp_path, shots)
    before = frames[30 - 1]   # frame 30: shot 2 not yet released, shot 1 current
    after = frames[50 - 1]    # frame 50: shot 2 current
    assert _channel_max(before, 330, channel=1) > 180
    # No fading: the earlier shot keeps its own colour at full strength.
    assert _channel_max(after, 330, channel=1) > 200
    assert _channel_max(after, 330, channel=2) < 100   # still green (H.264 chroma bleed ~60)
    assert _channel_max(after, 290, channel=2) > 200   # current shot full strength
    assert _channel_max(after, 300, channel=2) < 40    # its possession row not drawn


def test_only_the_current_shot_has_the_marker_dot(tmp_path):
    shots = [_shot(1, 1, 10, 20, GREEN, 345, 330), _shot(2, 25, 35, 45, RED, 300, 290)]
    frame = _render(tmp_path, shots)[40 - 1]   # frame 40: shot 2 in flight at x=500
    # dot_r = 4 at 360p; rows 286-287 are inside shot 2's dot, above its line.
    assert frame[286:288, 495:506, 2].max() > 150
    # Shot 1 (past) ends at (600, 330): no dot above its line end.
    assert frame[324:327, 594:607, 1].max() < 60


# ----- overlay clarity (2026-12-19) ----------------------------------------

def _row_thickness(frame, x, y_centre, channel):
    column = frame[y_centre - 8:y_centre + 9, x, channel].astype(int)
    peak = column.max()
    return int((column >= peak * 0.5).sum())


def test_earlier_shot_keeps_full_line_width(tmp_path):
    shots = [_shot(1, 1, 10, 20, GREEN, 345, 330), _shot(2, 25, 35, 45, RED, 300, 290)]
    frames = _render(tmp_path, shots)
    current = _row_thickness(frames[30 - 1], 500, 330, channel=1)   # shot 1 current
    faded = _row_thickness(frames[50 - 1], 500, 330, channel=1)     # shot 1 past
    assert faded == current, (faded, current)


def test_render_writes_h264_when_ffmpeg_is_available(tmp_path):
    from app.analysis.browser_video import inspect_video
    _render(tmp_path, [_shot(1, 1, 10, 20, GREEN, 340, 320)])
    meta = inspect_video(tmp_path / "out.mp4")
    assert meta.browser_compatible, meta.codec
    replay = 2 * (min(FRAMES, 10 + 21) - 1 + 1)         # release 10: frames 1-31, twice
    assert (meta.frames, meta.width) == (FRAMES + replay, W)
    assert meta.height > H                              # chart panel below the video
    assert abs(meta.fps - FPS) < 0.01


def test_render_falls_back_to_mp4v_without_ffmpeg(tmp_path, monkeypatch):
    import imageio_ffmpeg
    from app.analysis.browser_video import inspect_video

    def missing():
        raise RuntimeError("no ffmpeg")
    monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", missing)
    frames = _render(tmp_path, [_shot(1, 1, 10, 20, GREEN, 340, 320)])
    assert len(frames) == FRAMES + 62
    # OpenCV's mp4v writer reports FourCC "FMP4" (MPEG-4 Part 2) on read.
    assert inspect_video(tmp_path / "out.mp4").codec.lower() in ("mp4v", "fmp4")


def test_odd_frame_size_uses_mp4v(tmp_path):
    writer = R._open_writer(str(tmp_path / "odd.mp4"), 30.0, 641, 360)
    try:
        assert isinstance(writer, cv2.VideoWriter)
    finally:
        writer.release()


def test_failed_encoder_raises_instead_of_hanging(tmp_path):
    from app.analysis.shooting_analysis_renderer import _FfmpegH264Writer
    import imageio_ffmpeg
    writer = _FfmpegH264Writer(
        imageio_ffmpeg.get_ffmpeg_exe(), str(tmp_path / "x.mp4"), 30.0, W, H,
        crf=20, preset="no-such-preset",
    )
    with pytest.raises(RuntimeError):
        for _ in range(200):
            writer.write(np.zeros((H, W, 3), dtype=np.uint8))
        writer.release()


# ----- visible dashes (2026-12-19) -------------------------------------------

def _runs(mask):
    """Lengths of on and off runs along a 1-D boolean mask (trimmed)."""
    on, off, prev, n = [], [], None, 0
    for v in [bool(x) for x in mask] + [None]:
        if v == prev:
            n += 1
            continue
        if prev is True:
            on.append(n)
        elif prev is False:
            off.append(n)
        prev, n = v, 1
    return on, off[1:-1] if len(off) > 2 else []


@pytest.mark.parametrize("width", [3, 5])
def test_estimated_run_of_short_links_shows_visible_gaps(width):
    canvas = np.zeros((40, 400, 3), dtype=np.uint8)
    # Interpolated points 5 px apart, as for real per-frame trajectory points.
    points = [{"x": 20 + 5 * i, "y": 20, "interpolated": True} for i in range(73)]
    R._draw_flight_path(canvas, points, (0, 255, 0), width)
    on, gaps = _runs(canvas[20, 15:385, 1] > 128)
    assert len(on) >= 8, on                          # many dashes, not one line
    # Visible pattern about 3.5w dash / 1.5w gap (round caps included).
    assert min(gaps) >= width + 1, gaps
    assert max(on[1:-1]) <= 4 * width, on


def test_observed_links_stay_solid():
    canvas = np.zeros((40, 200, 3), dtype=np.uint8)
    points = [{"x": 20 + 5 * i, "y": 20, "interpolated": False} for i in range(33)]
    R._draw_flight_path(canvas, points, (0, 255, 0), 3)
    on, gaps = _runs(canvas[20, 15:185, 1] > 128)
    assert len(on) == 1 and gaps == []


# ----- video-v2 (2026-12-30) -------------------------------------------------

def _person(x, y=100.0, size=60.0, visibility=0.9):
    def point(dx, dy):
        return {"x": x + dx, "y": y + dy, "visibility": visibility}
    pose = {"pose_detected": True}
    for side, dx in (("left", -8), ("right", 8)):
        pose.update({
            f"{side}_shoulder": point(dx, 0), f"{side}_elbow": point(dx + 15, 15),
            f"{side}_wrist": point(dx + 20, -10), f"{side}_index": point(dx + 22, -18),
            f"{side}_hip": point(dx, size), f"{side}_knee": point(dx, size + 40),
            f"{side}_ankle": point(dx, size + 80),
        })
    return pose


def test_skeleton_uses_joint_colours_on_the_shooting_side_and_skips_hidden_joints():
    from app.analysis.video_layout import JOINT_COLORS
    pose = _person(300)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    R._draw_skeleton(frame, pose, 1.0, "right")
    assert tuple(int(v) for v in frame[180, 308]) == JOINT_COLORS["knee"]
    assert tuple(int(v) for v in frame[180, 292]) != JOINT_COLORS["knee"]
    pose["right_ankle"]["visibility"] = 0.4
    hidden = np.zeros((360, 640, 3), dtype=np.uint8)
    R._draw_skeleton(hidden, pose, 1.0, "right")
    assert hidden[225, 308].max() == 0


def test_only_the_shooter_is_tracked_through_a_jump_to_a_bystander():
    poses = [_person(300 + i) for i in range(20)] + [_person(60) for _ in range(5)] \
        + [_person(325 + i) for i in range(20)]
    kept = shooter_frames(poses, [{"release_frame": 10}], 30.0)
    assert set(range(1, 21)) <= kept
    assert not kept & set(range(21, 26))
    assert set(range(26, 46)) <= kept
    assert shooter_frames([], [], 30.0) == set()
    assert shooter_frames([{"pose_detected": False}], [{"release_frame": 1}], 30.0) == set()


def test_replays_repeat_the_release_window_after_the_main_part(tmp_path):
    shots = [_shot(1, 1, 10, 20, GREEN, 340, 320), _shot(2, 35, 45, 55, RED, 300, 280)]
    calls = []
    renderer = R()
    renderer.render(
        _video(tmp_path / "in.avi"), {"shots": shots}, {"shots": [{}, {}]}, str(tmp_path / "o.mp4"),
        progress_callback=lambda done, total: calls.append((done, total)))
    windows = R._replay_windows(shots, FRAMES, FPS)
    assert windows == [(0, 1, 31), (1, 21, 60)]
    info = renderer.layout_info
    assert info["main_frames"] == FRAMES
    assert info["replay_frames"] == 2 * (31 + 40)
    # One constant total and a rising count, as live_progress requires.
    assert len({total for _, total in calls}) == 1
    assert [done for done, _ in calls] == sorted(done for done, _ in calls)
    assert calls[-1][0] == calls[-1][1] == FRAMES + 142


def test_replay_shows_only_its_own_shot(tmp_path):
    shots = [_shot(1, 1, 10, 20, GREEN, 345, 330), _shot(2, 25, 35, 45, RED, 300, 290)]
    frames = _render(tmp_path, shots)
    last = frames[-1]                            # end of shot 2's replay
    assert _channel_max(last, 290, channel=2) > 200
    assert _channel_max(last, 330, channel=1) < 60


def test_shot_without_release_has_no_replay(tmp_path):
    shot = _shot(1, 1, 10, 20, GREEN, 340, 320)
    shot["release_frame"] = None
    assert len(_render(tmp_path, [shot])) == FRAMES


def test_vertical_layout_is_9_by_16(tmp_path):
    from app.analysis.browser_video import inspect_video
    renderer = R()
    out = tmp_path / "v.mp4"
    renderer.render(_video(tmp_path / "in.avi"), {"shots": []}, {"shots": []}, str(out), layout="vertical")
    meta = inspect_video(out)
    assert (meta.width, meta.height, meta.frames) == (1080, 1920, FRAMES)
    assert meta.browser_compatible
    with pytest.raises(ValueError):
        renderer.render(str(tmp_path / "in.avi"), {"shots": []}, {"shots": []}, str(out), layout="square")


def test_no_stat_panels_remain():
    for name in ("_draw_panel", "_draw_summary_boxes", "_metric_lines", "_build_shot_summary"):
        assert not hasattr(R, name)


def test_replays_fade_in_without_touching_the_main_part(tmp_path):
    shot = _shot(1, 1, 10, 20, GREEN, 340, 320)
    faded = _render(tmp_path, [shot])
    old, R.CROSSFADE_SECONDS = R.CROSSFADE_SECONDS, 0.0
    try:
        (tmp_path / "cut").mkdir()
        cut = _render(tmp_path / "cut", [shot])
    finally:
        R.CROSSFADE_SECONDS = old
    assert len(faded) == len(cut)
    difference = [np.abs(a.astype(int) - b.astype(int)).max() for a, b in zip(faded, cut)]
    assert max(difference[:FRAMES - 3]) <= 12      # compression only
    assert difference[FRAMES + 1] > 40             # the first replay frames are blended
