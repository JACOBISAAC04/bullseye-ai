"""Rendered-video overlay: flight path, current-shot emphasis, panel, labels.

Synthetic black video; checks pixel colours in the rendered output (lossy
H.264, so colour checks use tolerances)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.analysis.shooting_analysis_renderer import ShootingAnalysisRenderer as R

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


def test_info_panel_sits_above_the_video_controls_strip(tmp_path):
    frames = _render(tmp_path, [_shot(1, 1, 10, 20, GREEN, 120, 100)])
    frame = frames[15]
    safe = int(round(R.CONTROLS_SAFE_FRACTION * H))
    # Controls strip left clear (the panel border sits on its top row; +3 px
    # for compression blur).
    assert frame[H - safe + 3:H, 0:350].max() < 40
    assert frame[H // 2:H - safe, 0:350].max() > 150  # panel text/border above it
    assert frame[0:60, 0:200].max() < 40            # top-left (hoop side) left clear


def test_summary_cards_stop_above_panel_on_narrow_video():
    frame = np.zeros((640, 360, 3), dtype=np.uint8)
    panel = (12, 150, 300, 520)
    summary = {"title": "Shot 1 / Right", "elbow": 140.0, "hip": 160.0, "knee": 165.0,
               "speed": None, "color": GREEN}
    R._draw_summary_boxes(frame, [summary, dict(summary), dict(summary)], 1.0, 360, avoid=panel)
    card_cols = frame[:, 360 - 240:360]
    assert card_cols[:panel[1]].max() > 0           # first card above the panel
    assert card_cols[panel[1]:].max() == 0          # nothing over or below it


def test_summary_cards_ignore_panel_when_columns_do_not_overlap():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    summary = {"title": "Shot 1 / Right", "elbow": 140.0, "hip": 160.0, "knee": 165.0,
               "speed": None, "color": GREEN}
    R._draw_summary_boxes(frame, [summary] * 3, 1.0, 640, avoid=(12, 150, 300, 290))
    assert frame[200:300, 400:640].max() > 0        # third card may go beside the panel


def test_skeleton_has_no_floating_angle_numbers():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    pose = {
        "pose_detected": True,
        "right_shoulder": {"x": 300, "y": 100}, "right_elbow": {"x": 340, "y": 140},
        "right_wrist": {"x": 330, "y": 80}, "right_hip": {"x": 300, "y": 220},
        "right_knee": {"x": 310, "y": 280}, "right_ankle": {"x": 305, "y": 340},
    }
    R._draw_skeleton(frame, pose, 1.0)
    assert frame.max() > 0                           # skeleton drawn
    b, g, r = frame[..., 0].astype(int), frame[..., 1].astype(int), frame[..., 2].astype(int)
    yellow = (g > 200) & (r > 200) & (b < 80)        # old label colour (BGR 0,255,255)
    assert not yellow.any()
    assert not hasattr(R, "_draw_angle_labels")


def test_velocity_overlay_lines_are_labelled_estimated():
    from app.analysis.shooting_analysis_renderer import ShootingAnalysisRenderer as R
    release = R._metric_lines({"release": {"ball_velocity_meters_per_second": 4.2}}, "RELEASE")
    flight = R._metric_lines({"trajectory": {"average_velocity_meters_per_second": 3.1,
                                             "peak_velocity_meters_per_second": 5.0}}, "FLIGHT")
    assert "Velocity (estimated): 4.20 m/s" in release
    assert "Avg velocity (estimated): 3.10 m/s" in flight
    assert "Peak velocity (estimated): 5.00 m/s" in flight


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
    assert (meta.frames, meta.width, meta.height) == (FRAMES, W, H)
    assert abs(meta.fps - FPS) < 0.01


def test_render_falls_back_to_mp4v_without_ffmpeg(tmp_path, monkeypatch):
    import imageio_ffmpeg
    from app.analysis.browser_video import inspect_video

    def missing():
        raise RuntimeError("no ffmpeg")
    monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", missing)
    frames = _render(tmp_path, [_shot(1, 1, 10, 20, GREEN, 340, 320)])
    assert len(frames) == FRAMES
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


def test_panel_measurement_frame_per_phase():
    from app.analysis.shooting_analysis_renderer import ShootingAnalysisRenderer as R
    data = {
        "set": {"frame": 300},
        "release": {"frame": 407, "angle_frame": 412},
        "follow_through": {"frame": 411},
    }
    assert R._measurement_frame(data, "SET") == 300
    assert R._measurement_frame(data, "RELEASE") == 412
    assert R._measurement_frame(data, "FOLLOW-THROUGH") == 411
    assert R._measurement_frame(data, "FLIGHT") is None
    assert R._measurement_frame({"release": {"frame": 407}}, "RELEASE") == 407
    for bad in (None, 0, -3, 4.0, True, "412"):
        assert R._measurement_frame({"set": {"frame": bad}}, "SET") is None
    assert R._measurement_frame({}, "SET") is None


def test_panel_phase_label_names_the_measurement_frame(tmp_path, monkeypatch):
    captured = []
    original = R._draw_panel

    def spy(frame, lines, *args, **kwargs):
        captured.append(list(lines))
        return original(frame, lines, *args, **kwargs)

    monkeypatch.setattr(R, "_draw_panel", staticmethod(spy))
    shot = _shot(1, 2, 8, 12, (0, 255, 0), 300, 100)
    metrics = {"shots": [{"set": {"frame": 5, "elbow_angle": 90.0},
                          "release": {"frame": 8, "angle_frame": 10, "elbow_angle": 170.0},
                          "follow_through": {"frame": 11, "knee_angle": 175.0}}]}
    R().render(_video(tmp_path / "in.avi"), {"shots": [shot]}, metrics, str(tmp_path / "out.mp4"))
    labels = {lines[1] for lines in captured if len(lines) > 1 and lines[1].startswith("Shot 1")}
    assert "Shot 1 (right) | SET @ f5" in labels
    assert "Shot 1 (right) | RELEASE @ f10" in labels
    assert "Shot 1 (right) | FOLLOW-THROUGH @ f11" in labels
    assert not any("FLIGHT @" in label for label in labels)  # no angles in flight
