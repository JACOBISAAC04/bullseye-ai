"""Output canvas: sizes, captions and the moving playhead."""

import numpy as np
import pytest

from app.analysis import video_layout as vl
from app.analysis.kinematic_sequence import JOINTS

FPS = 30.0


def _report(release=40, observed=True, hidden=()):
    peak = {"observed": observed, "state": "observed" if observed else "not_visible", "frame": release if observed else None,
            "degrees_per_second": 300.0 if observed else None}
    return {"shot_number": 1, "release_frame": release, "verdict": "Knees \u2192 Hips in order; shoulder and arm not visible",
            "peaks": {j: {"observed": False, "state": "not_visible"} if j in hidden else peak for j in JOINTS},
            "curves": {j: [float(5 * (i % 30)) for i in range(80)] for j in JOINTS} if observed else None}


@pytest.mark.parametrize("width,height", [(1024, 576), (640, 360), (1080, 1920), (641, 361)])
def test_standard_canvas_is_even_with_the_video_on_top(width, height):
    layout = vl.VideoLayout("standard", width, height)
    assert layout.size[0] % 2 == 0 and layout.size[1] % 2 == 0
    assert layout.video == (0, 0, width, height)
    assert layout.panel[1] >= height and layout.panel[1] + layout.panel[3] == layout.size[1]


@pytest.mark.parametrize("width,height", [(1024, 576), (1080, 1920), (720, 720), (1920, 1080)])
def test_vertical_canvas_keeps_clear_of_app_controls(width, height):
    layout = vl.VideoLayout("vertical", width, height)
    x, y, w, h = layout.video
    assert layout.size == (1080, 1920)
    assert abs(w / h - width / height) < 0.02
    assert x >= 0 and y >= 200 and y + h <= layout.panel[1]
    assert layout.panel[3] >= 300 and layout.panel[1] + layout.panel[3] <= 1920 - 300


def test_unknown_layout():
    with pytest.raises(ValueError):
        vl.VideoLayout("square", 640, 360)


def test_captions_follow_the_phases_without_overlap():
    shots = [{"release_frame": 40}, {"release_frame": 80}, {"release_frame": None}]
    metrics = [{"set": {"frame": 30}, "follow_through": {"frame": 44}}, {"set": {"frame": 70}}]
    windows = vl.phase_windows(shots, metrics, FPS)
    assert vl.caption_at(windows, 20) is None
    assert vl.caption_at(windows, 30) == "SET"
    assert vl.caption_at(windows, 40) == "RELEASE"
    assert vl.caption_at(windows, 52) == "FOLLOW-THROUGH"
    assert vl.caption_at(windows, 66) == "SET"       # the next shot cuts the hold short
    assert vl.caption_at(windows, 80) == "RELEASE"
    assert all(a[1] < b[0] for a, b in zip(windows, windows[1:]))


def _has_color(image, color):
    return bool((np.abs(image.astype(int) - np.array(color)).sum(axis=2) < 12).any())


def test_only_visible_joints_are_drawn_and_the_wrist_is_grey():
    chart = vl.ChartPanel(_report(hidden=("shoulder", "elbow")), FPS, 1024, 276, 1.0, 1)
    plot = chart.full[chart.top:chart.bottom, chart.left:chart.right]
    drawn = {joint: _has_color(plot, color) for joint, color in vl.JOINT_COLORS.items()}
    assert drawn["hip"] and not (drawn["shoulder"] or drawn["elbow"] or drawn["wrist"])
    entries = vl.legend_entries(_report(hidden=("shoulder", "elbow"))["peaks"])
    assert [text for text, _, _ in entries] == [
        "Knee", "Hip", "Wrist (not in order)", "Shoulder, elbow: not visible"]
    assert entries[2][1] == entries[3][1] == vl.GREYED
    only_wrist = vl.ChartPanel(_report(hidden=vl.ORDER_JOINTS), FPS, 1024, 276, 1.0, 1)
    assert _has_color(only_wrist.full[only_wrist.top:only_wrist.bottom, only_wrist.left:], vl.GREYED)


def test_vertical_layout_shows_the_verdict_above_and_the_numbers_below():
    layout = vl.VideoLayout("vertical", 1024, 576)
    panel = np.zeros((layout.panel[3], layout.panel[2], 3), np.uint8)
    frame = np.zeros((576, 1024, 3), np.uint8)
    plain = layout.compose(frame, panel, title="SHOT 1 OF 3")
    verdict = "No order measured; shoulder and arm not visible; knees and hips: seen too briefly"
    stats = vl.release_stats({"release": {"elbow_angle": 176.3}}, {"knee_bend": {"angle": None}})
    assert [value for _, value in stats] == ["176°", "not measured"]
    marked = layout.compose(frame, panel, title="SHOT 1 OF 3", verdict=verdict, stats=stats)
    changed = np.flatnonzero((plain != marked).any(axis=(1, 2)))
    top, bottom = layout.video[1], layout.panel[1] + layout.panel[3]
    assert ((changed < top) | (changed >= bottom)).all()
    assert (changed < top).any() and (changed >= bottom).any()
    lines = vl._two_lines(verdict, 30, 1000)
    assert len(lines) == 2 and all(vl.text_width(line, 30) <= 1000 for line in lines)


def test_arm_note_is_drawn_under_the_chart():
    report = _report(hidden=("elbow", "wrist"))
    plain = vl.ChartPanel(report, FPS, 1024, 276, 1.0, 1)
    noted = vl.ChartPanel({**report, "arm_note": "Arm hidden before release"}, FPS, 1024, 276, 1.0, 1)
    changed = np.flatnonzero((plain.full != noted.full).any(axis=(1, 2)))
    assert changed.size and changed.min() > noted.bottom


def test_low_frame_rate_chart_has_curves_but_no_peak_marks():
    marked = _report()
    marked["peaks"] = {j: {**peak, "degrees_per_second": 100.0} for j, peak in marked["peaks"].items()}
    low = {**marked, "status": "frame_rate_too_low"}
    with_marks = vl.ChartPanel(marked, FPS, 1024, 276, 1.0, 1)
    without = vl.ChartPanel(low, FPS, 1024, 276, 1.0, 1)
    x = int(without.x_of(40))
    area = np.s_[without.top:without.bottom, x + 6:x + 24]
    assert (with_marks.full[area] != without.full[area]).any()
    assert _has_color(without.full[without.top:without.bottom], vl.JOINT_COLORS["elbow"])


def test_playhead_moves_and_stays_inside_the_chart():
    chart = vl.ChartPanel(_report(), FPS, 1024, 276, 1.0, 1)
    def playhead(frame):
        return int(np.abs(chart.at(frame)[chart.top + 2].astype(int) - chart.dim[chart.top + 2]).sum(axis=1).argmax())
    early, late = playhead(25), playhead(50)
    assert chart.left <= early < late <= chart.right
    assert chart.at(1) is chart.dim and chart.at(80) is chart.full


@pytest.mark.parametrize("width,height", [(1024, 276), (360, 160), (1080, 652)])
def test_chart_draws_at_every_size_with_and_without_data(width, height):
    for observed in (True, False):
        chart = vl.ChartPanel(_report(observed=observed), FPS, width, height, height / 276, 2)
        assert chart.at(40).shape == (height, width, 3)
        assert chart.bottom - chart.top > height * 0.3


def test_caption_and_tag_are_drawn_over_the_video():
    layout = vl.VideoLayout("standard", 640, 360)
    panel = np.zeros((layout.panel[3], layout.panel[2], 3), np.uint8)
    frame = np.full((360, 640, 3), 90, np.uint8)
    plain = layout.compose(frame, panel)
    marked = layout.compose(frame, panel, caption="FOLLOW-THROUGH", tag="0.5x REPLAY")
    assert (plain[:360] == 90).all()
    assert marked[180:360].max() > 230
    assert (marked[:180] == 90).all()                # upper half (hoop side) stays clear
