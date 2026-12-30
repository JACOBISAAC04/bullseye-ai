"""Tests for tools/label_shots.py (key handling without a window)."""

import cv2
import numpy as np
import pytest

from tools.label_shots import (
    KEY_DELETE,
    KEY_END,
    KEY_LEFT,
    KEY_RIGHT,
    FrameStore,
    LabelSession,
    open_session,
    render,
    shot_order_problem,
)
from tools.shot_labels import load_label_document, new_label_document, save_label_document

SHA = "b" * 64
DELETE = next(iter(KEY_DELETE))


def _session(tmp_path, total=100):
    document = new_label_document("clip", SHA, 25.0, total, "owner")
    return LabelSession(document, tmp_path / "clip.shots.json", overwrite_existing=False)


def _press(session, keys):
    result = False
    for key in keys:
        result = session.handle_key(key if isinstance(key, int) else ord(key))
    return result


def _label_one_shot(session, start=10, set_frame=20, release=25, end=40):
    for frame, key in ((start, "s"), (set_frame, "t"), (release, "r"), (end, "e")):
        if frame is None:
            continue
        session.goto(frame)
        _press(session, [key])


def test_navigation_is_clamped(tmp_path):
    session = _session(tmp_path)
    _press(session, [next(iter(KEY_LEFT)), "a"])
    assert session.frame == 1
    _press(session, ["D", "D", next(iter(KEY_RIGHT)), "d"])
    assert session.frame == 23
    _press(session, ["A"])
    assert session.frame == 13
    _press(session, [next(iter(KEY_END)), "d"])
    assert session.frame == 100


def test_full_shot_saves_and_validates(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session)
    _press(session, ["m", "L", "w"])
    assert not session.dirty
    document = load_label_document(tmp_path / "clip.shots.json")
    assert document["shots"] == [
        {
            "shot_number": 1,
            "start_frame": 10,
            "set_frame": 20,
            "release_frame": 25,
            "end_frame": 40,
            "follow_through_frame": None,
            "outcome": "made",
            "arm": "left",
            "rim_visible": True,
            "notes": "",
        }
    ]


def test_marks_without_shot_need_start(tmp_path):
    session = _session(tmp_path)
    _press(session, ["r"])
    assert session.shots == [] and "start a shot" in session.message
    _press(session, ["s"])
    assert len(session.shots) == 1 and session.shots[0]["start_frame"] == 1


def test_incomplete_shot_is_not_saved(tmp_path):
    session = _session(tmp_path)
    _press(session, ["s", "w"])
    assert "NOT SAVED" in session.message and "release, end" in session.message
    assert not (tmp_path / "clip.shots.json").exists()


def test_out_of_order_marks_warn_and_refuse_save(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session, start=30, set_frame=None, release=20, end=40)
    assert shot_order_problem(session.shots[0])
    _press(session, ["w"])
    assert "NOT SAVED" in session.message


def test_rim_toggle_and_outcome_rules(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session)
    assert session.shots[0]["rim_visible"] is False
    _press(session, ["x"])
    assert session.shots[0]["outcome"] == "missed" and session.shots[0]["rim_visible"] is True
    _press(session, ["v"])
    assert session.shots[0]["outcome"] == "unknown" and session.shots[0]["rim_visible"] is False
    _press(session, ["c"])
    assert session.shots[0]["set_frame"] is None


def test_shots_sorted_and_renumbered_on_save(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session, 60, None, 70, 80)
    _press(session, ["n"])
    _label_one_shot(session, 10, None, 20, 30)
    _press(session, ["w"])
    shots = load_label_document(tmp_path / "clip.shots.json")["shots"]
    assert [(s["shot_number"], s["start_frame"]) for s in shots] == [(1, 10), (2, 60)]
    assert session.current == 0  # the shot being edited follows the sort


def test_overlapping_shots_refuse_save(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session, 10, None, 20, 40)
    _press(session, ["n"])
    _label_one_shot(session, 30, None, 50, 60)
    _press(session, ["w"])
    assert "overlap" in session.message


def test_delete_needs_two_presses(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session)
    _press(session, [DELETE])
    assert len(session.shots) == 1
    _press(session, ["d", DELETE])  # another key cancels; this press re-arms
    assert len(session.shots) == 1
    _press(session, [DELETE])
    assert session.shots == [] and session.current is None


def test_select_and_jump(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session, 10, 20, 25, 40)
    _press(session, ["n"])
    _label_one_shot(session, 50, None, 60, 70)
    _press(session, ["]"])
    assert session.current == 0 and session.frame == 10
    _press(session, ["3"])
    assert session.frame == 25
    _press(session, ["["])
    assert session.current == 1 and session.frame == 50
    _press(session, ["2"])
    assert session.frame == 50 and "not marked" in session.message


def test_new_shot_inherits_arm(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session)
    _press(session, ["L", "n"])
    assert session.shots[1]["arm"] == "left"


def test_quit_asks_when_unsaved(tmp_path):
    session = _session(tmp_path)
    assert _press(session, ["q"]) is True
    session = _session(tmp_path)
    _press(session, ["s"])
    assert _press(session, ["q"]) is False
    assert _press(session, ["q"]) is True
    session = _session(tmp_path)
    _press(session, ["s"])
    assert _press(session, ["q", "d", "q"]) is False


def test_second_save_overwrites_own_file(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session)
    _press(session, ["w", "m", "w"])
    assert load_label_document(tmp_path / "clip.shots.json")["shots"][0]["outcome"] == "made"


def test_first_save_refuses_existing_file(tmp_path):
    (tmp_path / "clip.shots.json").write_text("{}", encoding="utf-8")
    session = _session(tmp_path)
    _label_one_shot(session)
    _press(session, ["w"])
    assert "NOT SAVED" in session.message
    assert (tmp_path / "clip.shots.json").read_text(encoding="utf-8") == "{}"


def test_playback_stops_at_end(tmp_path):
    session = _session(tmp_path, total=3)
    _press(session, [" "])
    for _ in range(5):
        session.advance_playback()
    assert session.frame == 3 and not session.playing


def _open(tmp_path, resume, sha=SHA, total=100):
    return open_session(tmp_path / "v.mp4", "clip", tmp_path, "owner", resume, total, 25.0, sha)


def test_open_session_new_and_resume(tmp_path):
    with pytest.raises(ValueError, match="nothing to resume"):
        _open(tmp_path, resume=True)
    session = _open(tmp_path, resume=False)
    _label_one_shot(session)
    _press(session, ["w"])
    with pytest.raises(ValueError, match="--resume"):
        _open(tmp_path, resume=False)
    resumed = _open(tmp_path, resume=True)
    assert resumed.shots[0]["release_frame"] == 25 and resumed.frame == 10
    _press(resumed, ["u", "w"])
    assert "saved" in resumed.message


def test_resume_rejects_other_file(tmp_path):
    save_label_document(
        tmp_path / "clip.shots.json", new_label_document("clip", SHA, 25.0, 100, "owner"), overwrite=False
    )
    with pytest.raises(ValueError, match="sha256"):
        _open(tmp_path, resume=True, sha="c" * 64)
    with pytest.raises(ValueError, match="total_frames"):
        _open(tmp_path, resume=True, total=99)


def _write_video(path, frames=12, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, size)
    for index in range(frames):
        writer.write(np.full((size[1], size[0], 3), index * 20, dtype=np.uint8))
    writer.release()


def test_frame_store_and_render(tmp_path):
    video = tmp_path / "v.avi"
    _write_video(video)
    frames = FrameStore(video)
    assert len(frames) == 12
    assert frames.image(1).shape == (48, 64, 3)
    assert frames.image(12).mean() > frames.image(1).mean()
    session = _session(tmp_path, total=len(frames))
    _label_one_shot(session, 2, 3, 4, 8)
    session.show_help = True
    canvas = render(session, frames.image(session.frame), frames.fps)
    assert canvas.shape[1] == 64 and canvas.shape[0] == 54 + 48 + 34 + 26


def test_frame_store_rejects_unreadable(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        FrameStore(bad)


@pytest.mark.parametrize("rotate, shape", [(0, (48, 64, 3)), (90, (64, 48, 3)), (180, (48, 64, 3)), (270, (64, 48, 3))])
def test_frame_store_rotation_is_display_only(tmp_path, rotate, shape):
    video = tmp_path / "v.avi"
    _write_video(video)
    frames = FrameStore(video, rotate=rotate)
    assert len(frames) == 12  # frame count and numbering unchanged
    assert frames.image(1).shape == shape


def test_frame_store_rotation_marks_the_right_corner(tmp_path):
    video = tmp_path / "corner.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[:12, :12] = 255  # bright top-left corner
    writer.write(image)
    writer.release()
    rotated = FrameStore(video, rotate=90).image(1)  # clockwise: top-left -> top-right
    assert rotated[:10, -10:].mean() > 200 and rotated[:10, :10].mean() < 50


@pytest.mark.parametrize("rotate", [45, -90, 90.0, True])
def test_frame_store_rejects_bad_rotation(tmp_path, rotate):
    video = tmp_path / "v.avi"
    _write_video(video)
    with pytest.raises(ValueError, match="rotate"):
        FrameStore(video, rotate=rotate)


def test_frame_store_fits_tall_frames(tmp_path):
    video = tmp_path / "tall.avi"
    _write_video(video, frames=2, size=(64, 48))
    frames = FrameStore(video, rotate=90, max_height=32)
    assert frames.image(1).shape[0] == 32


def test_main_rejects_unknown_rotation(tmp_path):
    from tools.label_shots import main

    with pytest.raises(SystemExit):
        main([str(tmp_path / "v.mp4"), "--rotate", "45"])


def test_follow_through_mark_jump_and_clear(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session)
    session.goto(30)
    _press(session, ["f"])
    assert session.shots[0]["follow_through_frame"] == 30
    session.goto(1)
    _press(session, ["5"])
    assert session.frame == 30
    _press(session, ["w"])
    saved = load_label_document(tmp_path / "clip.shots.json")
    assert saved["schema_version"] == "1.1" and saved["shots"][0]["follow_through_frame"] == 30
    _press(session, ["C"])
    assert session.shots[0]["follow_through_frame"] is None


def test_follow_through_before_release_warns_and_refuses(tmp_path):
    session = _session(tmp_path)
    _label_one_shot(session)
    session.goto(22)
    _press(session, ["f"])
    assert shot_order_problem(session.shots[0]) == "follow-through must be after release"
    _press(session, ["w"])
    assert "NOT SAVED" in session.message


def test_resuming_a_1_0_file_saves_as_1_1(tmp_path):
    document = new_label_document("clip", SHA, 25.0, 100, "owner")
    document["schema_version"] = "1.0"
    document["shots"] = [{"shot_number": 1, "start_frame": 10, "set_frame": None, "release_frame": 25,
                          "end_frame": 40, "outcome": "unknown", "arm": "right", "rim_visible": False, "notes": ""}]
    save_label_document(tmp_path / "clip.shots.json", document, overwrite=False)
    session = _open(tmp_path, resume=True)
    _press(session, ["u", "w"])
    saved = load_label_document(tmp_path / "clip.shots.json")
    assert saved["schema_version"] == "1.1" and saved["shots"][0]["follow_through_frame"] is None
