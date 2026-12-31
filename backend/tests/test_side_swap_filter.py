"""Joints that jump to the other side are hidden, never interpolated."""

import copy

import pytest

from app.analysis.joint_angles import stored_angles
from app.analysis.side_swap_filter import reject_side_swaps

FPS = 30.0


def _pose(frame, **moved):
    """Standing player, torso 100 px, arms 60 px apart, drifting right."""
    points = {"shoulder": (0, 100), "elbow": (0, 140), "wrist": (20, 120), "index": (24, 112),
              "hip": (0, 200), "knee": (0, 250), "ankle": (0, 300)}
    pose = {"frame": frame, "pose_detected": True}
    for side, offset in (("right", 0), ("left", 60)):
        for joint, (x, y) in points.items():
            pose[f"{side}_{joint}"] = {"x": 100.0 + x + offset + 2 * frame, "y": float(y), "visibility": 0.99}
    for name, dx in moved.items():
        pose[name] = {**pose[name], "x": pose[name]["x"] + dx}
    pose.update(stored_angles(pose))
    return pose


def _frames(moves, count=12):
    return [_pose(f, **moves.get(f, {})) for f in range(1, count + 1)]


@pytest.mark.parametrize("bad", [(6,), (6, 7), (6, 7, 8)])
def test_short_jump_is_hidden_and_the_input_kept(bad):
    frames = _frames({f: {"right_elbow": 50} for f in bad})
    before = copy.deepcopy(frames)
    cleaned, report = reject_side_swaps(frames, FPS)
    assert frames == before
    assert report["rejected"] == [{"frame": f, "landmarks": ["right_elbow"]} for f in bad]
    point = cleaned[5]["right_elbow"]
    assert point["visibility"] == 0.0 and point["model_visibility"] == 0.99
    assert point["x"] == before[5]["right_elbow"]["x"]            # not interpolated
    assert cleaned[5]["right_elbow_angle"] is None and cleaned[5]["right_shoulder_angle"] is None
    assert cleaned[5]["left_elbow_angle"] is not None and cleaned[5]["right_knee_angle"] is not None
    assert cleaned[4] is frames[4]


def test_joint_placed_halfway_between_the_arms_is_hidden():
    report = reject_side_swaps(_frames({6: {"right_elbow": 28}}), FPS)[1]     # 28 of 60 px
    assert report["rejected"] == [{"frame": 6, "landmarks": ["right_elbow"]}]


def test_partly_swapped_neighbour_frame_is_hidden_too():
    report = reject_side_swaps(_frames({6: {"right_elbow": 50}, 7: {"right_elbow": 20}}), FPS)[1]
    assert [item["frame"] for item in report["rejected"]] == [6, 7]


@pytest.mark.parametrize("moves", [
    {},                                                        # normal movement
    {f: {"right_elbow": 50} for f in range(6, 13)},            # does not come back
    {f: {"right_elbow": 50} for f in range(4, 9)},             # too long to judge
    {6: {"right_elbow": -50}},                                 # away from the other arm
    {6: {"right_elbow": 8}},                                   # small wobble
])
def test_other_movement_is_kept(moves):
    frames = _frames(moves)
    cleaned, report = reject_side_swaps(frames, FPS)
    assert report["rejected"] == [] and cleaned == frames


def test_joints_close_together_are_left_alone():
    frames = [_pose(f, left_elbow=-45, **({"right_elbow": 15} if f == 6 else {})) for f in range(1, 13)]
    assert reject_side_swaps(frames, FPS)[1]["rejected"] == []


def test_missing_poses_and_short_clips():
    frames = _frames({6: {"right_elbow": 50}})
    frames[4] = {"frame": 5, "pose_detected": False}
    assert reject_side_swaps(frames, FPS)[1]["rejected"] == []
    assert reject_side_swaps([], FPS)[0] == []


@pytest.mark.parametrize("fps", [0, None, float("nan"), True])
def test_invalid_fps(fps):
    with pytest.raises(ValueError):
        reject_side_swaps([], fps)
