import copy

import pytest

from app.analysis.hoop_sanity import filter_rims_below_hips


def _pose(frame, left_y, right_y, detected=True):
    return {
        "frame": frame,
        "pose_detected": detected,
        "left_hip": {"x": 0.0, "y": left_y, "z": 0.0},
        "right_hip": {"x": 0.0, "y": right_y, "z": 0.0},
    }


def _rim(y):
    return {"x": 100.0, "y": y, "w": 40.0, "h": 12.0}


def test_drops_rim_below_lower_hip_and_keeps_others():
    rims = [_rim(100.0), _rim(672.0), _rim(305.0), None]
    poses = [_pose(1, 300.0, 310.0), _pose(2, 300.0, 310.0), _pose(3, 300.0, 310.0), _pose(4, 300.0, 310.0)]
    filtered, dropped = filter_rims_below_hips(rims, poses)
    assert filtered == [_rim(100.0), None, _rim(305.0), None]
    assert dropped == [1]


def test_frames_without_pose_keep_their_rim():
    rims = [_rim(672.0), _rim(672.0), _rim(672.0)]
    poses = [_pose(2, 300.0, 300.0, detected=False), {"frame": 3, "pose_detected": True}]
    filtered, dropped = filter_rims_below_hips(rims, poses)
    assert filtered == rims
    assert dropped == []


def test_one_based_pose_frames_map_to_zero_based_rims():
    rims = [_rim(500.0), _rim(500.0)]
    filtered, dropped = filter_rims_below_hips(rims, [_pose(2, 400.0, 400.0)])
    assert dropped == [1]
    assert filtered[0] == _rim(500.0)


def test_inputs_not_mutated():
    rims = [_rim(672.0)]
    poses = [_pose(1, 300.0, 300.0)]
    before = (copy.deepcopy(rims), copy.deepcopy(poses))
    filter_rims_below_hips(rims, poses)
    assert (rims, poses) == before


def test_non_finite_hip_is_ignored():
    rims = [_rim(672.0)]
    filtered, dropped = filter_rims_below_hips(rims, [_pose(1, float("nan"), 300.0)])
    assert filtered == rims and dropped == []


@pytest.mark.parametrize("frame", [0, 1.0, "1", None])
def test_rejects_bad_pose_frame_numbers(frame):
    with pytest.raises(ValueError):
        filter_rims_below_hips([_rim(1.0)], [_pose(frame, 1.0, 1.0)])


def test_rejects_non_list_inputs():
    with pytest.raises(ValueError):
        filter_rims_below_hips(None, [])
    with pytest.raises(ValueError):
        filter_rims_below_hips([], {})


def test_low_camera_rim_below_shoulders_but_above_hips_is_kept():
    # video4: low camera, shooter near it; shoulders (y~70) above the rim (y~160), hips (y~280) below it.
    pose = {"frame": 1, "pose_detected": True,
            "left_shoulder": {"x": 0.0, "y": 70.0, "z": 0.0}, "right_shoulder": {"x": 0.0, "y": 72.0, "z": 0.0},
            "left_hip": {"x": 0.0, "y": 280.0, "z": 0.0}, "right_hip": {"x": 0.0, "y": 282.0, "z": 0.0}}
    filtered, dropped = filter_rims_below_hips([_rim(160.0)], [pose])
    assert filtered == [_rim(160.0)] and dropped == []
