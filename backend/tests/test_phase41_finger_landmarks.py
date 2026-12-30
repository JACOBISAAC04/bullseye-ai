"""Observed index/middle finger landmarks for Phase 41."""

from types import SimpleNamespace

from app.analysis.hand_landmark_extraction import (
    extract_hand_observations,
)


FINGER_INDICES = {
    "index_mcp": 5,
    "index_pip": 6,
    "index_dip": 7,
    "index_tip": 8,
    "middle_mcp": 9,
    "middle_pip": 10,
    "middle_dip": 11,
    "middle_tip": 12,
}


def make_results(*, bad_index=None):
    landmarks = [
        SimpleNamespace(
            x=0.1 + i * 0.01,
            y=0.2 + i * 0.01,
        )
        for i in range(21)
    ]

    if bad_index is not None:
        landmarks[bad_index].x = float("nan")

    return SimpleNamespace(
        multi_hand_landmarks=[
            SimpleNamespace(landmark=landmarks)
        ],
        multi_handedness=[
            SimpleNamespace(
                classification=[
                    SimpleNamespace(label="Right", score=0.95)
                ]
            )
        ],
    )


def extract(results):
    return extract_hand_observations(
        results,
        frame=7,
        width=1000,
        height=500,
    )


def test_all_eight_finger_landmarks_extracted():
    observations = extract(make_results())
    assert len(observations) == 1

    points = observations[0]["landmarks"]

    for name in FINGER_INDICES:
        assert name in points


def test_finger_coordinates_use_image_pixels():
    points = extract(make_results())[0]["landmarks"]

    for name, index in FINGER_INDICES.items():
        assert abs(
            points[name]["x"] - (0.1 + index * 0.01) * 1000
        ) < 1e-8
        assert abs(
            points[name]["y"] - (0.2 + index * 0.01) * 500
        ) < 1e-8


def test_index_tip_uses_mediapipe_landmark_eight():
    points = extract(make_results())[0]["landmarks"]
    assert points["index_tip"]["x"] == 180.0


def test_middle_tip_uses_mediapipe_landmark_twelve():
    points = extract(make_results())[0]["landmarks"]
    assert abs(points["middle_tip"]["x"] - 220.0) < 1e-8


def test_nonfinite_index_tip_rejects_incomplete_hand():
    assert extract(make_results(bad_index=8)) == []


def test_nonfinite_middle_tip_rejects_incomplete_hand():
    assert extract(make_results(bad_index=12)) == []


def test_existing_thumb_landmarks_remain_available():
    points = extract(make_results())[0]["landmarks"]

    for name in (
        "wrist",
        "thumb_cmc",
        "thumb_mcp",
        "thumb_ip",
        "thumb_tip",
    ):
        assert name in points


def test_handedness_remains_unassigned_until_pose_match():
    observation = extract(make_results())[0]

    assert observation["handedness"] == "unknown"
    assert observation["model_handedness"] == "Right"
    assert observation["coordinate_system"] == "2d_image_pixels"