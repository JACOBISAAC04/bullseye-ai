"""Phase 40: MediaPipe hand-landmark extraction contract."""

from types import SimpleNamespace

import pytest

from app.analysis.hand_landmark_extraction import extract_hand_observations


def lm(x, y):
    return SimpleNamespace(x=x, y=y, z=0.0)


def hand():
    return SimpleNamespace(
        landmark=[lm(i / 25, i / 30) for i in range(21)]
    )


def classification(label, score):
    return SimpleNamespace(label=label, score=score)


def results(*, label="Left", score=0.95):
    return SimpleNamespace(
        multi_hand_landmarks=[hand()],
        multi_handedness=[
            SimpleNamespace(
                classification=[classification(label, score)]
            )
        ],
    )


def test_no_hands_returns_empty_list():
    empty = SimpleNamespace(
        multi_hand_landmarks=None,
        multi_handedness=None,
    )

    assert extract_hand_observations(
        empty, frame=12, width=640, height=480
    ) == []


def test_extracts_thumb_and_wrist_pixels_without_fake_visibility():
    observed = extract_hand_observations(
        results(), frame=12, width=640, height=480
    )

    assert len(observed) == 1
    item = observed[0]

    assert item["frame"] == 12
    assert item["handedness"] == "unknown"
    assert item["model_handedness"] == "Left"
    assert item["model_handedness_score"] == pytest.approx(0.95)

    points = item["landmarks"]

    for name in (
        "wrist",
        "thumb_cmc",
        "thumb_mcp",
        "thumb_ip",
        "thumb_tip",
    ):
        assert name in points
        assert "x" in points[name]
        assert "y" in points[name]
        assert "visibility" not in points[name]

    assert points["thumb_tip"]["x"] == pytest.approx(
        4 / 25 * 640
    )


def test_low_handedness_confidence_remains_unknown():
    observed = extract_hand_observations(
        results(score=0.3),
        frame=12,
        width=640,
        height=480,
    )

    assert observed[0]["handedness"] == "unknown"


def test_invalid_frame_rejected():
    with pytest.raises(ValueError):
        extract_hand_observations(
            results(), frame=0, width=640, height=480
        )


def test_invalid_dimensions_rejected():
    with pytest.raises(ValueError):
        extract_hand_observations(
            results(), frame=12, width=0, height=480
        )


def test_mismatched_hand_and_label_counts_rejected():
    bad = SimpleNamespace(
        multi_hand_landmarks=[hand()],
        multi_handedness=[],
    )

    with pytest.raises(ValueError):
        extract_hand_observations(
            bad, frame=12, width=640, height=480
        )


def test_invalid_coordinates_are_not_reported():
    invalid = hand()
    invalid.landmark[4].x = float("nan")

    bad = SimpleNamespace(
        multi_hand_landmarks=[invalid],
        multi_handedness=[
            SimpleNamespace(
                classification=[classification("Left", 0.95)]
            )
        ],
    )

    assert extract_hand_observations(
        bad, frame=12, width=640, height=480
    ) == []