"""Tests for Phase 10 rim geometry."""

import math

import pytest

from app.analysis.rim_geometry import (
    RimGeometry,
    classify_ball_center,
    parse_rim_geometry,
)


def rim_box():
    return {
        "x": 100,
        "y": 200,
        "w": 40,
        "h": 10,
    }


def test_valid_rim_geometry():
    rim = parse_rim_geometry(rim_box())

    assert isinstance(rim, RimGeometry)
    assert rim.left == 100
    assert rim.right == 140
    assert rim.top == 200
    assert rim.bottom == 210
    assert rim.center_x == 120
    assert rim.center_y == 205
    assert rim.width == 40
    assert rim.height == 10


@pytest.mark.parametrize(
    "x,y,expected",
    [
        (120, 190, "above"),
        (120, 220, "below"),
        (120, 200, "level"),
        (90, 190, "outside"),
        (150, 220, "outside"),
        (100, 190, "above"),
        (140, 220, "below"),
    ],
)
def test_ball_center_classification(x, y, expected):
    rim = parse_rim_geometry(rim_box())

    assert classify_ball_center(x, y, rim) == expected


@pytest.mark.parametrize(
    "box",
    [
        None,
        [],
        {},
        {"x": 100, "y": 200, "w": 0, "h": 10},
        {"x": 100, "y": 200, "w": -1, "h": 10},
        {"x": 100, "y": 200, "w": 40, "h": -1},
        {"x": float("nan"), "y": 200, "w": 40, "h": 10},
        {"x": 100, "y": float("inf"), "w": 40, "h": 10},
        {"x": 100, "y": 200, "w": "invalid", "h": 10},
    ],
)
def test_invalid_rim_geometry_returns_none(box):
    assert parse_rim_geometry(box) is None


@pytest.mark.parametrize(
    "x,y",
    [
        (float("nan"), 200),
        (120, float("inf")),
        ("invalid", 200),
        (None, 200),
    ],
)
def test_invalid_ball_center_returns_none(x, y):
    rim = parse_rim_geometry(rim_box())

    assert classify_ball_center(x, y, rim) is None


def test_invalid_rim_object_returns_none():
    assert classify_ball_center(120, 190, None) is None


def test_geometry_overflow_returns_none():
    box = {
        "x": 1e308,
        "y": 200,
        "w": 1e308,
        "h": 10,
    }

    assert parse_rim_geometry(box) is None


def test_geometry_does_not_mutate_input():
    box = rim_box()
    original = dict(box)

    parse_rim_geometry(box)

    assert box == original


def test_image_coordinate_direction():
    rim = parse_rim_geometry(rim_box())

    assert classify_ball_center(120, 199, rim) == "above"
    assert classify_ball_center(120, 201, rim) == "below"
