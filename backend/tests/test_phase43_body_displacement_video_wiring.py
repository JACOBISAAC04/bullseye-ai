"""Live metrics must persist both descriptive body movement intervals."""

import ast
from pathlib import Path


VIDEO = Path(__file__).resolve().parents[1] / "app/api/video.py"


def _tree():
    return ast.parse(VIDEO.read_text(encoding="utf-8"))


def _merge_keys():
    keys = set()

    for node in ast.walk(_tree()):
        if not isinstance(node, ast.For):
            continue

        if not isinstance(node.target, ast.Name):
            continue

        if node.target.id != "key":
            continue

        if not isinstance(node.iter, (ast.Tuple, ast.List)):
            continue

        values = [
            element.value
            for element in node.iter.elts
            if isinstance(element, ast.Constant)
            and isinstance(element.value, str)
        ]

        if "mechanics" in values and "trajectory_2d" in values:
            keys.update(values)

    return keys


def test_setup_to_release_movement_is_persisted():
    assert "setup_to_release_body_2d" in _merge_keys()


def test_release_to_end_movement_is_persisted():
    assert "release_to_end_body_2d" in _merge_keys()


def test_existing_evidence_fields_remain_persisted():
    keys = _merge_keys()

    assert {
        "mechanics",
        "trajectory_2d",
        "follow_through_2d",
        "support_thumb_evidence",
        "shooting_finger_evidence",
        "support_arm_evidence",
        "support_hand_ball_evidence",
    }.issubset(keys)


def test_live_report_is_still_called():
    names = {
        node.func.id
        for node in ast.walk(_tree())
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
    }

    assert "analyze_shots_with_follow_through" in names


def test_metrics_are_still_atomically_replaced():
    calls = [
        node
        for node in ast.walk(_tree())
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "replace"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "os"
    ]

    assert calls


def test_no_jump_or_landing_metric_promotion():
    source = VIDEO.read_text(encoding="utf-8")

    assert 'set_metric(item["mechanics"], "vertical_jump"' not in source
    assert 'set_metric(item["mechanics"], "landing_balance"' not in source