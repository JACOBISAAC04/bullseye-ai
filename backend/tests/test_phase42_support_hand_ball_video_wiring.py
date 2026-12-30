"""Phase 42 support-hand-to-ball live persistence contract."""

import ast
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "app" / "api" / "video.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))


def live_function():
    for node in ast.walk(TREE):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        if any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "analyze_shots_with_follow_through"
            for call in ast.walk(node)
        ):
            return node

    raise AssertionError("Live report call not found")


def merge_keys():
    function = live_function()

    for node in ast.walk(function):
        if not isinstance(node, ast.For):
            continue

        if not isinstance(node.target, ast.Name) or node.target.id != "key":
            continue

        if not isinstance(node.iter, (ast.Tuple, ast.List)):
            continue

        keys = [
            element.value
            for element in node.iter.elts
            if isinstance(element, ast.Constant)
            and isinstance(element.value, str)
        ]

        if "mechanics" in keys and "trajectory_2d" in keys:
            return keys

    raise AssertionError("Live metrics evidence merge not found")


def test_support_hand_ball_evidence_persisted():
    assert "support_hand_ball_evidence" in merge_keys()


def test_mechanics_preserved():
    assert "mechanics" in merge_keys()


def test_follow_through_preserved():
    assert "follow_through_2d" in merge_keys()


def test_thumb_evidence_preserved():
    assert "support_thumb_evidence" in merge_keys()


def test_finger_evidence_preserved():
    assert "shooting_finger_evidence" in merge_keys()


def test_support_arm_evidence_preserved():
    assert "support_arm_evidence" in merge_keys()