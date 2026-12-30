"""Phase 42 live support-arm evidence persistence contract."""

import ast
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "app" / "api" / "video.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))


def live_function():
    for node in ast.walk(TREE):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for call in ast.walk(node):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "analyze_shots_with_follow_through"
            ):
                return node
    raise AssertionError("Live shot report call not found")


def merge_keys():
    function = live_function()
    for node in ast.walk(function):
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
            return values
    raise AssertionError("Live evidence merge loop not found")


def test_support_arm_evidence_is_persisted():
    assert "support_arm_evidence" in merge_keys()


def test_existing_mechanics_are_preserved():
    assert "mechanics" in merge_keys()


def test_existing_trajectory_is_preserved():
    assert "trajectory_2d" in merge_keys()


def test_existing_follow_through_is_preserved():
    assert "follow_through_2d" in merge_keys()


def test_existing_support_thumb_is_preserved():
    assert "support_thumb_evidence" in merge_keys()


def test_existing_shooting_finger_evidence_is_preserved():
    assert "shooting_finger_evidence" in merge_keys()