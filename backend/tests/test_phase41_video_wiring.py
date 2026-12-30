"""Phase 41 live video wiring contract for shooting-finger evidence."""

import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "app" / "api" / "video.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))


def phase30_function():
    for node in ast.walk(TREE):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            calls = [
                item
                for item in ast.walk(node)
                if isinstance(item, ast.Call)
                and isinstance(item.func, ast.Name)
                and item.func.id == "analyze_shots_with_follow_through"
            ]
            if calls:
                return node, calls[0]
    raise AssertionError("Live report call not found")


def test_live_report_receives_rim_frames():
    _, call = phase30_function()
    keywords = {item.arg: item.value for item in call.keywords}
    assert "rim_frames" in keywords
    assert isinstance(keywords["rim_frames"], ast.Name)
    assert keywords["rim_frames"].id == "rim_frames"


def test_live_report_still_receives_hand_observations():
    _, call = phase30_function()
    keywords = {item.arg: item.value for item in call.keywords}
    assert "hand_observations" in keywords
    assert isinstance(keywords["hand_observations"], ast.Name)
    assert keywords["hand_observations"].id == "hand_observations"


def test_metrics_merge_includes_finger_evidence():
    function, _ = phase30_function()
    keys = {
        value.value
        for node in ast.walk(function)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        for value in [node]
    }
    assert "shooting_finger_evidence" in keys


def test_existing_support_thumb_evidence_preserved():
    function, _ = phase30_function()
    strings = {
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
    }
    assert "support_thumb_evidence" in strings


def test_existing_follow_through_evidence_preserved():
    function, _ = phase30_function()
    strings = {
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
    }
    assert "follow_through_2d" in strings


def test_existing_mechanics_evidence_preserved():
    function, _ = phase30_function()
    strings = {
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
    }
    assert "mechanics" in strings