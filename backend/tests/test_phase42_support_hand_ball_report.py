"""Phase 42 support-hand-to-ball per-shot report contract."""

import ast
from pathlib import Path


REPORT = (
    Path(__file__).resolve().parents[1]
    / "app"
    / "analysis"
    / "single_video_follow_through_report.py"
)
TREE = ast.parse(REPORT.read_text(encoding="utf-8"))


def report_function():
    for node in ast.walk(TREE):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "analyze_shots_with_follow_through":
                return node
    raise AssertionError("Shot report function missing")


def proximity_calls():
    return [
        node
        for node in ast.walk(report_function())
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "analyze_support_hand_ball_proximity"
    ]


def test_proximity_analyzer_imported():
    imported = [
        alias.name
        for node in TREE.body
        if isinstance(node, ast.ImportFrom)
        and node.module == "app.analysis.support_hand_ball_proximity"
        for alias in node.names
    ]
    assert "analyze_support_hand_ball_proximity" in imported


def test_report_calls_proximity_analyzer():
    assert len(proximity_calls()) == 1


def test_report_passes_hand_observations():
    call = proximity_calls()[0]
    assert isinstance(call.args[0], ast.Name)
    assert call.args[0].id == "hand_observations"


def test_report_passes_ball_frames():
    call = proximity_calls()[0]
    assert isinstance(call.args[1], ast.Name)
    assert call.args[1].id == "ball_frames"


def test_report_uses_shot_release_frame():
    call = proximity_calls()[0]
    kwargs = {kw.arg: kw.value for kw in call.keywords}
    assert "release_frame" in kwargs
    release = kwargs["release_frame"]
    assert isinstance(release, ast.Subscript)
    assert isinstance(release.value, ast.Name)
    assert release.value.id == "shot"
    assert isinstance(release.slice, ast.Constant)
    assert release.slice.value == "release_frame"


def test_report_uses_physical_shooting_arm():
    call = proximity_calls()[0]
    kwargs = {kw.arg: kw.value for kw in call.keywords}
    assert isinstance(kwargs["shooting_hand"], ast.Name)
    assert kwargs["shooting_hand"].id == "arm"


def test_proximity_evidence_attached_per_shot():
    assignments = [
        node
        for node in ast.walk(report_function())
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "item"
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == "support_hand_ball_evidence"
            for target in node.targets
        )
    ]
    assert len(assignments) == 1


def test_existing_support_arm_evidence_retained():
    source = REPORT.read_text(encoding="utf-8")
    assert 'item["support_arm_evidence"]' in source


def test_existing_finger_evidence_retained():
    source = REPORT.read_text(encoding="utf-8")
    assert 'item["shooting_finger_evidence"]' in source


def test_existing_thumb_evidence_retained():
    source = REPORT.read_text(encoding="utf-8")
    assert 'item["support_thumb_evidence"]' in source