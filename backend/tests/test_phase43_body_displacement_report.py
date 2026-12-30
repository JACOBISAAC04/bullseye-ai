"""Per-shot integration contract for descriptive 2D body movement."""

import ast
from pathlib import Path


REPORT = Path(__file__).resolve().parents[1] / (
    "app/analysis/single_video_follow_through_report.py"
)


def _tree():
    return ast.parse(REPORT.read_text(encoding="utf-8"))


def _report_function():
    for node in _tree().body:
        if isinstance(node, ast.FunctionDef):
            if node.name == "analyze_shots_with_follow_through":
                return node
    raise AssertionError("Live per-shot report function missing")


def _assigned_fields():
    fields = set()
    for node in ast.walk(_report_function()):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "item"
                    and isinstance(target.slice, ast.Constant)
                    and isinstance(target.slice.value, str)
                ):
                    fields.add(target.slice.value)
    return fields


def test_report_imports_body_displacement_analyzer():
    imports = [
        node for node in _tree().body
        if isinstance(node, ast.ImportFrom)
    ]
    assert any(
        node.module == "app.analysis.body_displacement_2d"
        and any(
            alias.name == "analyze_body_displacement_2d"
            for alias in node.names
        )
        for node in imports
    )


def test_report_persists_setup_to_release_evidence():
    assert "setup_to_release_body_2d" in _assigned_fields()


def test_report_persists_release_to_end_evidence():
    assert "release_to_end_body_2d" in _assigned_fields()


def test_report_uses_setup_release_end_frame_boundaries():
    function = _report_function()
    calls = [
        node for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "analyze_body_displacement_2d"
    ]
    assert len(calls) == 2

    boundary_pairs = set()
    for call in calls:
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        assert "start_frame" in kwargs
        assert "end_frame" in kwargs
        boundary_pairs.add((
            ast.unparse(kwargs["start_frame"]),
            ast.unparse(kwargs["end_frame"]),
        ))

    expected_pairs = {
        (
            ast.unparse(ast.parse('shot["start_frame"]', mode="eval").body),
            ast.unparse(ast.parse('shot["release_frame"]', mode="eval").body),
        ),
        (
            ast.unparse(ast.parse('shot["release_frame"]', mode="eval").body),
            ast.unparse(ast.parse('shot["end_frame"]', mode="eval").body),
        ),
    }
    assert boundary_pairs == expected_pairs


def test_report_does_not_promote_movement_to_jump_verdict():
    source = REPORT.read_text(encoding="utf-8")
    assert 'set_metric(item["mechanics"], "vertical_jump"' not in source
    assert 'set_metric(item["mechanics"], "landing_balance"' not in source


def test_report_retains_existing_hand_evidence():
    fields = _assigned_fields()
    assert "support_arm_evidence" in fields
    assert "support_hand_ball_evidence" in fields
    assert "shooting_finger_evidence" in fields