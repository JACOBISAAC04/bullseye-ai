"""Phase 44 evidence-quality report integration contract."""

import ast
from pathlib import Path


REPORT_PATH = (
    Path(__file__).resolve().parents[1]
    / "app/analysis/single_video_follow_through_report.py"
)


def _tree():
    return ast.parse(REPORT_PATH.read_text(encoding="utf-8"))


def _function():
    matches = [
        node
        for node in _tree().body
        if isinstance(node, ast.FunctionDef)
        and node.name == "analyze_shots_with_follow_through"
    ]
    assert len(matches) == 1
    return matches[0]


def _item_assignments():
    result = {}

    for node in ast.walk(_function()):
        if not isinstance(node, ast.Assign):
            continue

        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == "item"
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)
            ):
                result[target.slice.value] = node.value

    return result


def test_imports_evidence_quality_summarizer():
    imports = [
        node
        for node in _tree().body
        if isinstance(node, ast.ImportFrom)
        and node.module == "app.analysis.shot_evidence_quality"
    ]

    assert len(imports) == 1
    assert any(
        alias.name == "summarize_shot_evidence"
        for alias in imports[0].names
    )


def test_each_shot_receives_evidence_quality_summary():
    assignments = _item_assignments()

    assert "evidence_quality" in assignments

    call = assignments["evidence_quality"]
    assert isinstance(call, ast.Call)
    assert isinstance(call.func, ast.Name)
    assert call.func.id == "summarize_shot_evidence"
    assert len(call.args) == 1
    assert isinstance(call.args[0], ast.Name)
    assert call.args[0].id == "item"


def test_existing_movement_evidence_preserved():
    assignments = _item_assignments()

    assert "setup_to_release_body_2d" in assignments
    assert "release_to_end_body_2d" in assignments


def test_existing_hand_evidence_preserved():
    assignments = _item_assignments()

    assert "support_thumb_evidence" in assignments
    assert "shooting_finger_evidence" in assignments
    assert "support_arm_evidence" in assignments
    assert "support_hand_ball_evidence" in assignments


def test_outcome_is_not_inferred_from_evidence_quality():
    function = _function()
    source = ast.unparse(function)

    assert 'item["shot_outcome"]' not in source
    assert "outcome_probability" not in source
    assert "confidence_percent" not in source