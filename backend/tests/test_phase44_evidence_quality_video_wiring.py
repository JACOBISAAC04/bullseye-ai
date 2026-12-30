"""Phase 44: per-shot evidence-quality persistence contract."""

import ast
from pathlib import Path


VIDEO_PATH = (
    Path(__file__).resolve().parents[1]
    / "app/api/video.py"
)


def _tree():
    return ast.parse(VIDEO_PATH.read_text(encoding="utf-8"))


def _merge_loop():
    for node in ast.walk(_tree()):
        if not isinstance(node, ast.For):
            continue

        if not isinstance(node.target, ast.Name):
            continue

        if node.target.id != "key":
            continue

        if not isinstance(node.iter, (ast.Tuple, ast.List)):
            continue

        keys = [
            item.value
            for item in node.iter.elts
            if isinstance(item, ast.Constant)
            and isinstance(item.value, str)
        ]

        if {
            "mechanics",
            "trajectory_2d",
            "follow_through_2d",
        } <= set(keys):
            return node, keys

    raise AssertionError("Live evidence merge loop not found")


def test_evidence_quality_is_persisted_per_shot():
    _, keys = _merge_loop()
    assert "evidence_quality" in keys


def test_existing_evidence_fields_remain_persisted():
    _, keys = _merge_loop()

    assert {
        "mechanics",
        "trajectory_2d",
        "follow_through_2d",
        "support_thumb_evidence",
        "shooting_finger_evidence",
        "support_arm_evidence",
        "support_hand_ball_evidence",
        "setup_to_release_body_2d",
        "release_to_end_body_2d",
    } <= set(keys)


def test_shot_identity_mismatch_raises_before_merge():
    tree = _tree()
    merge_loop, _ = _merge_loop()

    checks = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue

        comparison = ast.unparse(node.test)

        if (
            "original.get('shot_number')" in comparison
            and "evidence.get('shot_number')" in comparison
            and any(
                isinstance(child, ast.Raise)
                and isinstance(child.exc, ast.Call)
                and isinstance(child.exc.func, ast.Name)
                and child.exc.func.id == "RuntimeError"
                for child in ast.walk(node)
            )
        ):
            checks.append(node)

    assert checks, "Missing RuntimeError on shot identity mismatch"
    assert any(check.lineno < merge_loop.lineno for check in checks)


def test_metrics_are_written_atomically():
    source = VIDEO_PATH.read_text(encoding="utf-8")

    assert "NamedTemporaryFile" in source
    assert "os.replace(temporary_metrics,metrics_path)" in (
        source.replace(" ", "").replace("\n", "")
    )