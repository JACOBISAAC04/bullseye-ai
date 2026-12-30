"""Phase 40: static contract for live hand evidence wiring.

This verifies that the existing live pipeline invokes bounded hand
detection, passes observations to the report, and persists the result.
Runtime behavior is separately tested by report and detector tests.
"""

import ast
from pathlib import Path


VIDEO = (
    Path(__file__).resolve().parents[1]
    / "app"
    / "api"
    / "video.py"
)


def source():
    return VIDEO.read_text(encoding="utf-8")


def function_source():
    # The Phase 30 block lives in _apply_phase30_mechanics, which
    # run_full_analysis calls inside a non-fatal guard (B12).
    tree = ast.parse(source())
    segments = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in ("run_full_analysis", "_apply_phase30_mechanics")
        ):
            segments[node.name] = ast.get_source_segment(source(), node)
    if len(segments) != 2:
        raise AssertionError("run_full_analysis or Phase 30 helper not found")
    assert "_apply_phase30_mechanics(" in segments["run_full_analysis"]
    return "\n".join(segments.values())


def test_live_pipeline_imports_release_window_detector():
    text = function_source()
    assert "observe_release_window_hands" in text


def test_live_pipeline_calls_detector_with_video_path():
    text = function_source()
    assert "observe_release_window_hands(" in text
    assert "str(video_path)" in text


def test_live_pipeline_uses_shot_release_windows():
    text = function_source()
    assert "shots=shot_result[\"shots\"]" in text


def test_live_pipeline_uses_pose_frames_for_identity():
    text = function_source()
    assert "pose_frames=pose_result[\"frames\"]" in text


def test_live_report_receives_hand_observations():
    text = function_source()
    assert "hand_observations=hand_observations" in text


def test_live_metrics_persist_thumb_evidence():
    text = function_source()
    assert '"support_thumb_evidence"' in text
    assert 'merged[key] = evidence[key]' in text


def test_live_metrics_preserve_original_shot():
    text = function_source()
    assert "merged = dict(original)" in text


def test_live_pipeline_keeps_existing_mechanics():
    text = function_source()
    assert '"mechanics"' in text
    assert '"trajectory_2d"' in text
    assert '"follow_through_2d"' in text