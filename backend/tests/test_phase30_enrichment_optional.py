"""B12: the Phase 30 mechanics enrichment must not fail a completed analysis."""

import ast
import json
from pathlib import Path

import pytest

from app.analysis import release_window_hands, single_video_follow_through_report
from app.api import video as video_api

SOURCE = Path(__file__).resolve().parents[1] / "app" / "api" / "video.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))


def _function(name):
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(name + " not found")


def test_run_full_analysis_guards_phase30_call():
    run = _function("run_full_analysis")
    guarded = []
    for node in ast.walk(run):
        if not isinstance(node, ast.Try):
            continue
        calls = [
            item for statement in node.body for item in ast.walk(statement)
            if isinstance(item, ast.Call)
            and isinstance(item.func, ast.Name)
            and item.func.id == "_apply_phase30_mechanics"
        ]
        handler_strings = {
            item.value for handler in node.handlers for item in ast.walk(handler)
            if isinstance(item, ast.Constant) and isinstance(item.value, str)
        }
        if calls and "unavailable" in handler_strings:
            guarded.append(node)
    assert len(guarded) == 1


def test_response_reports_phase30_status():
    strings = {
        node.value for node in ast.walk(_function("run_full_analysis"))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "phase30_mechanics_status" in strings


def _write_metrics(tmp_path, shots):
    metrics_path = tmp_path / "shooting_metrics.json"
    metrics_path.write_text(json.dumps({"shots": shots}), encoding="utf-8")
    return metrics_path


def _patch(monkeypatch, report_shots):
    monkeypatch.setattr(
        release_window_hands, "observe_release_window_hands",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        single_video_follow_through_report, "analyze_shots_with_follow_through",
        lambda **kwargs: {"shots": report_shots},
    )


def _apply(tmp_path, metrics_path, shot_count):
    video_api._apply_phase30_mechanics(
        tmp_path / "clip.mp4",
        "00000000-0000-4000-8000-000000000000",
        {"shots": [{"shot_number": n} for n in range(1, shot_count + 1)]},
        {"frames": []},
        [],
        [],
        metrics_path,
        tmp_path,
    )


def test_mismatch_raises_and_leaves_metrics_untouched(tmp_path, monkeypatch):
    metrics_path = _write_metrics(tmp_path, [{"shot_number": 1}])
    before = metrics_path.read_bytes()
    _patch(monkeypatch, [{"shot_number": 1}, {"shot_number": 2}])

    with pytest.raises(RuntimeError):
        _apply(tmp_path, metrics_path, shot_count=1)

    assert metrics_path.read_bytes() == before
    assert not list(tmp_path.glob(".phase30_metrics_*"))


def test_success_merges_evidence(tmp_path, monkeypatch):
    metrics_path = _write_metrics(tmp_path, [{"shot_number": 1, "arm": "right"}])
    _patch(monkeypatch, [{"shot_number": 1, "mechanics": {"state": "observed"}}])

    _apply(tmp_path, metrics_path, shot_count=1)

    merged = json.loads(metrics_path.read_text(encoding="utf-8"))["shots"][0]
    assert merged == {
        "shot_number": 1, "arm": "right", "mechanics": {"state": "observed"},
    }
