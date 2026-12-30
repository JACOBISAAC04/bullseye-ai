"""Declared shooting hand (2026-12-16)."""

import ast
from pathlib import Path

import pytest

from app.analysis.shooting_hand import apply_declared_hand, validate_shooting_hand


def shots():
    return [{"shot_number": 1, "arm": "left"}, {"shot_number": 2, "arm": "right"}]


def test_declared_hand_overrides_every_shot_and_keeps_detected_arms():
    data = shots()
    report = apply_declared_hand(data, "right")
    assert [s["arm"] for s in data] == ["right", "right"]
    assert report["value"] == "right"
    assert report["source"] == "declared"
    assert report["auto_detected_arms"] == [
        {"shot_number": 1, "arm": "left"}, {"shot_number": 2, "arm": "right"}]
    assert report["overridden_shots"] == 1
    assert report["schema_version"] == "1.0" and report["limitations"]


def test_no_declared_hand_keeps_auto_detection():
    data = shots()
    report = apply_declared_hand(data, None)
    assert [s["arm"] for s in data] == ["left", "right"]
    assert report["source"] == "auto_detected_per_shot"
    assert report["value"] is None and report["overridden_shots"] == 0


def test_no_shots_is_fine():
    assert apply_declared_hand([], "left")["auto_detected_arms"] == []


@pytest.mark.parametrize("bad", ["both", "Right", "", 0, True, ["right"]])
def test_invalid_hand_raises(bad):
    with pytest.raises(ValueError):
        validate_shooting_hand(bad)
    with pytest.raises(ValueError):
        apply_declared_hand(shots(), bad)


def test_invalid_shots_raise():
    with pytest.raises(ValueError):
        apply_declared_hand(None, "right")
    with pytest.raises(ValueError):
        apply_declared_hand(["x"], "right")


def test_pipeline_applies_hand_after_detection_and_before_metrics():
    source = (Path(__file__).resolve().parents[1] / "app" / "api" / "video.py").read_text(encoding="utf-8")
    run = next(n for n in ast.parse(source).body
               if isinstance(n, ast.FunctionDef) and n.name == "run_full_analysis")
    assert "shooting_hand" in [a.arg for a in run.args.args]
    calls = {}
    for node in ast.walk(run):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name in ("apply_declared_hand", "analyze", "detect", "validate_shooting_hand",
                        "build_ball_observation_report"):
                calls.setdefault(name, []).append(node.lineno)
    assert calls["validate_shooting_hand"][0] < calls["detect"][0]   # fail fast
    assert calls["detect"][0] < calls["apply_declared_hand"][0]      # ShotTracker().detect first
    metrics_line = min(line for line in calls["analyze"] if line > calls["apply_declared_hand"][0])
    assert calls["apply_declared_hand"][0] < metrics_line            # then ShootingMetrics().analyze
    # B17: the ball-observation report (Phase 5 input) must see the declared arm.
    assert calls["apply_declared_hand"][0] < calls["build_ball_observation_report"][0]
    assert '"shooting_hand"' in source
