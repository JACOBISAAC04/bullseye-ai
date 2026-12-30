"""Tests for tools/export_ball_openvino.py (no real export is run)."""

from pathlib import Path
from unittest.mock import patch

import pytest

from tools.export_ball_openvino import (
    EXPORT_SETTINGS,
    export_ball_openvino,
    main,
)


def _weights(tmp_path, size=2_000_000):
    path = tmp_path / "ball.pt"
    path.write_bytes(b"0" * size)
    return path


def test_settings_match_production_export():
    assert EXPORT_SETTINGS == {
        "format": "openvino",
        "dynamic": True,
        "imgsz": 640,
        "nms": False,
        "batch": 1,
    }


def test_rejects_missing_weights(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        export_ball_openvino(
            tmp_path / "missing.pt", tmp_path / "ball_openvino_model"
        )


def test_rejects_lfs_pointer(tmp_path):
    with pytest.raises(ValueError, match="LFS"):
        export_ball_openvino(
            _weights(tmp_path, size=130), tmp_path / "ball_openvino_model"
        )


def test_rejects_wrong_output_name(tmp_path):
    with pytest.raises(ValueError, match="ball_openvino_model"):
        export_ball_openvino(_weights(tmp_path), tmp_path / "other")


def test_refuses_to_overwrite_existing_export(tmp_path):
    output = tmp_path / "ball_openvino_model"
    output.mkdir()
    (output / "keep.txt").write_text("existing")

    with pytest.raises(FileExistsError):
        export_ball_openvino(_weights(tmp_path), output)
    assert (output / "keep.txt").read_text() == "existing"


def test_publishes_export_atomically(tmp_path):
    output = tmp_path / "models" / "ball_openvino_model"

    def fake_export(self_weights):
        class FakeModel:
            def export(self, **settings):
                assert settings == EXPORT_SETTINGS
                exported = Path(self_weights).parent / "ball_openvino_model"
                exported.mkdir()
                for name in ("ball.xml", "ball.bin", "metadata.yaml"):
                    (exported / name).write_text(name)
                return str(exported)

        return FakeModel()

    with patch("ultralytics.YOLO", side_effect=fake_export):
        result = export_ball_openvino(_weights(tmp_path), output)

    assert result == output
    assert sorted(p.name for p in output.iterdir()) == [
        "ball.bin", "ball.xml", "metadata.yaml",
    ]
    leftovers = [p for p in output.parent.iterdir() if p.name != output.name]
    assert leftovers == []


def test_incomplete_export_is_not_published(tmp_path):
    output = tmp_path / "models" / "ball_openvino_model"

    def fake_export(self_weights):
        class FakeModel:
            def export(self, **settings):
                exported = Path(self_weights).parent / "ball_openvino_model"
                exported.mkdir()
                (exported / "ball.xml").write_text("x")
                return str(exported)

        return FakeModel()

    with patch("ultralytics.YOLO", side_effect=fake_export):
        with pytest.raises(RuntimeError, match="incomplete"):
            export_ball_openvino(_weights(tmp_path), output)
    assert not output.exists()


def test_main_returns_error_code_on_existing_export(tmp_path):
    output = tmp_path / "ball_openvino_model"
    output.mkdir()
    assert main(["--weights", str(_weights(tmp_path)), "--output", str(output)]) == 1
