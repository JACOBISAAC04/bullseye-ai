"""Regression tests for explicit BallAnalyzer runtime selection."""

from unittest.mock import patch

import pytest

from app.analysis.ball_analyzer import BallAnalyzer


def test_default_runtime_uses_production_pytorch_model():
    with patch("app.analysis.ball_analyzer.YOLO") as fake_yolo:
        analyzer = BallAnalyzer(imgsz=640)

    fake_yolo.assert_called_once_with(
        "app/models/ball_detector/ball.pt"
    )
    assert analyzer.runtime == "pytorch"
    assert analyzer.inference_device is None
    assert analyzer.imgsz == 640


def _fake_export(tmp_path, dynamic=True):
    directory = tmp_path / "ball_openvino_model"
    directory.mkdir()
    (directory / "ball.xml").write_text("<xml/>")
    (directory / "ball.bin").write_bytes(b"0")
    (directory / "metadata.yaml").write_text(
        "args:\n  dynamic: " + ("true" if dynamic else "false") + "\n"
    )
    return directory


def _build(runtime, export_dir, devices):
    with patch("app.analysis.ball_analyzer.YOLO") as fake_yolo, patch(
        "app.analysis.ball_analyzer._openvino_devices", return_value=devices
    ):
        analyzer = BallAnalyzer(
            imgsz=640, runtime=runtime, openvino_model_dir=export_dir
        )
    return analyzer, fake_yolo


def test_explicit_openvino_cpu_uses_tracked_model_folder(tmp_path):
    export_dir = _fake_export(tmp_path)
    analyzer, fake_yolo = _build("openvino_cpu", export_dir, ["CPU", "GPU"])

    fake_yolo.assert_called_once_with(str(export_dir))
    assert analyzer.runtime == "openvino_cpu"
    assert analyzer.requested_runtime == "openvino_cpu"
    assert analyzer.inference_device == "intel:cpu"


def test_default_export_location_is_under_app_models():
    from app.analysis import ball_analyzer

    assert ball_analyzer.OPENVINO_MODEL_DIR == (
        "app/models/ball_detector/ball_openvino_model"
    )


def test_openvino_gpu_uses_gpu_when_available(tmp_path):
    export_dir = _fake_export(tmp_path)
    analyzer, _ = _build("openvino_gpu", export_dir, ["CPU", "GPU"])

    assert analyzer.runtime == "openvino_gpu"
    assert analyzer.inference_device == "intel:gpu"


def test_openvino_gpu_falls_back_to_cpu_without_gpu(tmp_path):
    export_dir = _fake_export(tmp_path)
    analyzer, fake_yolo = _build("openvino_gpu", export_dir, ["CPU"])

    fake_yolo.assert_called_once_with(str(export_dir))
    assert analyzer.requested_runtime == "openvino_gpu"
    assert analyzer.runtime == "openvino_cpu"
    assert analyzer.inference_device == "intel:cpu"


def test_missing_openvino_falls_back_to_same_pytorch_weights(tmp_path):
    export_dir = _fake_export(tmp_path)
    analyzer, fake_yolo = _build("openvino_gpu", export_dir, None)

    fake_yolo.assert_called_once_with("app/models/ball_detector/ball.pt")
    assert analyzer.runtime == "pytorch"
    assert analyzer.inference_device is None


def test_missing_export_falls_back_to_pytorch(tmp_path):
    analyzer, fake_yolo = _build(
        "openvino_gpu", tmp_path / "ball_openvino_model", ["CPU", "GPU"]
    )

    fake_yolo.assert_called_once_with("app/models/ball_detector/ball.pt")
    assert analyzer.runtime == "pytorch"


def test_static_export_is_not_used(tmp_path):
    export_dir = _fake_export(tmp_path, dynamic=False)
    analyzer, fake_yolo = _build("openvino_gpu", export_dir, ["CPU", "GPU"])

    fake_yolo.assert_called_once_with("app/models/ball_detector/ball.pt")
    assert analyzer.runtime == "pytorch"


def test_unknown_runtime_is_rejected_before_loading_model():
    with patch("app.analysis.ball_analyzer.YOLO") as fake_yolo:
        with pytest.raises(ValueError, match="Unsupported"):
            BallAnalyzer(runtime="tensorrt_gpu")

    fake_yolo.assert_not_called()

def test_default_prediction_does_not_override_device(tmp_path):
    from unittest.mock import MagicMock
    import cv2
    import numpy as np

    video = tmp_path / "one_frame.avi"
    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (64, 64),
    )

    assert writer.isOpened()
    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    with patch("app.analysis.ball_analyzer.YOLO") as fake_yolo:
        fake_yolo.return_value.return_value = [
            MagicMock(boxes=None)
        ]
        analyzer = BallAnalyzer()
        result = analyzer.analyze_video(str(video))

    assert result["total_frames"] == 1
    assert result["runtime"] == {"requested": "pytorch", "effective": "pytorch", "device": None}
    kwargs = fake_yolo.return_value.call_args.kwargs
    assert "device" not in kwargs
    assert kwargs["conf"] == 0.25
    assert kwargs["classes"] == [0]
    assert kwargs["max_det"] == 1


def test_openvino_prediction_explicitly_requests_cpu(tmp_path):
    from unittest.mock import MagicMock
    import cv2
    import numpy as np

    video = tmp_path / "one_frame.avi"
    writer = cv2.VideoWriter(
        str(video),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (64, 64),
    )

    assert writer.isOpened()
    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    export_dir = _fake_export(tmp_path)
    with patch("app.analysis.ball_analyzer.YOLO") as fake_yolo, patch(
        "app.analysis.ball_analyzer._openvino_devices", return_value=["CPU"]
    ):
        fake_yolo.return_value.return_value = [
            MagicMock(boxes=None)
        ]
        analyzer = BallAnalyzer(
            runtime="openvino_cpu", openvino_model_dir=export_dir
        )
        result = analyzer.analyze_video(str(video))

    assert result["total_frames"] == 1
    assert result["runtime"] == {"requested": "openvino_cpu", "effective": "openvino_cpu", "device": "intel:cpu"}
    kwargs = fake_yolo.return_value.call_args.kwargs
    assert kwargs["device"] == "intel:cpu"
    assert kwargs["conf"] == 0.25
    assert kwargs["classes"] == [0]
    assert kwargs["max_det"] == 1


def test_runtime_reports_gpu_to_cpu_fallback(tmp_path):
    from unittest.mock import MagicMock
    import cv2
    import numpy as np

    video = tmp_path / "one_frame.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 64))
    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    export_dir = _fake_export(tmp_path)
    with patch("app.analysis.ball_analyzer.YOLO") as fake_yolo, patch(
        "app.analysis.ball_analyzer._openvino_devices", return_value=["CPU"]
    ):
        fake_yolo.return_value.return_value = [MagicMock(boxes=None)]
        result = BallAnalyzer(runtime="openvino_gpu", openvino_model_dir=export_dir).analyze_video(str(video))
    assert result["runtime"] == {"requested": "openvino_gpu", "effective": "openvino_cpu", "device": "intel:cpu"}
