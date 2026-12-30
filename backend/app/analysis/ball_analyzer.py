import logging
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

logger = logging.getLogger(__name__)

PYTORCH_MODEL_PATH = "app/models/ball_detector/ball.pt"
# Regenerate with: python -m tools.export_ball_openvino (see README §20).
OPENVINO_MODEL_DIR = "app/models/ball_detector/ball_openvino_model"
OPENVINO_REQUIRED_FILES = ("ball.xml", "ball.bin", "metadata.yaml")
SUPPORTED_RUNTIMES = ("pytorch", "openvino_cpu", "openvino_gpu")


def _openvino_devices():
    """Return OpenVINO device names, or None when OpenVINO is unavailable."""
    try:
        import openvino
    except ImportError:
        return None
    try:
        return list(openvino.Core().available_devices)
    except Exception:  # driver/runtime errors must not fail analysis
        logger.exception("Could not query OpenVINO devices")
        return None


def _openvino_export_problem(model_dir):
    """Return why the export at model_dir is unusable, or None if usable."""
    directory = Path(model_dir)
    missing = [
        name for name in OPENVINO_REQUIRED_FILES
        if not (directory / name).is_file()
    ]
    if missing:
        return "missing " + ", ".join(missing)
    try:
        metadata = yaml.safe_load(
            (directory / "metadata.yaml").read_text(encoding="utf-8")
        )
    except (OSError, yaml.YAMLError):
        return "unreadable metadata.yaml"
    args = metadata.get("args") if isinstance(metadata, dict) else None
    # Production uses a dynamic-shape export; a static export changes
    # letterboxing and therefore detections.
    if not isinstance(args, dict) or args.get("dynamic") is not True:
        return "not a dynamic-shape export"
    return None


class BallAnalyzer:

    def __init__(
        self,
        imgsz=640,
        runtime="pytorch",
        openvino_model_dir=OPENVINO_MODEL_DIR,
    ):
        if runtime not in SUPPORTED_RUNTIMES:
            raise ValueError(
                "Unsupported ball detector runtime: "
                f"{runtime!r}"
            )
        self.requested_runtime = runtime
        runtime, model_path, device = self._resolve_runtime(
            runtime, openvino_model_dir
        )

        self.model = YOLO(model_path)
        self.model_path = model_path
        self.inference_device = device
        self.ball_class = 0
        self.imgsz = imgsz
        self.runtime = runtime

    @staticmethod
    def _resolve_runtime(runtime, openvino_model_dir):
        """Pick the effective runtime, falling back to the same ball.pt weights.

        The OpenVINO export is generated from ball.pt, so a fallback changes
        only the inference engine, never the model.
        """
        if runtime == "pytorch":
            return "pytorch", PYTORCH_MODEL_PATH, None

        devices = _openvino_devices()
        if devices is None:
            logger.warning(
                "OpenVINO unavailable; ball detector falls back to PyTorch"
            )
            return "pytorch", PYTORCH_MODEL_PATH, None

        problem = _openvino_export_problem(openvino_model_dir)
        if problem is not None:
            logger.warning(
                "OpenVINO ball export at %s unusable (%s); falling back to "
                "PyTorch. Regenerate it with: python -m tools.export_ball_openvino",
                openvino_model_dir,
                problem,
            )
            return "pytorch", PYTORCH_MODEL_PATH, None

        if runtime == "openvino_gpu":
            if "GPU" in devices:
                return "openvino_gpu", str(openvino_model_dir), "intel:gpu"
            logger.warning(
                "No OpenVINO GPU device; ball detector uses intel:cpu"
            )
        return "openvino_cpu", str(openvino_model_dir), "intel:cpu"

    def analyze_video(self, video_path, progress_callback=None, enable_crop_recovery=False, enable_hybrid_fallback=False):
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Could not open video")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 30

        frames = []

        roi_recovery = None

        if enable_crop_recovery:
            from app.analysis.ball_roi_recovery import CropBallRecovery
            roi_recovery = CropBallRecovery()
        hybrid = None
        if enable_hybrid_fallback:
            from app.analysis.ball_hybrid_fallback import HybridBallFallback
            hybrid = HybridBallFallback()

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        while True:
            success, frame = cap.read()

            if not success:
                break

            predict_kwargs = {
                "imgsz": self.imgsz,
                "conf": 0.25,
                "classes": [self.ball_class],
                "max_det": 1,
                "verbose": False,
            }

            if self.inference_device is not None:
                predict_kwargs["device"] = self.inference_device

            results = self.model(frame, **predict_kwargs)

            best_ball = None

            for result in results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    confidence = float(
                        box.conf[0].item()
                    )

                    x1, y1, x2, y2 = (
                        box.xyxy[0].tolist()
                    )

                    best_ball = {
                        "x": (x1 + x2) / 2,
                        "y": (y1 + y2) / 2,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "confidence": confidence
                    }

            recovered_ball = None
            hybrid_ball = None
            frame_number = len(frames) + 1

            if best_ball is not None:
                if roi_recovery is not None:
                    roi_recovery.observe_direct(frame_number, best_ball)
                if hybrid is not None:
                    hybrid.observe_direct(frame_number, best_ball)
            else:
                # Separate visualization candidate; never replace best_ball.
                if hybrid is not None:
                    hybrid_ball = hybrid.try_recover(frame, frame_number)
                if roi_recovery is not None and hybrid_ball is None:
                    recovered_ball = roi_recovery.try_recover(
                        self, frame, frame_number
                    )

            frames.append({
                "frame": len(frames) + 1,
                "time": len(frames) / fps,
                "ball_detected": best_ball is not None,
                "ball": best_ball
            })

            if roi_recovery is not None:
                frames[-1]["crop_recovery"] = recovered_ball
            if hybrid is not None:
                frames[-1]["hybrid_recovery"] = hybrid_ball

            if (
                progress_callback is not None
                and total_frames > 0
                and len(frames) <= total_frames
            ):
                progress_callback(len(frames), total_frames)

        cap.release()

        # Optional post-pass: keep direct detections unchanged.
        if roi_recovery is not None:
            from app.analysis.ball_recovery_validation import (
                validate_crop_recoveries,
            )

            validation = validate_crop_recoveries(
                frames,
                max_speed=roi_recovery.max_speed,
            )

            print(
                "CROP RECOVERY VALIDATION:",
                validation,
                flush=True,
            )

        if hybrid is not None:
            from app.analysis.ball_hybrid_fallback import validate_hybrid_sequences
            hybrid_report = validate_hybrid_sequences(frames)
            print('HYBRID VISUAL CANDIDATES:', hybrid_report, flush=True)

        detected = sum(
            frame["ball_detected"]
            for frame in frames
        )

        return {
            "fps": fps,
            "total_frames": len(frames),
            "ball_detected_frames": detected,
            "ball_detection_rate": (
                detected / len(frames)
                if frames
                else 0
            ),
            # Which engine actually ran (after any fallback), so results
            # can be compared across machines.
            "runtime": {
                "requested": self.requested_runtime,
                "effective": self.runtime,
                "device": self.inference_device,
            },
            "frames": frames
        }