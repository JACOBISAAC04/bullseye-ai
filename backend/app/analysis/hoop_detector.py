
import math
import time

import cv2
import numpy as np
from ultralytics import YOLO


DEFAULT_IMGSZ = 960
IMGSZ_ENV = "BULLSEYE_HOOP_IMGSZ"

# YOLO26s rim model (owner-approved swap 2026-12-05, config c; model card
# docs/model_cards/hoop_ball_retrain.md). The previous YOLOv8s "hoop" model
# stays available as LEGACY_HOOP_WEIGHTS.
DEFAULT_WEIGHTS = "app/models/hoop_detector/rim_yolo26s.pt"
LEGACY_HOOP_WEIGHTS = "app/models/hoop_detector/best.pt"

# The rim model's box covers rim + net and is 1.5-4.5x taller than the old
# hoop box that ShotTracker was tuned on. Its box is therefore reported as
# the top band: same x, w and top edge, height 0.32 * w (the old hoop box's
# median h/w on the dev clips). The "hoop" model's box is used unchanged.
RIM_TOP_BAND_H_OVER_W = 0.32
BOX_MODES = {"rim": "top_band", "hoop": "full_box"}


def validate_imgsz(value):
    if type(value) is not int or value < 320 or value > 1920 or value % 32:
        raise ValueError("hoop imgsz must be an int in [320, 1920], multiple of 32")
    return value


def imgsz_from_env(environ):
    """Hoop input size from BULLSEYE_HOOP_IMGSZ; unset or empty → 960."""
    raw = environ.get(IMGSZ_ENV, "").strip()
    if not raw:
        return DEFAULT_IMGSZ
    if not raw.isdigit():
        raise ValueError(f"{IMGSZ_ENV} must be an integer")
    return validate_imgsz(int(raw))


def box_mode_for_classes(names):
    """Box mode for a single-class model: 'rim' -> top_band, 'hoop' -> full_box."""
    if isinstance(names, dict):
        values = list(names.values())
    elif isinstance(names, (list, tuple)):
        values = list(names)
    else:
        raise ValueError("hoop model class names must be a dict or list")
    if len(values) != 1 or values[0] not in BOX_MODES:
        raise ValueError("hoop model must have exactly one class: 'rim' or 'hoop'")
    return BOX_MODES[values[0]]


def rim_top_band(box):
    """Return a copy of box reduced to its top band (h = 0.32 w, top edge kept)."""
    values = [box[key] for key in ("x", "y", "w", "h")]
    if not all(
        type(value) in (int, float) and math.isfinite(value)
        for value in values
    ):
        raise ValueError("box x, y, w, h must be finite numbers")
    if box["w"] <= 0 or box["h"] <= 0:
        raise ValueError("box w and h must be positive")
    top = box["y"] - box["h"] / 2
    height = RIM_TOP_BAND_H_OVER_W * box["w"]
    return {**box, "y": top + height / 2, "h": height}


class HoopDetector:

    def __init__(
        self,
        weights=DEFAULT_WEIGHTS,
        conf=0.25,
        imgsz=DEFAULT_IMGSZ,
    ):
        self.imgsz = validate_imgsz(imgsz)
        self.model = YOLO(weights)
        self.box_mode = box_mode_for_classes(self.model.names)
        self.conf = conf

    def analyze_video(
        self,
        video_path,
        smooth_radius=7,
        detect_every=3,
        progress_callback=None,
    ):
        """
        Detect the hoop periodically instead of on every frame.

        Scene cuts are still checked on EVERY frame.

        detect_every=1:
            Original full-frame detection behavior.

        detect_every=3:
            Run YOLO every third frame, plus at scene cuts.
            Reuse the latest detection between inference frames.
        """

        if detect_every < 1:
            raise ValueError(
                "detect_every must be at least 1"
            )

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError("Could not open video")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw = []
        cuts = []

        prev_hist = None
        last_detection = None

        inference_calls = 0
        start_time = time.perf_counter()

        try:
            while True:
                ok, frame = cap.read()

                if not ok:
                    break

                frame_index = len(raw)

                # ----------------------------------
                # SCENE CUT DETECTION
                # Always analyze every frame.
                # ----------------------------------

                hsv = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2HSV,
                )

                hist = cv2.calcHist(
                    [hsv],
                    [0, 1],
                    None,
                    [32, 32],
                    [0, 180, 0, 256],
                )

                cv2.normalize(hist, hist)

                is_cut = (
                    prev_hist is not None
                    and cv2.compareHist(
                        prev_hist,
                        hist,
                        cv2.HISTCMP_CORREL,
                    ) < 0.5
                )

                cuts.append(is_cut)
                prev_hist = hist

                # ----------------------------------
                # OPTIMIZED HOOP DETECTION
                # ----------------------------------

                should_detect = (
                    frame_index % detect_every == 0
                    or is_cut
                )

                if should_detect:
                    # Refresh bounding box using YOLO.
                    # At scene cuts, this also prevents
                    # reuse from the previous scene.
                    last_detection = self._detect(frame)

                    inference_calls += 1

                # For skipped frames, reuse the latest
                # detection within the current scene.
                raw.append(last_detection)
                if (
                    progress_callback is not None
                    and total_frames > 0
                    and len(raw) <= total_frames
                ):
                    progress_callback(len(raw), total_frames)

        finally:
            cap.release()

        # ----------------------------------
        # ORIGINAL MEDIAN SMOOTHING
        # ----------------------------------

        result = self._smooth(
            raw,
            cuts,
            smooth_radius,
        )

        elapsed = time.perf_counter() - start_time

        print(
            "\n========== HOOP DETECTOR ==========",
            flush=True,
        )

        print(
            f"Total frames: {len(raw)}",
            flush=True,
        )

        print(
            f"YOLO inference calls: {inference_calls}",
            flush=True,
        )

        print(
            f"Detection interval: {detect_every}",
            flush=True,
        )

        print(
            f"Scene cuts: {sum(cuts)}",
            flush=True,
        )

        print(
            f"Hoop processing time: {elapsed:.2f}s",
            flush=True,
        )

        print(
            "===================================\n",
            flush=True,
        )

        return result

    def detect_frame(self, frame):
        """Highest-confidence hoop box in one BGR frame, or None."""
        return self._detect(frame)

    def _detect(self, frame):
        # Default 960 is the original model input size;
        # 1280 is under evaluation (fix 4, 2026-11-28).
        result = self.model(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            verbose=False,
        )[0]

        best = None

        for box in result.boxes:
            confidence = float(box.conf[0])

            if (
                best is None
                or confidence > best["conf"]
            ):
                x1, y1, x2, y2 = (
                    box.xyxy[0].tolist()
                )

                best = {
                    "x": (x1 + x2) / 2,
                    "y": (y1 + y2) / 2,
                    "w": x2 - x1,
                    "h": y2 - y1,
                    "conf": confidence,
                }

        if best is not None and self.box_mode == "top_band":
            best = rim_top_band(best)

        return best

    def _smooth(self, raw, cuts, r):
        # Preserve original scene-aware
        # median smoothing behavior.

        seg = []
        s = 0

        for cut in cuts:
            s += int(cut)
            seg.append(s)

        out = []

        for i in range(len(raw)):
            window = [
                raw[j]
                for j in range(
                    max(0, i - r),
                    min(len(raw), i + r + 1),
                )
                if (
                    raw[j] is not None
                    and seg[j] == seg[i]
                )
            ]

            if not window:
                out.append(None)
                continue

            out.append({
                key: float(
                    np.median([
                        item[key]
                        for item in window
                    ])
                )
                for key in ("x", "y", "w", "h")
            })

        return {
            "rim_frames": out,
            "scene_cuts": cuts,
        }
