"""Optional YOLO26 fallback candidates; never change verified shot inputs.

A fallback runs only after the primary detector misses and a recent ball
position exists. Temporal support requires a chain between TWO direct
detections. Supported means plausible visualization evidence, not ground truth.
"""

import hashlib
import math
from pathlib import Path


CHECKPOINT_SHA256 = (
    "F568F51F35223F717313B69A60CBCE4572792141A4C8E14AF7400270A8367BE6"
)


def _finite_ball(ball):
    if not isinstance(ball, dict):
        return False
    try:
        values = [float(ball[k]) for k in ("x", "y", "confidence")]
    except (KeyError, TypeError, ValueError):
        return False
    return all(math.isfinite(v) for v in values)


def _plausible_transition(before, after, speed=60.0, max_gap=6):
    gap = int(after[0]) - int(before[0])
    if not 1 <= gap <= max_gap:
        return False
    return math.hypot(
        float(after[1]) - float(before[1]),
        float(after[2]) - float(before[2]),
    ) <= speed * gap + 12.0


class HybridBallFallback:
    """Runs a second full-frame model only on seeded primary misses."""

    def __init__(self, checkpoint=None, imgsz=960, max_gap=6, max_speed=60.0):
        from ultralytics import YOLO

        if checkpoint is None:
            checkpoint = (
                Path(__file__).resolve().parents[1]
                / "models" / "ball_detector"
                / "hybrid_yolo26_step28ci_best.pt"
            )
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                "Step28CI YOLO26 checkpoint missing: " + str(checkpoint)
            )

        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().upper() != CHECKPOINT_SHA256:
            raise RuntimeError("Step28CI YOLO26 checkpoint SHA256 mismatch")

        self.model = YOLO(str(checkpoint), task="detect")
        if {str(v).lower() for v in self.model.names.values()} != {"ball"}:
            raise RuntimeError("Hybrid YOLO26 checkpoint is not ball-only")

        self.imgsz = imgsz
        self.max_gap = max_gap
        self.max_speed = max_speed
        self.latest = None

    def observe_direct(self, number, ball):
        if not _finite_ball(ball):
            self.latest = None
        else:
            self.latest = (int(number), float(ball["x"]), float(ball["y"]))

    def consider(self, number, ball):
        """Gate a YOLO26 candidate using the latest direct/candidate seed."""
        if self.latest is None or not _finite_ball(ball):
            return None

        position = (int(number), float(ball["x"]), float(ball["y"]))
        if not _plausible_transition(
            self.latest, position, self.max_speed, self.max_gap
        ):
            return None

        result = dict(ball)
        result["recovery_source"] = "yolo26_hybrid_provisional"
        result["interpolated"] = False
        self.latest = position
        return result

    def try_recover(self, frame, number):
        if self.latest is None:
            return None
        gap = int(number) - self.latest[0]
        if not 1 <= gap <= self.max_gap:
            return None

        predictions = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=0.25,
            classes=[0],
            max_det=1,
            verbose=False,
            device="cpu",
        )
        if not predictions or predictions[0].boxes is None:
            return None

        height, width = frame.shape[:2]
        for box in predictions[0].boxes:
            score = float(box.conf[0])
            x1, y1, x2, y2 = [
                float(v) for v in box.xyxy[0].tolist()
            ]
            if not all(math.isfinite(v) for v in (score, x1, y1, x2, y2)):
                continue
            bw, bh = x2 - x1, y2 - y1
            if not (
                0.25 <= score <= 1.0
                and 5 <= bw <= 100 and 5 <= bh <= 100
                and 0.35 <= bw / bh <= 2.8
                and 0 <= x1 < x2 <= width
                and 0 <= y1 < y2 <= height
            ):
                continue

            candidate = {
                "x": (x1 + x2) / 2,
                "y": (y1 + y2) / 2,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "confidence": score,
            }
            return self.consider(number, candidate)
        return None


def validate_hybrid_sequences(frames, max_span=20, max_gap=6, max_speed=60.0):
    """Support provisional nodes only along a plausible direct-to-direct chain.

    Does not change frames[*]['ball'], 'ball_detected', or shot statistics.
    """
    direct = [
        i for i, frame in enumerate(frames)
        if frame.get("ball_detected") and _finite_ball(frame.get("ball"))
    ]

    for frame in frames:
        frame["hybrid_recovery_supported"] = None
        frame["hybrid_recovery_status"] = (
            "UNCONFIRMED" if _finite_ball(frame.get("hybrid_recovery"))
            else "NONE"
        )

    supported = 0
    for start, end in zip(direct, direct[1:]):
        previous = frames[start]
        following = frames[end]
        number_gap = int(following["frame"]) - int(previous["frame"])

        if number_gap > max_span or number_gap < 2:
            continue

        mids = [
            frames[index] for index in range(start + 1, end)
            if _finite_ball(frames[index].get("hybrid_recovery"))
        ]
        if not mids or len(mids) > 8:
            continue

        nodes = [
            (int(previous["frame"]), previous["ball"]),
            *[(int(m["frame"]), m["hybrid_recovery"]) for m in mids],
            (int(following["frame"]), following["ball"]),
        ]

        plausible = all(
            _plausible_transition(
                (na, ba["x"], ba["y"]),
                (nb, bb["x"], bb["y"]),
                max_speed, max_gap,
            )
            for (na, ba), (nb, bb) in zip(nodes, nodes[1:])
        )
        if not plausible:
            continue

        for record in mids:
            record["hybrid_recovery_supported"] = record["hybrid_recovery"]
            record["hybrid_recovery_status"] = (
                "TEMPORALLY_SUPPORTED_UNVERIFIED"
            )
            supported += 1

    candidates = sum(
        _finite_ball(frame.get("hybrid_recovery"))
        for frame in frames
    )
    return {
        "provisional": candidates,
        "temporally_supported_unverified": supported,
        "unconfirmed": candidates - supported,
    }
