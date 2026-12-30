"""Optional, forward-only crop recovery of ball candidates.

Not enabled in the Bullseye production pipeline.
All recovered observations are provisional.
"""

import math


class CropBallRecovery:

    def __init__(
        self,
        crop_size=360,
        confidence=0.10,
        max_gap=8,
        max_speed=60.0,
        max_consecutive=5,
    ):
        self.crop_size = crop_size
        self.confidence = confidence
        self.max_gap = max_gap
        self.max_speed = max_speed
        self.max_consecutive = max_consecutive

        self.previous = None
        self.latest = None
        self.consecutive_recoveries = 0

    def observe_direct(self, number, ball):
        """Update tracking using normal full-frame detection."""
        self._observe(number, ball)
        self.consecutive_recoveries = 0

    def _observe(self, number, ball):
        x = float(ball["x"])
        y = float(ball["y"])

        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("Ball coordinates must be finite")

        if self.latest is not None:
            if number <= self.latest[0]:
                raise ValueError(
                    "Observations must be processed in order"
                )

            self.previous = self.latest

        self.latest = (int(number), x, y)

    def search_region(self, shape, number):
        """Select an ROI using past observations only."""
        if self.latest is None:
            return None

        if (
            self.consecutive_recoveries
            >= self.max_consecutive
        ):
            return None

        gap = number - self.latest[0]

        if not (1 <= gap <= self.max_gap):
            return None

        height, width = shape[:2]
        side = min(self.crop_size, height, width)

        if side < 64:
            return None

        vx = 0.0
        vy = 0.0

        if self.previous is not None:
            earlier, px, py = self.previous
            dt = self.latest[0] - earlier

            if 1 <= dt <= 8:
                vx = (self.latest[1] - px) / dt
                vy = (self.latest[2] - py) / dt

                speed = math.hypot(vx, vy)

                if speed > self.max_speed:
                    factor = self.max_speed / speed
                    vx *= factor
                    vy *= factor

        predicted_x = self.latest[1] + vx * gap
        predicted_y = self.latest[2] + vy * gap

        x0 = max(
            0,
            min(
                int(round(predicted_x - side / 2)),
                width - side,
            ),
        )

        y0 = max(
            0,
            min(
                int(round(predicted_y - side / 2)),
                height - side,
            ),
        )

        return (
            x0, y0, side,
            predicted_x, predicted_y, gap,
        )

    def try_recover(self, detector, frame, number):
        """Find a provisional candidate using past-only motion guidance.

        Prefer a velocity-predicted ROI. If no plausible ball is found,
        try one ROI at the last observed position to handle a sudden turn
        or bounce. Neither result replaces the original detector output.
        """
        region = self.search_region(frame.shape, number)

        if region is None:
            return None

        height, width = frame.shape[:2]
        x0, y0, side, predicted_x, predicted_y, gap = region

        options = {
            "imgsz": detector.imgsz,
            "conf": self.confidence,
            "classes": [detector.ball_class],
            "max_det": 5,
            "verbose": False,
        }

        if detector.inference_device is not None:
            options["device"] = detector.inference_device

        def detect_in_region(roi, radius, search_label):
            left, top, length, target_x, target_y, _ = roi

            # The target can be projected beyond the frame edge,
            # but valid detections must remain within the image.
            target_x = max(0.0, min(width - 1.0, target_x))
            target_y = max(0.0, min(height - 1.0, target_y))

            crop = frame[top:top + length, left:left + length]

            if crop.size == 0:
                return None

            results = detector.model(crop, **options)

            if not results or results[0].boxes is None:
                return None

            choices = []

            for box in results[0].boxes:
                score = float(box.conf[0])

                x1, y1, x2, y2 = [
                    float(value)
                    for value in box.xyxy[0].tolist()
                ]

                if not all(
                    math.isfinite(value)
                    for value in (score, x1, y1, x2, y2)
                ):
                    continue

                bw = x2 - x1
                bh = y2 - y1

                if not (
                    self.confidence <= score <= 1.0
                    and 6 <= bw <= 100
                    and 6 <= bh <= 100
                ):
                    continue

                if not (0.35 <= bw / bh <= 2.8):
                    continue

                if not (
                    0 <= x1 < x2 <= length
                    and 0 <= y1 < y2 <= length
                ):
                    continue

                cx = left + (x1 + x2) / 2
                cy = top + (y1 + y2) / 2

                distance = math.hypot(
                    cx - target_x,
                    cy - target_y,
                )

                if distance > radius:
                    continue

                choices.append((
                    distance - 20.0 * score,
                    -score,
                    {
                        "x": cx,
                        "y": cy,
                        "x1": left + x1,
                        "y1": top + y1,
                        "x2": left + x2,
                        "y2": top + y2,
                        "confidence": score,
                        "recovery_source": "crop_provisional",
                        "recovery_search": search_label,
                        "interpolated": False,
                    },
                ))

            if not choices:
                return None

            return min(
                choices,
                key=lambda choice: (choice[0], choice[1]),
            )[2]

        prediction_radius = min(
            140.0,
            max(65.0, 28.0 + 0.65 * self.max_speed * gap),
        )

        chosen = detect_in_region(
            region, prediction_radius, "motion_roi"
        )

        # A second crop is conditional, not a second inference
        # on every missing frame. It helps when the ball reverses
        # direction and the velocity prediction is inaccurate.
        if chosen is None and gap <= 4:
            last_x = self.latest[1]
            last_y = self.latest[2]
            displacement = math.hypot(
                predicted_x - last_x,
                predicted_y - last_y,
            )

            if displacement >= max(30.0, side * 0.08):
                backup_x0 = max(
                    0,
                    min(int(round(last_x - side / 2)), width - side),
                )
                backup_y0 = max(
                    0,
                    min(int(round(last_y - side / 2)), height - side),
                )

                if (backup_x0, backup_y0) != (x0, y0):
                    backup_region = (
                        backup_x0,
                        backup_y0,
                        side,
                        last_x,
                        last_y,
                        gap,
                    )
                    backup_radius = min(
                        125.0,
                        max(85.0, self.max_speed * min(gap, 2) * 1.4),
                    )
                    chosen = detect_in_region(
                        backup_region,
                        backup_radius,
                        "last_position_fallback",
                    )

        if chosen is None:
            return None

        self._observe(number, chosen)
        self.consecutive_recoveries += 1

        return chosen
