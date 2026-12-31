"""Canvas for the analysed video: annotated video, phase caption, chart panel.

Two layouts share this code:

* ``standard``: the source frame at its own size, the chart panel below it.
* ``vertical``: 1080x1920 (9:16). Content stays out of the top ~100 px and the
  bottom ~300 px, which phone apps cover with their own controls; only the
  two release numbers sit in that bottom part (owner, 2026-12-31).

Drawing only: every number comes from ``kinematic_sequence``.
Colours are BGR.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.analysis.kinematic_sequence import (
    FRAME_RATE_TOO_LOW,
    JOINTS,
    NO_CLEAR_PEAK,
    NOT_VISIBLE,
    ORDER_JOINTS,
    TOO_LITTLE_VIDEO,
    TRACKING_UNCLEAR,
)

LAYOUTS = ("standard", "vertical")
VERTICAL_SIZE = (1080, 1920)
CHART_BEFORE_SECONDS = 0.8
CHART_AFTER_SECONDS = 0.5

SURFACE = (31, 24, 20)          # #14181f
GRID = (62, 52, 45)
AXIS = (120, 108, 98)
INK = (244, 241, 238)
MUTED = (180, 168, 158)
GREYED = (134, 123, 114)        # joints that are not part of the order
# Colour-blind-checked order on the dark surface (#338ced, #e76624, #00a888,
# #d28e05, #e24d8b); peaks also carry the joint's letter.
JOINT_COLORS = {
    "knee": (237, 140, 51),
    "hip": (36, 102, 231),
    "shoulder": (136, 168, 0),
    "elbow": (5, 142, 210),
    "wrist": (139, 77, 226),
}
STATE_TEXT = {TRACKING_UNCLEAR: "tracking unclear", TOO_LITTLE_VIDEO: "seen too briefly", NO_CLEAR_PEAK: "no clear peak"}


def legend_entries(peaks):
    """[(text, line colour, text colour)]: measured joints in their colour;
    the wrist (not validated) and joints that are not visible greyed."""
    entries, hidden = [], []
    for joint in JOINTS:
        state = peaks[joint]["state"]
        if state == NOT_VISIBLE:
            hidden.append(joint)
        elif joint not in ORDER_JOINTS:
            entries.append((f"{joint.capitalize()} (not in order)", GREYED, MUTED))
        else:
            note = f": {STATE_TEXT[state]}" if state in STATE_TEXT else ""
            entries.append((joint.capitalize() + note, JOINT_COLORS[joint], INK))
    if hidden:
        entries.append((", ".join(hidden).capitalize() + ": not visible", GREYED, MUTED))
    return entries


def even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


# ----- text ----------------------------------------------------------------

@lru_cache(maxsize=32)
def _font(pixels: int, bold: bool):
    try:
        import matplotlib
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(
            os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name), pixels)
    except (ImportError, OSError):
        return ImageFont.load_default(pixels)


@lru_cache(maxsize=256)
def _text_mask(text: str, pixels: int, bold: bool) -> np.ndarray:
    font = _font(pixels, bold)
    ascent, descent = font.getmetrics()
    width = max(1, int(math.ceil(font.getlength(text))))
    image = Image.new("L", (width, ascent + descent), 0)
    ImageDraw.Draw(image).text((0, 0), text, fill=255, font=font)
    return np.asarray(image)


def text_width(text: str, pixels: int, bold: bool = False) -> int:
    return _text_mask(text, max(8, int(pixels)), bold).shape[1]


def _blend(canvas: np.ndarray, mask: np.ndarray, x: int, y: int, color) -> None:
    """Paint ``color`` through ``mask`` at (x, y), clipped to the canvas."""
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(canvas.shape[1], x + mask.shape[1]), min(canvas.shape[0], y + mask.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    alpha = cv2.merge([mask[y0 - y:y1 - y, x0 - x:x1 - x]] * 3)
    region = canvas[y0:y1, x0:x1]
    ink = np.empty_like(region)
    ink[:] = color
    region[:] = cv2.add(cv2.multiply(region, 255 - alpha, scale=1 / 255),
                        cv2.multiply(ink, alpha, scale=1 / 255))


def draw_text(canvas, text, x, y, pixels, color=INK, bold=False, align="left", shadow=False):
    """Draw text with its top at ``y``; returns the drawn width."""
    mask = _text_mask(text, max(8, int(pixels)), bold)
    if align == "right":
        x -= mask.shape[1]
    elif align == "center":
        x -= mask.shape[1] // 2
    x, y = int(round(x)), int(round(y))
    if shadow:
        blurred = _shadow_mask(text, max(8, int(pixels)), bold)
        pad = (blurred.shape[0] - mask.shape[0]) // 2
        _blend(canvas, blurred, x - pad, y - pad, (0, 0, 0))
    _blend(canvas, mask, x, y, color)
    return mask.shape[1]


@lru_cache(maxsize=32)
def _shadow_mask(text: str, pixels: int, bold: bool) -> np.ndarray:
    pad = max(4, pixels // 5)
    mask = np.pad(_text_mask(text, pixels, bold), pad)
    blurred = cv2.GaussianBlur(mask, (0, 0), pad / 2.5).astype(np.float32) * 1.8
    return np.clip(blurred, 0, 225).astype(np.uint8)


# ----- phase caption -------------------------------------------------------

def _frame_of(data, key):
    value = (data.get(key) or {}).get("frame") if isinstance(data, dict) else None
    return value if type(value) is int and value >= 1 else None


def phase_windows(shots, metric_shots, fps):
    """[(first, last, caption)] in 1-based frames, without overlaps.

    SET and FOLLOW-THROUGH appear only when their frame was found; the ball's
    flight has no caption of its own.
    """
    windows = []
    for index, shot in enumerate(shots):
        release = shot.get("release_frame")
        if type(release) is not int:
            continue
        data = metric_shots[index] if index < len(metric_shots) else {}
        data = data.get("shooting_metrics", data) if isinstance(data, dict) else {}
        set_frame, follow = _frame_of(data, "set"), _frame_of(data, "follow_through")
        has_set = set_frame is not None and set_frame < release
        begins = max(1, set_frame - round(0.3 * fps)) if has_set else release
        # A new shot ends the previous shot's captions.
        windows = [(a, min(b, begins - 1), text) for a, b, text in windows if a < begins]
        if has_set:
            windows.append((begins, release - 1, "SET"))
        release_last = release + round(0.4 * fps) - 1
        if follow is not None and follow > release:
            release_last = max(release_last, follow - 1)
            windows.append((release, release_last, "RELEASE"))
            windows.append((release_last + 1, release_last + round(1.0 * fps), "FOLLOW-THROUGH"))
        else:
            windows.append((release, release_last, "RELEASE"))
    return windows


def caption_at(windows, frame):
    for first, last, caption in windows:
        if first <= frame <= last:
            return caption
    return None


# ----- chart ---------------------------------------------------------------

def _nice_step(span: float) -> float:
    raw = max(span, 1.0) / 5.0
    magnitude = 10 ** math.floor(math.log10(raw))
    return next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)


def _smooth_path(xs, ys, samples=6):
    """Catmull-Rom through per-frame points: display smoothing only; the
    curve still passes through every value."""
    points = np.column_stack([xs, ys]).astype(float)
    if len(points) < 3:
        return points
    padded = np.vstack([points[0], points, points[-1]])
    t = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
    parts = []
    for p0, p1, p2, p3 in zip(padded, padded[1:], padded[2:], padded[3:]):
        parts.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                            + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return np.vstack([*parts, points[-1:]])


class ChartPanel:
    """Joint angular-velocity chart for one shot, drawn once; ``at`` returns
    it with the playhead (and dimmed curves ahead of the playhead)."""

    def __init__(self, report, fps, width, height, ui, shot_count, show_verdict=True):
        self.width, self.height, self.fps = width, height, fps
        self.release = report["release_frame"]
        self.line = max(2, int(round(2.4 * ui)))
        small, body, title = (max(9, int(round(v * ui))) for v in (12, 14, 17))
        margin = int(round(18 * ui))
        peaks = report["peaks"]
        # Without a usable order the peaks get no letters: they would suggest one.
        marked = [] if report.get("status") == FRAME_RATE_TOO_LOW else [
            joint for joint in ORDER_JOINTS if peaks[joint]["observed"]]

        base = np.full((height, width, 3), SURFACE, np.uint8)
        y = int(round(12 * ui))
        number = report.get("shot_number")
        heading = "Joint angular velocity (°/s)" if shot_count < 2 else f"Shot {number}: joint angular velocity (°/s)"
        status = report["verdict"] if show_verdict else ""
        heading_w = draw_text(base, heading, margin, y, title, INK, bold=True)
        if not status:
            pass
        elif margin * 3 + heading_w + text_width(status, body) <= width:
            draw_text(base, status, width - margin, y + (title - body), body, MUTED, align="right")
        else:
            y += int(title * 1.45)
            fitted = body
            while fitted > 8 and text_width(status, fitted) > width - 2 * margin:
                fitted -= 1
            draw_text(base, status, margin, y, fitted, MUTED)
        y += int(title * 1.7)

        # Legend, in the expected order; shrinks, then wraps, on narrow videos.
        entries = legend_entries(peaks)
        swatch, size = int(round(16 * ui)), body
        gap = int(round(20 * ui))
        smallest = max(9, int(round(11 * ui)))

        def entry_width(text):
            return swatch + int(5 * ui) + 1 + text_width(text, size)

        while size > smallest and sum(entry_width(e[0]) + gap for e in entries) - gap > width - 2 * margin:
            size -= 1
            gap, swatch = max(8, gap - 2), max(8, swatch - 1)
        x = margin
        for text, line_color, text_color in entries:
            if x > margin and x + entry_width(text) > width - margin:
                x, y = margin, y + int(size * 1.5)
            cy = y + int(size * 0.65)
            cv2.line(base, (x, cy), (x + swatch, cy), line_color, self.line + 1, cv2.LINE_AA)
            draw_text(base, text, x + swatch + int(5 * ui) + 1, y, size, text_color)
            x += entry_width(text) + gap
        y += int(size * 1.9)

        first = self.release - round(CHART_BEFORE_SECONDS * fps)
        last = self.release + round(CHART_AFTER_SECONDS * fps)
        curves = report.get("curves") or {}
        values = {}
        for joint in JOINTS:
            # Joints below the visibility gate are named in the legend, not drawn.
            series = [] if peaks[joint]["state"] == NOT_VISIBLE else curves.get(joint) or []
            values[joint] = [(f, series[f - 1]) for f in range(max(1, first), min(len(series), last) + 1)
                             if series[f - 1] is not None]
        flat = [v for points in values.values() for _, v in points]
        low, high = min([0.0, *flat]), max([100.0, *flat])
        # The axis fits the data; only round values inside it get a tick.
        room = 0.08 * (high - low)
        low, high = (low - room if low < 0 else 0.0), high + room
        step = _nice_step(high - low)
        ticks = [i * step for i in range(math.ceil(low / step), math.floor(high / step) + 1)]
        labels = [f"{tick:.0f}" for tick in ticks]

        self.left = margin + max(text_width(label, small) for label in labels) + int(round(8 * ui))
        self.right = width - margin
        top = y + int(round(4 * ui))
        note_y = height - int(round(8 * ui)) - int(small * 1.2)
        arm_note = report.get("arm_note")
        note = "2D image-plane estimate, uncalibrated"
        note += ". Letters mark each joint's peak." if marked else ""
        arm_y = note_y
        if arm_note and text_width(note, small) + text_width(arm_note, body) + 3 * margin > width:
            arm_y = note_y - int(body * 1.3)
        tick_y = arm_y - int(small * 1.4)
        bottom = tick_y - int(round(5 * ui))
        self.top, self.bottom, self.first, self.last = top, bottom, first, last

        def y_of(value):
            return bottom - (value - low) / (high - low) * (bottom - top)

        for tick, label in zip(ticks, labels):
            ty = int(round(y_of(tick)))
            cv2.line(base, (self.left, ty), (self.right, ty), AXIS if tick == 0 else GRID, 1)
            draw_text(base, label, self.left - int(round(8 * ui)), ty - small * 0.65, small, MUTED, align="right")
        rx = int(round(self.x_of(self.release)))
        cv2.line(base, (rx, top), (rx, bottom), AXIS, 1)
        for seconds in (-0.75, -0.5, -0.25, 0.0, 0.25):
            label = "release" if seconds == 0 else f"{seconds:+.2f} s"
            draw_text(base, label, self.x_of(self.release + seconds * fps), tick_y, small,
                      INK if seconds == 0 else MUTED, align="center")
        draw_text(base, note, margin, note_y, small, MUTED)
        if arm_note and arm_y == note_y:
            draw_text(base, arm_note, width - margin, note_y - (body - small), body, INK, align="right")
        elif arm_note:
            draw_text(base, arm_note, margin, arm_y, body, INK)

        full = base.copy()
        self._draw_curve(full, values["wrist"], y_of, GREYED)
        for joint in ORDER_JOINTS:
            self._draw_curve(full, values[joint], y_of, JOINT_COLORS[joint])
        self._draw_peaks(full, peaks, marked, y_of, small, ui)
        self.full = full
        self.dim = cv2.addWeighted(full, 0.38, base, 0.62, 0)
        if not flat:
            for image in (self.full, self.dim):
                draw_text(image, "Joints not visible enough to measure", (self.left + self.right) / 2,
                          (top + bottom) / 2 - body, body, INK, align="center")

    def x_of(self, frame):
        return self.left + (frame - self.first) / (self.last - self.first) * (self.right - self.left)

    def _draw_curve(self, canvas, points, y_of, color):
        run = []
        for frame, value in [*points, (None, None)]:
            if run and (frame is None or frame != run[-1][0] + 1):
                path = _smooth_path([self.x_of(f) for f, _ in run], [y_of(v) for _, v in run])
                cv2.polylines(canvas, [np.round(path * 16).astype(np.int32)], False, color,
                              self.line, cv2.LINE_AA, shift=4)
                run = []
            if frame is not None:
                run.append((frame, value))

    def _draw_peaks(self, canvas, peaks, joints, y_of, small, ui):
        radius = max(4, int(round(5 * ui)))
        placed = []
        for joint in joints:
            peak = peaks[joint]
            x, y = int(round(self.x_of(peak["frame"]))), int(round(y_of(peak["degrees_per_second"])))
            cv2.circle(canvas, (x, y), radius + 2, SURFACE, -1, cv2.LINE_AA)
            cv2.circle(canvas, (x, y), radius, JOINT_COLORS[joint], -1, cv2.LINE_AA)
            lx, ly = x + radius + 3, y - int(small * 0.7)
            while any(abs(lx - px) < small and abs(ly - py) < small for px, py in placed):
                lx += small
            placed.append((lx, ly))
            draw_text(canvas, joint[0].upper(), lx, ly, small, INK, bold=True)

    def at(self, frame):
        if frame < self.first:
            return self.dim
        if frame > self.last:
            return self.full
        x = int(round(self.x_of(frame)))
        panel = self.dim.copy()
        panel[:, :x] = self.full[:, :x]
        cv2.line(panel, (x, self.top), (x, self.bottom), INK, max(1, self.line // 2), cv2.LINE_AA)
        return panel


def message_panel(width, height, ui, lines):
    """Panel for videos without shots."""
    panel = np.full((height, width, 3), SURFACE, np.uint8)
    size = max(10, int(round(17 * ui)))
    y = height / 2 - len(lines) * size * 0.9
    for index, line in enumerate(lines):
        fitted = size if index == 0 else int(size * 0.85)
        while fitted > 9 and text_width(line, fitted, index == 0) > width * 0.92:
            fitted -= 1
        draw_text(panel, line, width // 2, y, fitted, INK if index == 0 else MUTED,
                  bold=index == 0, align="center")
        y += size * 1.7
    return panel


def _two_lines(text, pixels, room):
    """Text split at a "; " (else a space) when it is wider than ``room``."""
    if not text or text_width(text, pixels) <= room:
        return [text] if text else []
    for separator in ("; ", " "):
        cuts = [i for i in range(len(text)) if text.startswith(separator, i)]
        fitting = [i for i in cuts if text_width(text[:i], pixels) <= room]
        if fitting:
            cut = fitting[-1]
            rest = text[cut + len(separator):]
            if text_width(rest, pixels) <= room:
                return [text[:cut], rest]
    return [text[:cut], rest]


def release_stats(metric_shot, report):
    """[(label, value)] for the vertical video: elbow at release, knee bend."""
    data = metric_shot.get("shooting_metrics", metric_shot) if isinstance(metric_shot, dict) else {}
    values = (("Elbow at release (2D)", (data.get("release") or {}).get("elbow_angle")),
              ("Deepest knee bend (2D)", (report.get("knee_bend") or {}).get("angle")))
    return [(label, f"{value:.0f}°" if type(value) in (int, float) and math.isfinite(value) else "not measured")
            for label, value in values]


# ----- canvas --------------------------------------------------------------

class VideoLayout:
    """Places the video, caption and chart on the output canvas."""

    def __init__(self, name, width, height):
        if name not in LAYOUTS:
            raise ValueError("Unknown video layout")
        self.name = name
        if name == "standard":
            panel_h = even(max(0.27 * width, min(0.5 * width, 0.25 * height)))
            video_w, video_h = width + width % 2, height + height % 2   # H.264 needs even sizes
            self.size = (video_w, video_h + panel_h)
            self.video = (0, 0, width, height)
            self.panel = (0, video_h, video_w, panel_h)
            self.ui = panel_h / 276.0
            self.caption_band = None
        else:
            canvas_w, canvas_h = VERTICAL_SIZE
            top, content_bottom = 250, canvas_h - 300
            scale = min(canvas_w / width, 1010 / height)
            video_w, video_h = even(width * scale), even(height * scale)
            self.size = VERTICAL_SIZE
            self.video = ((canvas_w - video_w) // 2, top, video_w, video_h)
            below = top + video_h
            # Room for a caption band only under landscape video.
            self.caption_band = (below, 150) if below < 1000 else None
            panel_y = below + (150 if self.caption_band else 20)
            self.panel = (0, panel_y, canvas_w, content_bottom - panel_y)
            self.ui = 1.75
        self._blank = np.empty((self.size[1], self.size[0], 3), np.uint8)
        self._blank[:] = SURFACE

    def compose(self, frame, panel, *, caption=None, tag=None, title=None,
                verdict=None, stats=()):
        width = self.size[0]
        canvas = self._blank.copy()
        x, y, w, h = self.video
        if (frame.shape[1], frame.shape[0]) != (w, h):
            shrinking = frame.shape[1] > w
            frame = cv2.resize(frame, (w, h),
                               interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)
        canvas[y:y + h, x:x + w] = frame
        px, py, pw, ph = self.panel
        canvas[py:py + ph, px:px + pw] = panel

        size = int(round(min(0.105 * h, 0.085 * w)))
        margin = int(round(0.04 * min(w, h)))
        base_y = y + h - margin - int(size * 1.15)
        if caption and self.caption_band:
            band_y, band_h = self.caption_band
            draw_text(canvas, caption, width // 2, band_y + (band_h - 86) // 2, 74, INK,
                      bold=True, align="center")
        elif caption:
            draw_text(canvas, caption, x + margin, base_y, size, INK, bold=True, shadow=True)
        if tag and self.name == "vertical":
            title = f"{title}   {tag}" if title else tag
        elif tag:
            small = max(11, int(size * 0.42))
            draw_text(canvas, tag, x + margin, base_y - int(small * 1.4), small, INK, bold=True, shadow=True)
        if title and self.name == "vertical":
            draw_text(canvas, title, width // 2, 96, 44, INK, bold=True, align="center")
        if self.name == "vertical":
            for index, line in enumerate(_two_lines(verdict or "", 30, width - 80)):
                draw_text(canvas, line, width // 2, 158 + 40 * index, 30, INK, align="center")
            for index, (label, value) in enumerate(stats):
                cx = int(width * (index + 0.5) / len(stats))
                draw_text(canvas, value, cx, py + ph + 18, 58, INK, bold=True, align="center")
                draw_text(canvas, label, cx, py + ph + 90, 28, MUTED, align="center")
        return canvas
