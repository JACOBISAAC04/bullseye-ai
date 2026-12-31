"""Annotated output video.

Main part: the source video with a thin skeleton (shooter only), the ball's
flight paths and one large phase caption, above a chart of the joints'
angular velocities. It has exactly one output frame per source frame, so
frame numbers in the saved JSON still match. After it come 0.5x replays of
every release. Measured numbers are on the results page, not on the video.
"""

import json
import math
import os
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import cv2

from app.analysis.joint_angles import MIN_LANDMARK_VISIBILITY
from app.analysis.kinematic_sequence import analyze_sequence, set_frames_of
from app.analysis.video_layout import (
    JOINT_COLORS,
    ChartPanel,
    VideoLayout,
    caption_at,
    message_panel,
    phase_windows,
    release_stats,
)

OFF_SIDE_COLOR = (214, 208, 202)   # limbs of the non-shooting side
OUTLINE_COLOR = (24, 20, 18)

# (joint a, joint b, colour of the chart joint) per body side.
SIDE_LIMBS = (
    ("shoulder", "hip", "hip"),
    ("hip", "knee", "knee"),
    ("knee", "ankle", "knee"),
    ("shoulder", "elbow", "shoulder"),
    ("elbow", "wrist", "elbow"),
    ("wrist", "index", "wrist"),
)
CROSS_LIMBS = (("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"))
POSE_POINTS = tuple(
    f"{side}_{joint}" for side in ("left", "right")
    for joint in ("shoulder", "elbow", "wrist", "index", "hip", "knee", "ankle")
)


def _visible_xy(pose, name):
    point = pose.get(name)
    if not isinstance(point, dict) or (point.get("visibility") or 0) < MIN_LANDMARK_VISIBILITY:
        return None
    return float(point["x"]), float(point["y"])


def _torso(pose):
    """(centre x, centre y, length) of a pose's visible torso, or None."""
    if not isinstance(pose, dict) or not pose.get("pose_detected"):
        return None
    shoulders = [p for p in (_visible_xy(pose, f"{s}_shoulder") for s in ("left", "right")) if p]
    hips = [p for p in (_visible_xy(pose, f"{s}_hip") for s in ("left", "right")) if p]
    if not shoulders or not hips:
        return None
    top = [sum(p[i] for p in shoulders) / len(shoulders) for i in (0, 1)]
    low = [sum(p[i] for p in hips) / len(hips) for i in (0, 1)]
    length = math.hypot(top[0] - low[0], top[1] - low[1])
    return ((top[0] + low[0]) / 2, (top[1] + low[1]) / 2, length) if length > 1 else None


def shooter_frames(pose_frames, shots, fps):
    """1-based frames whose pose is the shooter.

    The pose model follows one person but can switch to a bystander. Starting
    from the pose at each release (the shooter), a frame is accepted while the
    torso moves and changes size plausibly; other poses are not drawn.
    """
    torsos = [_torso(pose) for pose in pose_frames or []]
    count = len(torsos)
    anchors = []
    for shot in shots:
        release = shot.get("release_frame")
        if type(release) is int:
            near = [f for f in range(max(1, release - 5), min(count, release + 5) + 1) if torsos[f - 1]]
            if near:
                anchors.append(min(near, key=lambda f: abs(f - release)))
    if not anchors:
        first = next((i + 1 for i, torso in enumerate(torsos) if torso), None)
        if first is None:
            return set()
        anchors = [first]
    anchors = sorted(set(anchors))

    accepted = set(anchors)
    for index, anchor in enumerate(anchors):
        left = (anchors[index - 1] + anchor) // 2 + 1 if index else 1
        right = (anchor + anchors[index + 1]) // 2 if index + 1 < len(anchors) else count
        for frames in (range(anchor - 1, left - 1, -1), range(anchor + 1, right + 1)):
            last_frame, (x, y, length) = anchor, torsos[anchor - 1]
            for frame in frames:
                torso = torsos[frame - 1]
                if torso is None:
                    continue
                seconds = abs(frame - last_frame) / fps
                reach = length * min(3.0, 0.35 + 10.0 * seconds)
                if (math.hypot(torso[0] - x, torso[1] - y) <= reach
                        and 0.55 <= torso[2] / length <= 1.8):
                    accepted.add(frame)
                    last_frame, (x, y, length) = frame, torso
    return accepted


class ShootingAnalysisRenderer:

    # Slow-motion replays after the main part: 0.5x, i.e. each frame twice.
    REPLAY_REPEAT = 2
    REPLAY_BEFORE_SECONDS = 0.8
    REPLAY_AFTER_SECONDS = 0.7
    # Each replay fades in over its own first frames; the main part and the
    # number of frames do not change.
    CROSSFADE_SECONDS = 0.25

    # Strength of earlier shots' flight paths once a later shot is in flight.
    # 1.0 = no fading: past shots stay at full strength, each in its own
    # colour; the current shot is marked by its ball marker dot and is drawn
    # on top (owner, 2026-12-21; 0.35 until 2026-12-19, then 0.6).
    FADED_PATH_ALPHA = 1.0
    # Rendered frames are piped straight to FFmpeg (libx264) when it is
    # available, so the video is compressed once instead of mp4v + H.264.
    RENDER_CRF = 20
    RENDER_PRESET = "veryfast"

    @staticmethod
    def _flight_start(shot):
        """First frame of the drawn path: the release, or the shot start
        when no release frame is known (older results)."""
        release = shot.get("release_frame")
        if type(release) is int:
            return release
        start = shot.get("start_frame")
        return start if type(start) is int else None

    @classmethod
    def _flight_points(cls, shot, frame_index):
        """Trajectory points of the ball's flight (release -> end) up to
        ``frame_index``. Possession and dribble points are excluded."""
        first = cls._flight_start(shot)
        if first is None or frame_index < first:
            return []
        end = shot.get("end_frame")
        return [
            p for p in shot.get("trajectory", [])
            if first <= p["frame"] <= frame_index
            and (type(end) is not int or p["frame"] <= end)
        ]

    @classmethod
    def _current_shot_index(cls, shots, frame_index):
        """Index of the latest shot whose flight has started, or None."""
        current = None
        for i, shot in enumerate(shots):
            first = cls._flight_start(shot)
            if first is not None and frame_index >= first:
                current = i
        return current

    def render(
        self,
        video_path,
        shot_result,
        metrics_result,
        output_path,
        rim_frames=None,
        pose_frames=None,
        progress_callback=None,
        sequence_report=None,
        layout="standard",
    ):
        """Write the annotated video. ``layout``: "standard" or "vertical"
        (9:16). ``self.layout_info`` then describes the written file."""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Could not open video")

        # Use video rotation metadata only for the exported display.
        # Raw model/pose/ball coordinates remain in their original space.
        metadata_rotation = int(round(
            cap.get(cv2.CAP_PROP_ORIENTATION_META)
        )) % 360
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        render_rotation = (
            metadata_rotation
            if metadata_rotation in (0, 90, 180, 270)
            else 0
        )

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30

        source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width, height = (
            (source_height, source_width)
            if render_rotation in (90, 270)
            else (source_width, source_height)
        )
        print(
            "RENDER ORIENTATION:",
            f"source={source_width}x{source_height}",
            f"rotation={render_rotation}",
            f"output={width}x{height}",
            flush=True,
        )

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        canvas = VideoLayout(layout, width, height)
        writer = self._open_writer(output_path, fps, *canvas.size)

        shots = shot_result["shots"]

        # Transform rendering copies only; ShotTracker data is untouched.
        if render_rotation:
            display_shots = []
            for shot in shots:
                display_shot = dict(shot)
                display_shot["trajectory"] = []
                for point in shot["trajectory"]:
                    px, py = self._display_point(
                        point["x"], point["y"],
                        source_width, source_height, render_rotation,
                    )
                    display_shot["trajectory"].append({
                        **point, "x": px, "y": py,
                    })
                display_shots.append(display_shot)
            shots = display_shots

        observed_balls = {}

        if not shots:
            visualization_file = (
                Path(output_path).parent
                / "ball_visualization_candidates.json"
            )

            observations_file = (
                visualization_file
                if visualization_file.is_file()
                else Path(output_path).parent / "ball_observations.json"
            )

            if observations_file.is_file():
                try:
                    payload = json.loads(
                        observations_file.read_text(
                            encoding="utf-8-sig"
                        )
                    )

                    positions = payload.get("ball_positions", [])

                    if not isinstance(positions, list):
                        positions = []

                    for item in positions:
                        if not isinstance(item, dict):
                            continue

                        number = item.get("frame")
                        x = item.get("x")
                        y = item.get("y")

                        if type(number) is not int or number < 1:
                            continue

                        try:
                            x = float(x)
                            y = float(y)
                            confidence = float(
                                item.get("confidence") or 0
                            )
                        except (TypeError, ValueError):
                            continue

                        if not all(
                            math.isfinite(value)
                            for value in (x, y, confidence)
                        ):
                            continue

                        if not (
                            0 <= x < source_width
                            and 0 <= y < source_height
                        ):
                            continue

                        x, y = self._display_point(
                            x, y, source_width, source_height,
                            render_rotation,
                        )
                        existing = observed_balls.get(number)

                        if (
                            existing is None
                            or confidence > existing[2]
                        ):
                            observed_balls[number] = (
                                x, y, confidence
                            )

                except (OSError, UnicodeError, ValueError, TypeError) as exc:
                    print(
                        "BALL OBSERVATION OVERLAY SKIPPED:",
                        exc,
                        flush=True,
                    )

            print(
                "RENDER OBSERVED BALL FRAMES:",
                len(observed_balls),
                flush=True,
            )

        # Coordinates already rotated into the output display space.
        # Offline-only bridging can use two existing observation anchors.
        estimated_balls, trail_links = self._short_ball_bridges(
            observed_balls
        )
        print(
            "RENDER SHORT-GAP ESTIMATED FRAMES:",
            len(estimated_balls),
            flush=True,
        )
        observed_history = deque()

        metric_shots = metrics_result.get("shots", [])

        if sequence_report is None:
            sequence_report = analyze_sequence(shot_result["shots"], pose_frames or [], float(fps),
                                               set_frames_of(metric_shots))
        panel_w, panel_h = canvas.panel[2:]
        charts = [
            ChartPanel(report, fps, panel_w, panel_h, canvas.ui, len(shots),
                       show_verdict=canvas.name != "vertical")
            if type(report.get("release_frame")) is int else None
            for report in sequence_report["shots"]
        ]
        no_shot_lines = ["No shots detected"]
        if observed_balls:
            no_shot_lines.append("Green: ball candidates (unverified)")
            if estimated_balls:
                no_shot_lines.append("Amber dashed: estimated")
        stats = [
            release_stats(metric_shots[i] if i < len(metric_shots) else {}, report)
            for i, report in enumerate(sequence_report["shots"])
        ]
        empty_panel = message_panel(panel_w, panel_h, canvas.ui, no_shot_lines)
        captions = phase_windows(shots, metric_shots, fps)
        shooter = shooter_frames(pose_frames, shots, fps)

        # everything scales with video height so 432p and 937p look alike
        scale = min(max(height / 720.0, 0.6), 1.6)
        line_w = max(2, int(round(3 * scale)))
        dot_r = max(4, int(round(6 * scale)))

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_index = 1

        def annotate(frame, frame_index, only_shot=None):
            """Draw every overlay on one source frame; ``only_shot`` (its
            index) limits the flight paths to that shot, for the replays."""
            # Rotate the image BEFORE drawing so labels stay readable.
            if render_rotation == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif render_rotation == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif render_rotation == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            chart_index = (
                only_shot if only_shot is not None
                else self._chart_shot_index(shots, frame_index)
            )
            if pose_frames and frame_index in shooter:
                self._draw_skeleton(
                    frame,
                    self._display_pose(
                        pose_frames[frame_index - 1], source_width,
                        source_height, render_rotation,
                    ),
                    scale,
                    None if chart_index is None else shots[chart_index].get("arm"),
                )

            # ---- rim marker: a thin ellipse
            if rim_frames and frame_index - 1 < len(rim_frames):
                rim = rim_frames[frame_index - 1]
                if rim is not None:
                    rx, ry = self._display_point(
                        rim["x"], rim["y"],
                        source_width, source_height, render_rotation,
                    )
                    rw, rh = (
                        (rim["h"], rim["w"])
                        if render_rotation in (90, 270)
                        else (rim["w"], rim["h"])
                    )
                    cv2.ellipse(
                        frame,
                        (int(round(rx)), int(round(ry))),
                        (max(1, int(round(rw / 2))), max(1, int(round(rh / 2)))),
                        0, 0, 360, (0, 255, 255), max(1, line_w // 2), cv2.LINE_AA,
                    )


            # ---- zero-shot independent ball-candidate overlay
            # Green ring = observed; amber dashed/hollow = estimated.
            if not shots and observed_balls:
                while (
                    observed_history
                    and frame_index - observed_history[0][0] > 8
                ):
                    observed_history.popleft()

                candidate = observed_balls.get(frame_index)
                estimate = (
                    estimated_balls.get(frame_index)
                    if candidate is None
                    else None
                )

                if candidate is not None:
                    x, y, _confidence = candidate
                    observed_history.append((
                        frame_index, int(round(x)), int(round(y)), True
                    ))
                elif estimate is not None:
                    x, y = estimate
                    observed_history.append((
                        frame_index, int(round(x)), int(round(y)), False
                    ))

                recent = list(observed_history)
                links = []
                for a, b in zip(recent, recent[1:]):
                    if b[0] != a[0] + 1:
                        continue
                    estimated_link = trail_links.get(b[0])
                    if estimated_link is None:
                        continue
                    links.append(((a[1], a[2]), (b[1], b[2]), estimated_link))
                self._draw_links(
                    frame, links, max(2, line_w - 1),
                    solid_color=(0, 210, 0), dashed_color=(0, 190, 255),
                )

                # Only real observed history receives cyan dots.
                for number, x, y, was_observed in recent:
                    if number != frame_index and was_observed:
                        cv2.circle(
                            frame, (x, y), 4,
                            (255, 255, 0), -1, cv2.LINE_AA,
                        )

                if candidate is not None:
                    x, y, _confidence = candidate
                    cv2.circle(
                        frame,
                        (int(round(x)), int(round(y))),
                        max(9, dot_r + 5),
                        (0, 255, 0), 3, cv2.LINE_AA,
                    )
                elif estimate is not None:
                    x, y = estimate
                    # Hollow means it was NOT detected on this frame.
                    cv2.circle(
                        frame,
                        (int(round(x)), int(round(y))),
                        max(6, dot_r),
                        (0, 190, 255), 2, cv2.LINE_AA,
                    )

            # ---- shot flight paths (release -> end; one colour per shot).
            # Possession/dribble points before the release are not drawn.
            # Earlier shots are drawn at FADED_PATH_ALPHA (1.0 = full
            # strength); the latest shot in flight is drawn on top and alone
            # carries the ball marker dot.
            current = (
                only_shot if only_shot is not None
                else self._current_shot_index(shots, frame_index)
            )
            # Earlier shots are drawn on a copy that is blended in first;
            # the current shot is drawn afterwards, so the blend never dims
            # it (before 2026-12-19 it was dimmed to 1 - FADED_PATH_ALPHA).
            # Same line width for every shot; only the strength differs.
            drawn = []
            for i, shot in enumerate(shots):
                if only_shot is not None and i != only_shot:
                    continue
                points = self._flight_points(shot, frame_index)
                if points:
                    drawn.append((i == current, shot, points))

            past = [item for item in drawn if not item[0]]
            if past:
                faded = frame.copy()
                for _, shot, points in past:
                    self._draw_flight_path(
                        faded, points, shot.get("color", (0, 255, 0)), line_w,
                    )
                # Pixels with no earlier path are identical in both images,
                # so they are unchanged by the blend.
                cv2.addWeighted(
                    faded, self.FADED_PATH_ALPHA,
                    frame, 1 - self.FADED_PATH_ALPHA, 0, frame,
                )

            for is_current, shot, points in drawn:
                if not is_current:
                    continue
                color = shot.get("color", (0, 255, 0))
                self._draw_flight_path(frame, points, color, line_w)
                end = shot["end_frame"]
                if end is None or frame_index <= end:
                    cv2.circle(
                        frame,
                        (int(points[-1]["x"]), int(points[-1]["y"])),
                        dot_r,
                        color,
                        -1,
                    )

            chart = charts[chart_index] if chart_index is not None else None
            return canvas.compose(
                frame,
                empty_panel if chart is None else chart.at(frame_index),
                caption=caption_at(captions, frame_index),
                tag=(
                    None if only_shot is None
                    else "0.5x REPLAY" if canvas.name == "vertical"
                    else f"0.5x REPLAY   SHOT {shots[only_shot]['shot_number']}"
                ),
                title=(
                    None if chart_index is None
                    else f"SHOT {shots[chart_index]['shot_number']} OF {len(shots)}"
                ),
                verdict=None if chart is None else sequence_report["shots"][chart_index]["verdict"],
                stats=() if chart is None else stats[chart_index],
            )

        replays = self._replay_windows(shots, total_frames, fps)
        output_total = total_frames + self.REPLAY_REPEAT * sum(
            last - first + 1 for _, first, last in replays
        )
        written = 0
        last_image = None
        fade_frames = max(1, round(self.CROSSFADE_SECONDS * fps))

        def emit(image, repeat=1, fade_from=None, fade_at=0):
            """Write ``image``; ``fade_from`` blends out over ``fade_frames``."""
            nonlocal written, last_image
            for step in range(repeat):
                shown = image
                weight = (fade_at + step + 1) / (fade_frames + 1)
                if fade_from is not None and weight < 1:
                    shown = cv2.addWeighted(image, weight, fade_from, 1 - weight, 0)
                writer.write(shown)
                last_image = shown
                written += 1
            if progress_callback is not None and total_frames > 0 and written <= output_total:
                progress_callback(written, output_total)

        while True:
            success, frame = cap.read()
            if not success:
                break
            emit(annotate(frame, frame_index))
            frame_index += 1
        cap.release()
        main_frames = frame_index - 1

        # Slow-motion replays: read the source again instead of keeping
        # frames in memory (the server has 4 GB).
        for index, first, last in replays:
            replay = cv2.VideoCapture(video_path)
            replay.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            # Skip frame by frame: seeking is not exact for every codec.
            position = 0
            fade_from = last_image
            while position < first - 1 and replay.grab():
                position += 1
            while position < last:
                success, frame = replay.read()
                if not success:
                    break
                position += 1
                emit(annotate(frame, position, only_shot=index), self.REPLAY_REPEAT,
                     fade_from, (position - first) * self.REPLAY_REPEAT)
            replay.release()

        writer.release()
        self.layout_info = {
            "layout": canvas.name,
            "size": list(canvas.size),
            "video_rect": list(canvas.video),
            "main_frames": main_frames,
            "replay_frames": written - main_frames,
        }

        return output_path

    @classmethod
    def _replay_windows(cls, shots, total_frames, fps):
        """[(shot index, first, last)] source frames around each release."""
        windows = []
        for index, shot in enumerate(shots):
            release = shot.get("release_frame")
            if type(release) is not int or not 1 <= release <= total_frames:
                continue
            windows.append((
                index,
                max(1, release - round(cls.REPLAY_BEFORE_SECONDS * fps)),
                min(total_frames, release + round(cls.REPLAY_AFTER_SECONDS * fps)),
            ))
        return windows

    @staticmethod
    def _chart_shot_index(shots, frame_index):
        """The shot the chart shows: it changes halfway between the end of one
        shot and the start of the next one's release window."""
        chosen = None
        previous_end = None
        for index, shot in enumerate(shots):
            release = shot.get("release_frame")
            if type(release) is not int:
                continue
            if chosen is None or frame_index > (previous_end + release) // 2:
                chosen = index
            end = shot.get("end_frame")
            previous_end = end if type(end) is int else release
        return chosen

    # ------------------------------------------------------------------
    @classmethod
    def _draw_flight_path(cls, canvas, points, color, width_px):
        """Solid segments between observed points; dashed when either end
        is interpolated (estimated)."""
        links = [
            (
                (int(a["x"]), int(a["y"])),
                (int(b["x"]), int(b["y"])),
                bool(a.get("interpolated", False) or b.get("interpolated", False)),
            )
            for a, b in zip(points, points[1:])
        ]
        cls._draw_links(canvas, links, width_px, solid_color=color, dashed_color=color)

    @classmethod
    def _draw_links(cls, canvas, links, width_px, *, solid_color, dashed_color):
        """Draw (start, end, estimated) links. Consecutive estimated links
        form one dashed polyline, so the dash pattern continues across the
        short per-frame links instead of restarting (and looking solid)."""
        run = []

        def flush():
            if run:
                cls._draw_dashed_polyline(canvas, run, dashed_color, width_px)
                run.clear()

        for start, end, estimated in links:
            if estimated:
                if run and run[-1] != start:
                    flush()
                if not run:
                    run.append(start)
                run.append(end)
            else:
                flush()
                cv2.line(canvas, start, end, solid_color, width_px, cv2.LINE_AA)
        flush()

    @staticmethod
    def _dash_pattern(thickness):
        """Stroke lengths for a VISIBLE pattern of about 3.5w dash / 1.5w gap.

        Round anti-aliased caps add about w to every dash and take it from
        every gap, so the stroke is 2w on / 3w off (measured: w=3 shows
        ~11 px dashes and ~4 px gaps; w=5 ~17 / ~8)."""
        w = max(1, int(thickness))
        return 2 * w, 3 * w

    @classmethod
    def _draw_dashed_polyline(cls, canvas, points, color, thickness):
        dash_length, gap_length = cls._dash_pattern(thickness)
        period = dash_length + gap_length
        phase = 0.0                      # distance along the whole run
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            length = math.hypot(x1 - x0, y1 - y0)
            if length == 0:
                continue
            ux, uy = (x1 - x0) / length, (y1 - y0) / length
            pos = 0.0
            while pos < length:
                offset = phase % period
                if offset < dash_length:
                    step = min(dash_length - offset, length - pos)
                    p1 = (int(round(x0 + ux * pos)), int(round(y0 + uy * pos)))
                    p2 = (int(round(x0 + ux * (pos + step))),
                          int(round(y0 + uy * (pos + step))))
                    cv2.line(canvas, p1, p2, color, thickness, cv2.LINE_AA)
                else:
                    step = min(period - offset, length - pos)
                pos += step
                phase += step

    # ------------------------------------------------------------------
    @classmethod
    def _open_writer(cls, output_path, fps, width, height):
        """H.264 via an FFmpeg pipe; mp4v via OpenCV if FFmpeg is missing or
        the frame size is odd (yuv420p needs even width and height)."""
        if width % 2 == 0 and height % 2 == 0:
            try:
                import imageio_ffmpeg
                exe = imageio_ffmpeg.get_ffmpeg_exe()
            except (ImportError, OSError, RuntimeError):
                exe = None
            if exe:
                return _FfmpegH264Writer(
                    exe, output_path, fps, width, height,
                    crf=cls.RENDER_CRF, preset=cls.RENDER_PRESET,
                )
        print("RENDER WRITER: mp4v fallback", flush=True)
        return cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,                      # real fps of the input, never assumed
            (width, height),
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _short_ball_bridges(observations):
        # Offline visualization only; never used by ShotTracker.
        # False: solid observed link; True: dashed estimated link.
        estimated = {}
        link_is_estimated = {}
        ordered = sorted(observations.items())

        for (first, a), (last, b) in zip(ordered, ordered[1:]):
            gap = last - first
            if not 1 <= gap <= 4:
                continue

            distance = math.hypot(b[0] - a[0], b[1] - a[1])

            if gap == 1:
                if distance <= 70:
                    link_is_estimated[last] = False
                continue

            # No more than three unknown frames, and no fast jumps.
            if distance > min(90.0, 30.0 * gap):
                continue

            for offset in range(1, gap):
                fraction = offset / gap
                number = first + offset
                estimated[number] = (
                    a[0] + (b[0] - a[0]) * fraction,
                    a[1] + (b[1] - a[1]) * fraction,
                )
                link_is_estimated[number] = True

            link_is_estimated[last] = True

        return estimated, link_is_estimated

    @staticmethod
    def _display_point(x, y, source_width, source_height, degrees):
        if degrees == 90:
            return source_height - 1 - y, x
        if degrees == 180:
            return source_width - 1 - x, source_height - 1 - y
        if degrees == 270:
            return y, source_width - 1 - x
        return x, y

    @classmethod
    def _display_pose(cls, pose_frame, source_width, source_height, degrees):
        if not degrees:
            return pose_frame

        displayed = dict(pose_frame)
        for name in POSE_POINTS:
            point = pose_frame.get(name)
            if not isinstance(point, dict):
                continue
            if "x" not in point or "y" not in point:
                continue
            x, y = cls._display_point(
                point["x"], point["y"],
                source_width, source_height, degrees,
            )
            displayed[name] = {**point, "x": x, "y": y}
        return displayed

    @staticmethod
    def _draw_dashed_line(
        frame,
        start,
        end,
        color,
        thickness,
        dash_length=None,
        gap_length=None,
    ):
        default_dash, default_gap = ShootingAnalysisRenderer._dash_pattern(thickness)
        dash_length = default_dash if dash_length is None else dash_length
        gap_length = default_gap if gap_length is None else gap_length
        dx = end[0] - start[0]
        dy = end[1] - start[1]

        distance = math.hypot(dx, dy)

        if distance == 0:
            return

        ux = dx / distance
        uy = dy / distance

        position = 0.0

        while position < distance:
            segment_end = min(
                position + dash_length,
                distance,
            )

            p1 = (
                int(round(start[0] + ux * position)),
                int(round(start[1] + uy * position)),
            )

            p2 = (
                int(round(start[0] + ux * segment_end)),
                int(round(start[1] + uy * segment_end)),
            )

            cv2.line(
                frame,
                p1,
                p2,
                color,
                thickness,
                cv2.LINE_AA,
            )

            position += dash_length + gap_length

    @staticmethod
    def _draw_skeleton(frame, pose, scale, arm=None):
        """Thin limbs between visible landmarks only. The shooting side uses
        the chart's joint colours, the other side is neutral."""
        thin = max(1, int(round(2 * scale)))
        points = {}
        for name in POSE_POINTS:
            xy = _visible_xy(pose, name)
            if xy is not None:
                points[name] = (int(round(xy[0])), int(round(xy[1])))
        side = arm if arm in ("left", "right") else "right"
        other = "left" if side == "right" else "right"

        limbs = [(a, b, OFF_SIDE_COLOR) for a, b in CROSS_LIMBS]
        limbs += [(f"{other}_{a}", f"{other}_{b}", OFF_SIDE_COLOR) for a, b, _ in SIDE_LIMBS]
        limbs += [(f"{side}_{a}", f"{side}_{b}", JOINT_COLORS[c]) for a, b, c in SIDE_LIMBS]
        limbs = [limb for limb in limbs if limb[0] in points and limb[1] in points]
        for a, b, _ in limbs:       # dark edge: readable on light backgrounds
            cv2.line(frame, points[a], points[b], OUTLINE_COLOR, thin + 2, cv2.LINE_AA)
        for a, b, color in limbs:
            cv2.line(frame, points[a], points[b], color, thin, cv2.LINE_AA)
        for joint, color in JOINT_COLORS.items():
            point = points.get(f"{side}_{joint}")
            if point is not None:
                cv2.circle(frame, point, thin + 2, OUTLINE_COLOR, -1, cv2.LINE_AA)
                cv2.circle(frame, point, thin + 1, color, -1, cv2.LINE_AA)


class _FfmpegH264Writer:
    """Minimal cv2.VideoWriter stand-in: BGR frames -> libx264 yuv420p MP4."""

    def __init__(self, exe, output_path, fps, width, height, *, crf, preset):
        self.size = (int(width), int(height))
        self._log = tempfile.TemporaryFile()
        command = [
            exe, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.size[0]}x{self.size[1]}",
            "-framerate", repr(float(fps)),   # real fps of the input
            "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-preset", str(preset),
            "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(output_path),
        ]
        self._proc = subprocess.Popen(
            command, stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=self._log,
        )
        self._closed = False

    def write(self, frame):
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            raise ValueError("Frame size differs from the writer size")
        try:
            self._proc.stdin.write(frame.tobytes())
        except (BrokenPipeError, OSError):
            self._fail()

    def release(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        code = self._proc.wait()
        self._log.close()
        if code != 0:
            raise RuntimeError(f"FFmpeg render encoder failed (exit {code})")

    def _fail(self):
        self._closed = True
        self._proc.kill()
        self._proc.wait()
        self._log.close()
        raise RuntimeError("FFmpeg render encoder stopped early")

    def __del__(self):
        # Never leave an encoder process behind if rendering raised.
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.kill()
