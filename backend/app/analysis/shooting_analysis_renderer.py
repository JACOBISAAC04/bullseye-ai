import math
import os
import subprocess
import tempfile

import cv2
import json
from collections import deque
from pathlib import Path


WHITE = (255, 255, 255)
SKELETON_COLOR = (255, 0, 220)      # bright magenta -- won't be confused
                                     # with any shot trajectory color
JOINT_COLOR = (255, 255, 255)
SUMMARY_BOX_BORDER = (0, 255, 255)  # cyan border for persistent shot cards

# (a, b) keypoint pairs to draw as skeleton lines. Covers both arms/legs
# regardless of which side is shooting, so the full body is always visible.
SKELETON_CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]


class ShootingAnalysisRenderer:

    # How long release and follow-through stats stay on screen after the
    # instant they're captured, instead of vanishing after a single frame.
    HOLD_SECONDS = 1.5

    # Strength of earlier shots' flight paths once a later shot is in flight.
    # 1.0 = no fading: past shots stay at full strength, each in its own
    # colour; the current shot is marked by its ball marker dot and is drawn
    # on top (owner, 2026-12-21; 0.35 until 2026-12-19, then 0.6).
    FADED_PATH_ALPHA = 1.0
    # Rendered frames are piped straight to FFmpeg (libx264) when it is
    # available, so the video is compressed once instead of mp4v + H.264.
    RENDER_CRF = 20
    RENDER_PRESET = "veryfast"

    # Bottom strip kept free of overlays: browser video controls (about
    # 48 CSS px) cover ~13-18 % of a video shown 270-360 px tall.
    CONTROLS_SAFE_FRACTION = 0.18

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
    ):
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

        writer = self._open_writer(output_path, fps, width, height)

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

        hold_frames = int(round(self.HOLD_SECONDS * fps))

        pixels_per_meter = metrics_result.get("pixels_per_meter")

        # Built once, up front -- not per frame -- since metrics for every
        # shot are already fully computed before rendering starts.
        shot_summaries = [
            self._build_shot_summary(
                shot,
                metric_shots[i] if i < len(metric_shots) else {},
                pixels_per_meter
            )
            for i, shot in enumerate(shots)
        ]

        # everything scales with video height so 432p and 937p look alike
        scale = min(max(height / 720.0, 0.6), 1.6)
        line_w = max(2, int(round(3 * scale)))
        dot_r = max(4, int(round(6 * scale)))

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_index = 1

        while True:
            success, frame = cap.read()
            if not success:
                break

            # Rotate the image BEFORE drawing so labels stay readable.
            if render_rotation == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif render_rotation == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif render_rotation == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            # ---- active phase (for the info panel)
            shot_idx, phase = self._active_phase(shots, frame_index, hold_frames)

            # ---- skeleton overlay (no angle numbers on the body; the panel
            # and the release cards show the measured angles)
            if pose_frames and frame_index - 1 < len(pose_frames):
                pose_frame = pose_frames[frame_index - 1]
                if pose_frame.get("pose_detected"):
                    self._draw_skeleton(
                        frame,
                        self._display_pose(
                            pose_frame, source_width,
                            source_height, render_rotation,
                        ),
                        scale,
                    )

            # ---- optional rim debug box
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
                    cv2.rectangle(
                        frame,
                        (int(rx - rw / 2), int(ry - rh / 2)),
                        (int(rx + rw / 2), int(ry + rh / 2)),
                        (0, 255, 255),
                        max(1, line_w - 1),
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
            current = self._current_shot_index(shots, frame_index)
            # Earlier shots are drawn on a copy that is blended in first;
            # the current shot is drawn afterwards, so the blend never dims
            # it (before 2026-12-19 it was dimmed to 1 - FADED_PATH_ALPHA).
            # Same line width for every shot; only the strength differs.
            drawn = []
            for i, shot in enumerate(shots):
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

            lines = ["BULLSEYE"]

            if not shots and observed_balls:
                lines.append("Ball candidates (unverified)")
                if estimated_balls:
                    lines.append("Amber dashed = estimated")


            if shot_idx is not None:
                shot = shots[shot_idx]
                arm = shot.get("arm", "?")
                label = f"Shot {shot['shot_number']} ({arm}) | {phase}"
                metric_lines = []

                if shot_idx < len(metric_shots):
                    m = metric_shots[shot_idx]
                    data = m.get("shooting_metrics", m)
                    metric_lines = self._metric_lines(data, phase)
                    # The angles are measured at one frame and held on the
                    # panel, so say which frame (1-based source frame).
                    measured = self._measurement_frame(data, phase)
                    if metric_lines and measured is not None:
                        label += f" @ f{measured}"

                lines.append(label)
                lines += metric_lines

            panel_rect = self._draw_panel(frame, lines, scale, height)

            completed_summaries = [
                shot_summaries[i]
                for i, shot in enumerate(shots)
                if shot.get("end_frame") is not None
                and frame_index >= shot["end_frame"]
            ]

            if completed_summaries:
                self._draw_summary_boxes(
                    frame, completed_summaries, scale, width, avoid=panel_rect,
                )

            writer.write(frame)
            if (
                progress_callback is not None
                and total_frames > 0
                and frame_index <= total_frames
            ):
                progress_callback(frame_index, total_frames)
            frame_index += 1

        cap.release()
        writer.release()

        return output_path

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
        joint_names = {
            name
            for pair in SKELETON_CONNECTIONS
            for name in pair
        }
        for name in joint_names:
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
    def _draw_skeleton(frame, pose_frame, scale):

        line_w = max(1, int(round(2 * scale)))
        joint_r = max(2, int(round(3 * scale)))

        for a_key, b_key in SKELETON_CONNECTIONS:
            a = pose_frame.get(a_key)
            b = pose_frame.get(b_key)

            if a is None or b is None:
                continue

            cv2.line(
                frame,
                (int(a["x"]), int(a["y"])),
                (int(b["x"]), int(b["y"])),
                SKELETON_COLOR,
                line_w,
                cv2.LINE_AA,
            )

        joint_keys = {
            key
            for pair in SKELETON_CONNECTIONS
            for key in pair
        }

        for key in joint_keys:
            point = pose_frame.get(key)
            if point is None:
                continue

            cv2.circle(
                frame,
                (int(point["x"]), int(point["y"])),
                joint_r,
                JOINT_COLOR,
                -1,
                cv2.LINE_AA,
            )


    @staticmethod
    def _active_phase(shots, frame_index, hold_frames=0):
        """Returns (shot_index, phase) for the given frame. RELEASE and
        FOLLOW-THROUGH are single-instant events (the exact release frame,
        the exact frame the flight ends) but their stats are useful to read,
        so each gets held on screen for `hold_frames` instead of appearing
        for one frame and vanishing. The follow-through hold also extends
        past the shot's own end_frame into the gap before the next shot,
        capped so it never overlaps that next shot's own display."""

        for idx, shot in enumerate(shots):
            s = shot.get("start_frame")
            r = shot.get("release_frame")
            e = shot.get("end_frame")

            if s is None:
                continue

            next_start = (
                shots[idx + 1].get("start_frame")
                if idx + 1 < len(shots)
                else None
            )

            release_end = None
            if r is not None:
                release_end = r + hold_frames
                if e is not None:
                    release_end = min(release_end, e)

            tail_end = None
            if e is not None:
                tail_end = e + hold_frames
                if next_start is not None:
                    tail_end = min(tail_end, next_start - 1)

            if r is not None and s <= frame_index < r:
                return idx, "SET"

            if release_end is not None and r <= frame_index <= release_end:
                return idx, "RELEASE"

            if (
                e is not None
                and release_end is not None
                and release_end < frame_index < e
            ):
                return idx, "FLIGHT"

            if e is not None and tail_end is not None and e <= frame_index <= tail_end:
                return idx, "FOLLOW-THROUGH"

        return None, None

    @staticmethod
    def _measurement_frame(data, phase):
        """1-based source frame the panel's angles for ``phase`` come from:
        the release angle frame (end of the release window) for RELEASE, the
        set / follow-through frame otherwise. None for FLIGHT or if unknown."""
        key = {"SET": "set", "RELEASE": "release",
               "FOLLOW-THROUGH": "follow_through"}.get(phase)
        if key is None:
            return None
        d = data.get(key) or {}
        frame = d.get("angle_frame") if key == "release" else None
        if frame is None:
            frame = d.get("frame")
        return frame if type(frame) is int and frame >= 1 else None

    @staticmethod
    def _metric_lines(data, phase):
        def fmt(label, value, spec):
            return None if value is None else f"{label}: {value:{spec}}"

        out = []

        if phase == "SET":
            d = data.get("set", {})
            out += [fmt("Elbow", d.get("elbow_angle"), ".1f"),
                    fmt("Hip", d.get("hip_angle"), ".1f"),
                    fmt("Knee", d.get("knee_angle"), ".1f")]

        elif phase == "RELEASE":
            d = data.get("release", {})
            out += [fmt("Elbow", d.get("elbow_angle"), ".1f"),
                    fmt("Hip", d.get("hip_angle"), ".1f"),
                    fmt("Knee", d.get("knee_angle"), ".1f"),
                    fmt("Extension", d.get("arm_extension_ratio"), ".3f"),
                    fmt("Velocity (estimated)", d.get("ball_velocity_meters_per_second"), ".2f")]
            if out and out[-1] is not None:
                out[-1] += " m/s"

        elif phase == "FLIGHT":
            d = data.get("trajectory", {})
            avg = fmt("Avg velocity (estimated)", d.get("average_velocity_meters_per_second"), ".2f")
            peak = fmt("Peak velocity (estimated)", d.get("peak_velocity_meters_per_second"), ".2f")
            out += [
                (avg + " m/s") if avg else None,
                (peak + " m/s") if peak else None,
            ]

        elif phase == "FOLLOW-THROUGH":
            d = data.get("follow_through", {})
            out += [fmt("Elbow", d.get("elbow_angle"), ".1f"),
                    fmt("Hip", d.get("hip_angle"), ".1f"),
                    fmt("Knee", d.get("knee_angle"), ".1f"),
                    fmt("Extension", d.get("arm_extension_ratio"), ".3f")]

        return [line for line in out if line]

    @staticmethod
    def _build_shot_summary(shot, metrics, pixels_per_meter=None):
        """Cache release metrics for an easy-to-read two-column shot card.

        The raw metric values and underlying shot tracking are untouched.
        Missing measurements remain absent rather than being invented.
        """
        release = metrics.get("release", {}) if metrics else {}
        return {
            "title": f"Shot {shot['shot_number']}  /  {str(shot.get('arm', '?')).title()}",
            "elbow": release.get("elbow_angle"),
            "hip": release.get("hip_angle"),
            "knee": release.get("knee_angle"),
            "speed": release.get("ball_velocity_meters_per_second"),
            "color": shot.get("color", (0, 255, 0)),
        }

    @staticmethod
    def _put_fitted_text(
        frame, text, x, baseline, available_width, font_size,
        color, min_font_size=0.32,
    ):
        """Draw light, anti-aliased text without overflowing its column."""
        if not text or available_width < 5:
            return
        font = cv2.FONT_HERSHEY_SIMPLEX
        desired_width = cv2.getTextSize(text, font, font_size, 1)[0][0]
        if desired_width > available_width:
            font_size = max(
                min_font_size,
                font_size * available_width / desired_width,
            )
        # Stop rather than paint text into a neighboring column.
        if cv2.getTextSize(text, font, font_size, 1)[0][0] > available_width:
            return
        cv2.putText(
            frame, text, (int(x), int(baseline)), font,
            font_size, color, 1, cv2.LINE_AA,
        )

    @staticmethod
    def _draw_summary_boxes(frame, summaries, scale, width, avoid=None):
        """Persistent, roomy two-column release cards in the upper-right.

        432p cards are ~226px wide. They display angles in two short rows,
        with speed on a separate row only when that metric is available.
        ``avoid`` is the info panel's rectangle; on narrow (portrait) video,
        where the card column overlaps it horizontally, cards stop above it.
        """
        ui = max(1.0, scale)
        h = frame.shape[0]
        margin = max(10, int(round(12 * ui)))
        gap = max(7, int(round(8 * ui)))
        card_width = min(int(round(226 * ui)), width - 2 * margin)
        if card_width < 120:
            return

        title_fs = 0.48 * ui
        body_fs = 0.46 * ui

        y = max(10, int(round(12 * ui)))
        x1 = width - margin
        x0 = x1 - card_width
        bottom = h - margin
        if avoid is not None and x0 < avoid[2] + gap:
            bottom = min(bottom, avoid[1] - gap)

        for summary in summaries:
            has_speed = summary.get("speed") is not None
            card_height = int(round((111 if has_speed else 82) * ui))
            y1 = y + card_height

            # Avoid covering the info panel / extending below the frame.
            if y1 > bottom:
                break

            roi = frame[y:y1, x0:x1]
            dark = roi.copy()
            dark[:] = (16, 19, 22)
            cv2.addWeighted(dark, 0.89, roi, 0.11, 0, roi)

            # Subtle gray edge, plus a short accent keyed to the shot path.
            cv2.rectangle(
                frame, (x0, y), (x1 - 1, y1 - 1),
                (91, 99, 105), 1, cv2.LINE_AA,
            )
            raw_color = summary.get("color", (0, 255, 0))
            if isinstance(raw_color, (list, tuple)) and len(raw_color) >= 3:
                accent = tuple(int(max(0, min(255, channel))) for channel in raw_color[:3])
            else:
                accent = (0, 190, 120)

            cv2.line(
                frame,
                (x0 + int(round(11 * ui)), y + int(round(8 * ui))),
                (x0 + int(round(11 * ui)), y + int(round(23 * ui))),
                accent, max(2, int(round(2 * ui))), cv2.LINE_AA,
            )

            pad = int(round(23 * ui))
            right_pad = int(round(12 * ui))
            col_gap = int(round(8 * ui))
            body_left = x0 + int(round(13 * ui))
            body_width = card_width - int(round(26 * ui))
            col_width = (body_width - col_gap) // 2
            col_right = body_left + col_width + col_gap

            ShootingAnalysisRenderer._put_fitted_text(
                frame,
                summary["title"],
                x0 + pad,
                y + int(round(21 * ui)),
                card_width - pad - right_pad,
                title_fs,
                (238, 240, 242),
            )

            divider_y = y + int(round(29 * ui))
            cv2.line(
                frame, (body_left, divider_y),
                (x1 - int(round(13 * ui)), divider_y),
                (65, 72, 77), 1, cv2.LINE_AA,
            )

            def angle_text(label, value):
                return f"{label} {value:.0f}" if value is not None else None

            first_row = y + int(round(49 * ui))
            second_row = y + int(round(72 * ui))
            body_color = (225, 230, 233)

            for label, value, xx, baseline in (
                ("Elbow", summary.get("elbow"), body_left, first_row),
                ("Hip", summary.get("hip"), col_right, first_row),
                ("Knee", summary.get("knee"), body_left, second_row),
            ):
                text = angle_text(label, value)
                if text is not None:
                    ShootingAnalysisRenderer._put_fitted_text(
                        frame, text, xx, baseline, col_width, body_fs,
                        body_color,
                    )

            if has_speed:
                ShootingAnalysisRenderer._put_fitted_text(
                    frame,
                    f"Speed {summary['speed']:.2f} m/s",
                    body_left,
                    y + int(round(96 * ui)),
                    body_width,
                    body_fs,
                    body_color,
                )

            y = y1 + gap

    @staticmethod
    def _draw_panel(frame, lines, scale, height):
        """Lower-left info panel above the video-controls strip; returns its
        (x0, y0, x1, y1) or None."""
        if not lines:
            return None

        font = cv2.FONT_HERSHEY_SIMPLEX
        ui = max(1.0, scale)
        title_size = 0.49 * ui
        text_size = 0.46 * ui
        line_h = int(round(22 * ui))
        pad_x = int(round(12 * ui))
        pad_y = int(round(11 * ui))
        margin = int(round(12 * ui))
        width = frame.shape[1]

        max_w = min(int(round(350 * ui)), width - 2 * margin)
        available_text_w = max_w - 2 * pad_x

        sizes = []
        widest = 0
        for i, text in enumerate(lines):
            font_size = title_size if i == 0 else text_size
            tw = cv2.getTextSize(text, font, font_size, 1)[0][0]
            if tw > available_text_w:
                font_size *= available_text_w / tw
            sizes.append(font_size)
            widest = max(
                widest,
                cv2.getTextSize(text, font, font_size, 1)[0][0],
            )

        panel_w = min(max_w, widest + 2 * pad_x)
        panel_h = line_h * len(lines) + 2 * pad_y

        # Lower-left, lifted above the strip a browser's video controls
        # cover. Not top-left: in side-view clips the hoop is often there.
        x0 = margin
        x1 = min(width - 1, x0 + panel_w)
        y1 = height - max(
            margin,
            int(round(ShootingAnalysisRenderer.CONTROLS_SAFE_FRACTION * height)),
        )
        y0 = max(0, y1 - panel_h)
        if y0 >= y1 or x0 >= x1:
            return None

        roi = frame[y0:y1, x0:x1]
        dark = roi.copy()
        dark[:] = (16, 19, 22)
        cv2.addWeighted(dark, 0.88, roi, 0.12, 0, roi)
        cv2.rectangle(
            frame, (x0, y0), (x1, y1),
            (88, 94, 99), 1, cv2.LINE_AA,
        )

        for i, (text, font_size) in enumerate(zip(lines, sizes)):
            baseline = y0 + pad_y + (i + 1) * line_h - int(round(5 * ui))
            color = (235, 238, 242) if i == 0 else (226, 231, 234)
            cv2.putText(
                frame, text, (x0 + pad_x, baseline),
                font, font_size, color, 1, cv2.LINE_AA,
            )

        return (x0, y0, x1, y1)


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
