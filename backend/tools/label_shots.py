"""Keyboard-driven labelling tool for M1 shot ground truth.

Run from ``backend/``::

    python -m tools.label_shots path/to/clips/video3.mp4
    python -m tools.label_shots path/to/clips/video3.mp4 --resume
    python -m tools.label_shots path/to/clips/player2.mp4 --resume --rotate 90

``--rotate`` (degrees clockwise) only changes the display, for phone video
stored sideways; frame numbers and the clip hash are unchanged.

Labels are written to ``eval/labels/<clip_id>.shots.json`` (format in
``tools/shot_labels.py``). Without ``--resume`` an existing label file is never
touched. Press ``h`` in the window for the key list.

All frames are decoded once at start-up, so the frame number shown is the
1-based count of decoded frames (the same counting the pipeline uses), not a
container seek position.
"""

from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path
from typing import Callable

from tools.shot_labels import (
    ARMS,
    DEFAULT_LABELS_DIR,
    label_path,
    load_label_document,
    new_label_document,
    save_label_document,
    sha256_file,
    utc_now,
    validate_clip_id,
    upgrade_to_current,
    validate_label_document,
)

logger = logging.getLogger(__name__)

MARK_FIELDS = {"s": "start_frame", "t": "set_frame", "r": "release_frame", "e": "end_frame",
               "f": "follow_through_frame"}
JUMP_FIELDS = {"1": "start_frame", "2": "set_frame", "3": "release_frame", "4": "end_frame",
               "5": "follow_through_frame"}
OUTCOME_KEYS = {"m": "made", "x": "missed", "u": "unknown"}
ARM_KEYS = {"L": "left", "R": "right"}
ROTATIONS = (0, 90, 180, 270)

# cv2.waitKeyEx codes: Windows first, then GTK.
KEY_LEFT = {0x250000, 65361}
KEY_RIGHT = {0x270000, 65363}
KEY_DELETE = {0x2E0000, 65535, 8}
KEY_HOME = {0x240000, 65360}
KEY_END = {0x230000, 65367}
KEY_ESCAPE = 27

HELP_LINES = (
    "a/d or arrows: -1/+1 frame   A/D: -10/+10   Home/End: first/last   space: play/pause",
    "n: new shot   [ / ]: previous/next shot   Del (twice): delete current shot",
    "s: start   t: set   r: release   e: end   f: follow-through (at the current frame)",
    "c: clear set   C: clear follow-through   1-5: jump to start/set/release/end/follow-through",
    "m: made   x: missed   u: unknown   v: toggle rim visible   L/R: left/right arm",
    "w: save   q or Esc: quit (twice if unsaved)   h: toggle this help",
)


def _blank_shot(arm: str) -> dict:
    return {
        "start_frame": None,
        "set_frame": None,
        "release_frame": None,
        "end_frame": None,
        "follow_through_frame": None,
        "outcome": "unknown",
        "arm": arm,
        "rim_visible": False,
        "notes": "",
    }


def shot_order_problem(shot: dict) -> str | None:
    """Return a short problem description for a (possibly partial) shot."""
    order = [shot[name] for name in ("start_frame", "set_frame", "release_frame", "end_frame")]
    marked = [value for value in order if value is not None]
    if marked != sorted(marked):
        return "marks out of order (need start <= set <= release <= end)"
    if shot["start_frame"] is not None and shot["start_frame"] == shot["end_frame"]:
        return "start and end on the same frame"
    follow, release = shot.get("follow_through_frame"), shot["release_frame"]
    if follow is not None and release is not None and follow <= release:
        return "follow-through must be after release"
    return None


def shot_missing_marks(shot: dict) -> list[str]:
    return [name for name in ("start_frame", "release_frame", "end_frame") if shot[name] is None]


class LabelSession:
    """Labelling state and key handling, independent of any window."""

    def __init__(
        self,
        document: dict,
        output_path: Path,
        *,
        overwrite_existing: bool,
        save: Callable[..., Path] = save_label_document,
    ) -> None:
        # Editing always saves the current schema (1.0 files gain a null follow-through).
        document = upgrade_to_current(document)
        self.document = copy.deepcopy(document)
        self.total_frames = document["total_frames"]
        self.output_path = Path(output_path)
        self._may_overwrite = overwrite_existing
        self._save = save
        self.shots: list[dict] = [
            {key: value for key, value in shot.items() if key != "shot_number"}
            for shot in document["shots"]
        ]
        self.current: int | None = 0 if self.shots else None
        self.frame = self.shots[0]["start_frame"] if self.shots else 1
        self.playing = False
        self.show_help = False
        self.dirty = False
        self.message = "press h for help"
        self._pending: str | None = None

    # ----- navigation -------------------------------------------------
    def goto(self, frame: int) -> None:
        self.frame = min(max(1, frame), self.total_frames)

    def step(self, delta: int) -> None:
        self.goto(self.frame + delta)

    def current_shot(self) -> dict | None:
        return None if self.current is None else self.shots[self.current]

    def select(self, delta: int) -> None:
        if not self.shots:
            self.message = "no shots yet: press n"
            return
        self.current = 0 if self.current is None else (self.current + delta) % len(self.shots)
        start = self.shots[self.current]["start_frame"]
        if start is not None:
            self.goto(start)
        self.message = f"shot {self.current + 1} of {len(self.shots)}"

    # ----- editing ----------------------------------------------------
    def new_shot(self) -> None:
        arm = self.shots[self.current]["arm"] if self.current is not None else "right"
        self.shots.append(_blank_shot(arm))
        self.current = len(self.shots) - 1
        self.dirty = True
        self.message = f"new shot {self.current + 1}: mark s / r / e"

    def mark(self, field: str) -> None:
        if self.current is None:
            if field != "start_frame":
                self.message = "press n (or s) to start a shot first"
                return
            self.new_shot()
        shot = self.shots[self.current]
        shot[field] = self.frame
        self.dirty = True
        problem = shot_order_problem(shot)
        label = field.removesuffix("_frame")
        self.message = f"{label} = {self.frame}" + (f"  WARNING: {problem}" if problem else "")

    def clear_follow_through(self) -> None:
        shot = self.current_shot()
        if shot is not None:
            shot["follow_through_frame"] = None
            self.dirty = True
            self.message = "follow-through cleared"

    def clear_set(self) -> None:
        shot = self.current_shot()
        if shot is not None:
            shot["set_frame"] = None
            self.dirty = True
            self.message = "set point cleared (unknown)"

    def jump(self, field: str) -> None:
        shot = self.current_shot()
        if shot is None or shot[field] is None:
            self.message = f"{field.removesuffix('_frame')} not marked"
            return
        self.goto(shot[field])

    def set_outcome(self, outcome: str) -> None:
        shot = self.current_shot()
        if shot is None:
            self.message = "no current shot"
            return
        shot["outcome"] = outcome
        if outcome != "unknown":
            shot["rim_visible"] = True
        self.dirty = True
        self.message = f"outcome = {outcome}"

    def toggle_rim(self) -> None:
        shot = self.current_shot()
        if shot is None:
            self.message = "no current shot"
            return
        shot["rim_visible"] = not shot["rim_visible"]
        if not shot["rim_visible"]:
            shot["outcome"] = "unknown"
        self.dirty = True
        self.message = f"rim visible = {shot['rim_visible']}" + ("" if shot["rim_visible"] else " (outcome unknown)")

    def set_arm(self, arm: str) -> None:
        if arm not in ARMS:
            raise ValueError("arm must be left or right")
        shot = self.current_shot()
        if shot is None:
            self.message = "no current shot"
            return
        shot["arm"] = arm
        self.dirty = True
        self.message = f"arm = {arm}"

    def delete_current(self, *, confirmed: bool) -> None:
        if self.current is None:
            self.message = "no current shot"
            return
        if not confirmed:
            self._pending = "delete"
            self.message = f"press Del again to delete shot {self.current + 1}"
            return
        del self.shots[self.current]
        self.current = (min(self.current, len(self.shots) - 1)) if self.shots else None
        self.dirty = True
        self.message = "shot deleted"

    # ----- output -----------------------------------------------------
    def to_document(self) -> dict:
        """Return a validated document; raises ``ValueError`` if not savable."""
        for index, shot in enumerate(self.shots, start=1):
            missing = shot_missing_marks(shot)
            if missing:
                raise ValueError(f"shot {index}: mark {', '.join(m.removesuffix('_frame') for m in missing)}")
        ordered = sorted(self.shots, key=lambda shot: shot["start_frame"])
        document = copy.deepcopy(self.document)
        document["shots"] = [{"shot_number": n, **shot} for n, shot in enumerate(ordered, start=1)]
        document["labelled_at_utc"] = utc_now()
        return validate_label_document(document)

    def save(self) -> bool:
        try:
            document = self.to_document()
            self._save(self.output_path, document, overwrite=self._may_overwrite)
        except (ValueError, OSError) as error:
            self.message = f"NOT SAVED: {error}"
            return False
        # Re-order the working list to match what was saved.
        current = self.current_shot()
        self.shots.sort(key=lambda shot: shot["start_frame"])
        if current is not None:
            self.current = next(i for i, shot in enumerate(self.shots) if shot is current)
        self._may_overwrite = True  # the file is now ours
        self.dirty = False
        self.message = f"saved {len(self.shots)} shots to {self.output_path}"
        return True

    # ----- keys -------------------------------------------------------
    def handle_key(self, key: int) -> bool:
        """Apply one key press. Returns ``True`` when the tool should exit."""
        if key < 0:
            return False
        pending, self._pending = self._pending, None
        char = chr(key) if 32 <= key < 127 else ""
        if key in KEY_DELETE:
            self.delete_current(confirmed=pending == "delete")
            return False
        if char == "q" or key == KEY_ESCAPE:
            if not self.dirty or pending == "quit":
                return True
            self._pending = "quit"
            self.message = "unsaved changes: w to save, q again to quit without saving"
            return False
        if key in KEY_LEFT or char == "a":
            self.step(-1)
        elif key in KEY_RIGHT or char == "d":
            self.step(1)
        elif char == "A":
            self.step(-10)
        elif char == "D":
            self.step(10)
        elif key in KEY_HOME:
            self.goto(1)
        elif key in KEY_END:
            self.goto(self.total_frames)
        elif char == " ":
            self.playing = not self.playing
        elif char == "n":
            self.new_shot()
        elif char == "[":
            self.select(-1)
        elif char == "]":
            self.select(1)
        elif char in MARK_FIELDS:
            self.mark(MARK_FIELDS[char])
        elif char in JUMP_FIELDS:
            self.jump(JUMP_FIELDS[char])
        elif char == "c":
            self.clear_set()
        elif char == "C":
            self.clear_follow_through()
        elif char in OUTCOME_KEYS:
            self.set_outcome(OUTCOME_KEYS[char])
        elif char in ARM_KEYS:
            self.set_arm(ARM_KEYS[char])
        elif char == "v":
            self.toggle_rim()
        elif char == "w":
            self.save()
        elif char == "h":
            self.show_help = not self.show_help
        return False

    def advance_playback(self) -> None:
        if self.playing:
            if self.frame >= self.total_frames:
                self.playing = False
            else:
                self.step(1)


# ----- video and window (OpenCV) --------------------------------------
class FrameStore:
    """All frames of a clip, decoded once and kept as JPEG bytes.

    ``rotate`` (0, 90, 180 or 270 degrees clockwise) only changes how frames
    are displayed, e.g. for phone video stored sideways; frame numbers and
    the clip hash are unaffected.
    """

    def __init__(self, video_path: Path, max_width: int = 1280, rotate: int = 0, max_height: int = 860) -> None:
        import cv2

        if type(rotate) is not int or rotate not in ROTATIONS:
            raise ValueError("rotate must be 0, 90, 180 or 270")
        rotation_code = {
            90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE,
        }.get(rotate)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise ValueError(f"cannot open video {video_path}")
        self.fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
        container_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self._frames: list[bytes] = []
        try:
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if rotation_code is not None:
                    image = cv2.rotate(image, rotation_code)
                height, width = image.shape[:2]
                scale = min(1.0, max_width / width, max_height / height)
                if scale < 1.0:
                    image = cv2.resize(
                        image,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise ValueError("could not buffer a decoded frame")
                self._frames.append(encoded.tobytes())
                if len(self._frames) % 200 == 0:
                    logger.info("decoded %d frames", len(self._frames))
        finally:
            capture.release()
        if not self._frames:
            raise ValueError(f"no frames decoded from {video_path}")
        if container_count and container_count != len(self._frames):
            logger.warning(
                "container reports %d frames but %d were decoded; using %d",
                container_count,
                len(self._frames),
                len(self._frames),
            )

    def __len__(self) -> int:
        return len(self._frames)

    def image(self, frame: int):
        import cv2
        import numpy as np

        return cv2.imdecode(np.frombuffer(self._frames[frame - 1], dtype=np.uint8), cv2.IMREAD_COLOR)


def _shot_summary(index: int, shot: dict) -> str:
    def fmt(value):
        return "-" if value is None else str(value)

    rim = "rim" if shot["rim_visible"] else "no-rim"
    return (
        f"#{index} s{fmt(shot['start_frame'])} t{fmt(shot['set_frame'])} "
        f"r{fmt(shot['release_frame'])} e{fmt(shot['end_frame'])} f{fmt(shot.get('follow_through_frame'))} "
        f"{shot['outcome']} {shot['arm']} {rim}"
    )


def render(session: LabelSession, image, fps: float):
    """Compose the frame with header, timeline and status strips."""
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    header = np.full((54, width, 3), 32, dtype=np.uint8)
    title = f"frame {session.frame}/{session.total_frames}  t={(session.frame - 1) / fps:6.2f}s"
    if session.playing:
        title += "  PLAYING"
    if session.dirty:
        title += "  *unsaved*"
    cv2.putText(header, title, (8, 22), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    shot = session.current_shot()
    line = "no current shot (n = new)" if shot is None else _shot_summary(session.current + 1, shot)
    problem = None if shot is None else shot_order_problem(shot)
    cv2.putText(header, line, (8, 45), font, 0.55, (0, 0, 255) if problem else (120, 220, 255), 1, cv2.LINE_AA)

    timeline = np.full((34, width, 3), 48, dtype=np.uint8)

    def x_of(frame: int) -> int:
        return round((frame - 1) / max(1, session.total_frames - 1) * (width - 1))

    for index, item in enumerate(session.shots):
        colour = (0, 200, 255) if index == session.current else (0, 140, 0)
        if item["start_frame"] is not None and item["end_frame"] is not None:
            cv2.rectangle(timeline, (x_of(item["start_frame"]), 8), (x_of(item["end_frame"]), 26), colour, -1)
        for field, tick in (("set_frame", (255, 255, 0)), ("release_frame", (0, 0, 255))):
            if item[field] is not None:
                cv2.line(timeline, (x_of(item[field]), 2), (x_of(item[field]), 32), tick, 2)
        for field in ("start_frame", "end_frame"):
            if item[field] is not None:
                cv2.line(timeline, (x_of(item[field]), 4), (x_of(item[field]), 30), colour, 1)
    cv2.line(timeline, (x_of(session.frame), 0), (x_of(session.frame), 33), (255, 255, 255), 1)

    status = np.full((26, width, 3), 32, dtype=np.uint8)
    cv2.putText(status, session.message[:160], (8, 18), font, 0.5, (220, 220, 220), 1, cv2.LINE_AA)

    canvas = np.vstack([header, image, timeline, status])
    if session.show_help:
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 54), (width, 54 + 24 * len(HELP_LINES) + 12), (0, 0, 0), -1)
        canvas = cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0)
        for row, text in enumerate(HELP_LINES):
            cv2.putText(canvas, text, (8, 76 + 24 * row), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def run_window(session: LabelSession, frames: FrameStore) -> None:
    import cv2

    window = f"Bullseye labels - {session.document['clip_id']}"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    delay = max(1, round(1000 / frames.fps))
    try:
        while True:
            cv2.imshow(window, render(session, frames.image(session.frame), frames.fps))
            key = cv2.waitKeyEx(delay if session.playing else 0)
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                if session.dirty:
                    logger.warning("window closed with unsaved changes; they were discarded")
                return
            if key == -1:
                session.advance_playback()
                continue
            if session.handle_key(key):
                return
    finally:
        cv2.destroyAllWindows()


def open_session(
    video_path: Path,
    clip_id: str,
    labels_dir: Path,
    labeller: str,
    resume: bool,
    total_frames: int,
    fps: float,
    source_sha256: str,
) -> LabelSession:
    """Create or resume a session after checking the label file and clip agree."""
    output = label_path(clip_id, labels_dir)
    if output.exists():
        if not resume:
            raise ValueError(f"{output} already exists; pass --resume to edit it")
        document = load_label_document(output)
        if document["clip_id"] != clip_id:
            raise ValueError(f"{output} is for clip {document['clip_id']!r}, not {clip_id!r}")
        if document["source_sha256"] != source_sha256:
            raise ValueError(f"{output} was labelled on a different file (sha256 mismatch)")
        if document["total_frames"] != total_frames:
            raise ValueError(
                f"{output} has total_frames={document['total_frames']} but {total_frames} frames were decoded"
            )
        return LabelSession(document, output, overwrite_existing=True)
    if resume:
        raise ValueError(f"nothing to resume: {output} does not exist")
    document = new_label_document(clip_id, source_sha256, fps, total_frames, labeller)
    return LabelSession(document, output, overwrite_existing=False)


def _check_manifest(clip_id: str, source_sha256: str, manifest_path: Path) -> None:
    from tools.eval_manifest import find_entry, load_manifest

    entry = find_entry(load_manifest(manifest_path), clip_id)
    if entry is None:
        logger.warning(
            "clip %r is not in %s yet; add it with: python -m tools.eval_manifest add <file> --clip-id %s",
            clip_id,
            manifest_path,
            clip_id,
        )
    elif entry["sha256"] != source_sha256:
        raise ValueError(f"clip {clip_id!r} does not match the manifest hash; wrong file?")


def main(argv: list[str] | None = None) -> int:
    from tools.eval_manifest import DEFAULT_MANIFEST

    parser = argparse.ArgumentParser(description="Label shot frames and outcomes for the M1 evaluation set.")
    parser.add_argument("video", type=Path, help="clip to label (kept outside the repository)")
    parser.add_argument("--clip-id", default=None, help="defaults to the file name without extension")
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--labeller", default="owner")
    parser.add_argument("--resume", action="store_true", help="edit an existing label file")
    parser.add_argument("--rotate", type=int, choices=ROTATIONS, default=0,
                        help="display rotation in degrees clockwise (e.g. 90 for sideways phone video); "
                             "frame numbers are unchanged")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if not args.video.is_file():
            raise ValueError(f"video not found: {args.video}")
        clip_id = validate_clip_id(args.clip_id or args.video.stem)
        source_sha256 = sha256_file(args.video)
        _check_manifest(clip_id, source_sha256, args.manifest)
        logger.info("decoding %s ...", args.video)
        frames = FrameStore(args.video, rotate=args.rotate)
        session = open_session(
            args.video,
            clip_id,
            args.labels_dir,
            args.labeller,
            args.resume,
            len(frames),
            frames.fps,
            source_sha256,
        )
    except (OSError, ValueError) as error:
        logger.error("error: %s", error)
        return 1
    for line in HELP_LINES:
        logger.info(line)
    run_window(session, frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
