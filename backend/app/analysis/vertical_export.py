"""9:16 export of an analysed video, made on request from saved results.

``run_full_analysis`` saves what the renderer needs in ``overlay_data.json``;
``create_vertical_video`` draws the 1080x1920 version from it and the source
video. No detector runs again. The file is published atomically, and an
existing export is returned instead of being overwritten.

Usage from backend:
    python -m app.analysis.vertical_export --job data/analyzed/JOB --source data/videos/JOB.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

from app.analysis.kinematic_sequence import SCHEMA_VERSION as SEQUENCE_VERSION
from app.analysis.kinematic_sequence import analyze_sequence, set_frames_of
from app.analysis.shooting_analysis_renderer import POSE_POINTS, ShootingAnalysisRenderer

SCHEMA_VERSION = "1.0"
OVERLAY_FILENAME = "overlay_data.json"
VERTICAL_FILENAME = "shooting_analysis_vertical.mp4"
LIMITATIONS = [
    "Drawing data for the output video: 2D image pixels, uncalibrated.",
    "Interpolated ball points are marked and are not evidence.",
]


def _plain(value):
    """NumPy scalars to Python numbers, tuples to lists; NaN and inf to None."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float):
        return round(value, 3) if math.isfinite(value) else None
    return value


def _compact_pose(pose):
    if not isinstance(pose, dict) or not pose.get("pose_detected"):
        return {"pose_detected": False}
    compact = {"pose_detected": True}
    for name in POSE_POINTS:
        point = pose.get(name)
        if isinstance(point, dict):
            compact[name] = {
                "x": round(float(point["x"]), 2), "y": round(float(point["y"]), 2),
                # Rounded down, so rounding never lifts a point over the 0.5 gate.
                "visibility": math.floor(float(point.get("visibility") or 0) * 1000) / 1000,
            }
            if point.get("rejected"):
                compact[name]["rejected"] = point["rejected"]
    return compact


def build_overlay_data(*, source_name, fps, shots, metrics, pose_frames, rim_frames,
                       sequence_report, layout):
    """Everything ``ShootingAnalysisRenderer.render`` needs, as plain JSON."""
    phases = [
        {key: {"frame": (shot.get(key) or {}).get("frame")} for key in ("set", "release", "follow_through")}
        for shot in metrics.get("shots", [])
    ]
    for phase, shot in zip(phases, metrics.get("shots", [])):
        phase["release"]["elbow_angle"] = (shot.get("release") or {}).get("elbow_angle")
    return {
        "schema_version": SCHEMA_VERSION, "source_video": Path(source_name).name, "fps": float(fps),
        "layout": layout, "shots": _plain(shots), "metrics": {"shots": _plain(phases)},
        "pose_frames": [_compact_pose(pose) for pose in pose_frames],
        "rim_frames": _plain(rim_frames or []), "kinematic_sequence": _plain(sequence_report),
        "limitations": list(LIMITATIONS),
    }


def create_vertical_video(job_dir, source_dir=None, *, source=None) -> Path:
    """Return the job's 9:16 video, rendering it if it does not exist yet.

    The source is ``source``, or the saved file name inside the job folder
    (rotated phone video) or ``source_dir`` (uploads).
    """
    job_dir = Path(job_dir)
    destination = job_dir / VERTICAL_FILENAME
    if destination.is_file() and destination.stat().st_size > 0:
        return destination
    overlay = job_dir / OVERLAY_FILENAME
    if not overlay.is_file():
        raise FileNotFoundError("Overlay data not found")
    data = json.loads(overlay.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported overlay data")

    if source is None:
        name = data.get("source_video")
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError("Invalid source video name")
        folders = [job_dir] + ([Path(source_dir)] if source_dir is not None else [])
        source = next((folder / name for folder in folders if (folder / name).is_file()), None)
    if source is None or not Path(source).is_file():
        raise FileNotFoundError("Source video not found")

    shots = data["shots"]
    for shot in shots:
        if isinstance(shot.get("color"), list):
            shot["color"] = tuple(shot["color"])

    sequence = data["kinematic_sequence"]
    if sequence.get("schema_version") != SEQUENCE_VERSION:
        # Saved by an older version: work it out again from the saved pose.
        sequence = analyze_sequence(shots, data["pose_frames"], data["fps"],
                                    set_frames_of(data["metrics"]["shots"]))

    handle, temporary = tempfile.mkstemp(prefix=".bullseye_vertical_", suffix=".mp4", dir=job_dir)
    os.close(handle)
    temporary = Path(temporary)
    try:
        ShootingAnalysisRenderer().render(
            str(source), {"shots": shots}, data["metrics"], str(temporary),
            rim_frames=data["rim_frames"], pose_frames=data["pose_frames"],
            sequence_report=sequence, layout="vertical",
        )
        if temporary.stat().st_size == 0:
            raise RuntimeError("Vertical video was not created")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the 9:16 video of a finished analysis")
    parser.add_argument("--job", type=Path, required=True, help="job folder with overlay_data.json")
    parser.add_argument("--source", type=Path, help="source video, when it is not in the job folder")
    args = parser.parse_args()
    try:
        path = create_vertical_video(args.job, source=args.source)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print("Vertical video:", path)


if __name__ == "__main__":
    main()
