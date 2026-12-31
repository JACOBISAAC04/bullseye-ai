"""Kinematic sequence per shot: when each joint's 2D angular velocity peaks.

EXPERIMENTAL. For the shooting side, the knee, hip, shoulder, elbow and wrist
angles (image pixels, every landmark visibility >= 0.5, see ``joint_angles``)
are differentiated with a Savitzky-Golay filter. The peak is the **last local
maximum** of the *extension* speed in the 0.3 s up to the release, and after
the set point when one was found. The largest peak is not used: lifting the
ball to the set point is often faster than the push of the release.

* Missing angles are never filled in: the filter runs only inside unbroken
  runs of observed frames, and frames without a full filter window on both
  sides have no velocity. Next to hidden frames another half window is
  dropped: landmarks that only just pass the visibility gate jump and give
  fake spikes.
* A peak counts as observed only if both neighbouring frames were measured,
  enough of the window was observed, and its size is plausible.
* The order is judged on knee, hip, shoulder and elbow, and only on those with
  an observed peak: ``in_sequence`` needs all four, ``partial_in_sequence``
  two or three, each at least one frame after the previous one. ``verdict``
  names the joints it covers and those left out. Peaks on the same frame give
  ``order_not_resolved`` (the frame rate cannot separate them); fewer than two
  peaks give ``insufficient_evidence``.
* Below 60 fps no order is given (``frame_rate_too_low``): the joints peak
  within a few hundredths of a second, about one or two frames at 30 fps.
  Curves and peaks are still measured.
* The wrist is measured but never part of the order: its peak is not validated
  and can land on the loading movement.

The thresholds are starting values and are not validated. The result
describes image-plane timing; it is not a judgement of the shooting form.
Frame numbers are 1-based; ``pose_frames[i]`` is frame i + 1.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from app.analysis.joint_angles import JOINT_LANDMARKS, landmark_joint_angle, landmark_signed_angle

SCHEMA_VERSION = "1.3"
JOINTS = ("knee", "hip", "shoulder", "elbow", "wrist")   # expected order
ORDER_JOINTS = JOINTS[:4]       # the wrist is excluded until it is validated
VERDICT_NAMES = {"knee": "Knees", "hip": "Hips", "shoulder": "Shoulder", "elbow": "Elbow"}

SMOOTHING_SECONDS = 0.23        # 7 frames at 30 fps
POLYNOMIAL_ORDER = 3
MIN_ORDER_FPS = 59.0            # nominal 60 fps, including 59.94
PEAK_WINDOW_SECONDS = 0.3
APPROACH_SECONDS = 0.8          # for the bend direction and the knee bend
MIN_WINDOW_COVERAGE = 0.8       # share of the full window with a velocity
MIN_PEAK_DEGREES_PER_SECOND = 60.0
MAX_PEAK_DEGREES_PER_SECOND = 3000.0

IN_SEQUENCE = "in_sequence"
PARTIAL_IN_SEQUENCE = "partial_in_sequence"
DIFFERENT_ORDER = "different_order"
ORDER_NOT_RESOLVED = "order_not_resolved"
FRAME_RATE_TOO_LOW = "frame_rate_too_low"
INSUFFICIENT = "insufficient_evidence"

# State of one joint's peak.
OBSERVED = "observed"
NOT_VISIBLE = "not_visible"             # below the visibility gate too often
TOO_LITTLE_VIDEO = "too_little_video"   # visible, but too briefly to measure
TRACKING_UNCLEAR = "tracking_unclear"   # visible, but rejected by side_swap_filter
NO_CLEAR_PEAK = "no_clear_peak"
NOT_ANALYZED = "not_analyzed"

LIMITATIONS = [
    "2D image-plane angular velocities, uncalibrated: they depend on the camera angle and are not 3D joint speeds.",
    "Peak times are limited by the frame rate and smoothed over about 0.23 s.",
    "The wrist uses the pose model's coarse index-knuckle point and is the least reliable joint; it is not used in the order.",
    "A partial order covers only the joints named in the verdict.",
    "Peak detection and its thresholds are not validated against ground truth.",
    "No order is given below 60 fps.",
    "The order is descriptive; it is not a score or a correction.",
]


def _check_fps(fps: Any) -> float:
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a finite positive number")
    return float(fps)


def smoothing_window(fps: float) -> int:
    """Odd filter length in frames, at least 5."""
    half = int(round(SMOOTHING_SECONDS * _check_fps(fps) / 2.0 - 0.5))
    return max(5, 2 * half + 1)


def _observed_runs(values: list) -> list[tuple[int, int]]:
    """[start, stop) index pairs of unbroken observed values."""
    runs, start = [], None
    for index, value in enumerate([*values, None]):
        if value is not None and start is None:
            start = index
        elif value is None and start is not None:
            runs.append((start, index))
            start = None
    return runs


def angular_velocity(signed_angles: list, fps: float) -> list:
    """Smoothed velocity (degrees/s) of a signed-angle series.

    Positive = away from the most bent position, i.e. extension; a joint that
    passes through straight keeps its sign. None where not observed, where
    the filter window is incomplete, and close to hidden frames.
    """
    window = smoothing_window(fps)
    half = window // 2
    velocity: list = [None] * len(signed_angles)
    for start, stop in _observed_runs(signed_angles):
        if stop - start < window:
            continue
        run = np.unwrap(np.asarray(signed_angles[start:stop], dtype=float), period=360.0)
        slope = savgol_filter(run, window, POLYNOMIAL_ORDER, deriv=1, delta=1.0 / fps)
        head = half if start == 0 else 2 * half
        tail = half if stop == len(signed_angles) else 2 * half
        for index in range(start + head, stop - tail):
            velocity[index] = float(slope[index - start])
    return velocity


def _bend_sign(signed_angles: list, first: int, last: int) -> float:
    """+1 or -1: the side the joint bends to where it is most bent."""
    seen = [value for value in signed_angles[first - 1:last] if value is not None]
    return -1.0 if seen and min(seen, key=abs) < 0 else 1.0


def _missing(state: str, reason: str) -> dict:
    return {"observed": False, "state": state, "frame": None, "seconds_from_release": None,
            "degrees_per_second": None, "reason": reason}


def _find_peak(angles: list, rejected: list, velocity: list, first: int, release: int,
               nominal_frames: int, fps: float) -> dict:
    """The last local maximum of ``velocity`` in frames first..release."""
    window = range(first, release + 1)
    needed = MIN_WINDOW_COVERAGE * len(window)
    if sum(angles[f - 1] is not None for f in window) < needed:
        if sum(angles[f - 1] is not None or rejected[f - 1] for f in window) >= needed:
            return _missing(TRACKING_UNCLEAR, "Tracking jumped to the other side of the body")
        return _missing(NOT_VISIBLE, "Joint not visible for enough of the time before release")
    seen = sum(velocity[f - 1] is not None for f in window)
    if seen < MIN_WINDOW_COVERAGE * nominal_frames:
        return _missing(TOO_LITTLE_VIDEO, "Not seen for long enough before release")
    for frame in reversed(window):
        around = [velocity[f - 1] if 1 <= f <= len(velocity) else None
                  for f in (frame - 1, frame, frame + 1)]
        if any(value is None for value in around):
            continue
        before, speed, after = around
        if speed < MIN_PEAK_DEGREES_PER_SECOND or not before < speed >= after:
            continue
        if speed > MAX_PEAK_DEGREES_PER_SECOND:
            return _missing(NO_CLEAR_PEAK, "Implausible speed, likely a tracking error")
        return {"observed": True, "state": OBSERVED, "frame": frame,
                "seconds_from_release": round((frame - release) / fps, 3),
                "degrees_per_second": round(speed, 1), "reason": None}
    return _missing(NO_CLEAR_PEAK, "No clear extension peak just before release")


def _rejected(pose: Any, side: str, joint: str) -> bool:
    """True if ``side_swap_filter`` hid a landmark this joint needs."""
    return isinstance(pose, dict) and any(
        (pose.get(f"{side}_{name}") or {}).get("rejected") for name in JOINT_LANDMARKS[joint])


def _knee_bend(poses: list, side: str, first: int, release: int, nominal_frames: int) -> dict:
    """Smallest observed 2D knee angle before the release (descriptive)."""
    seen = []
    for frame in range(first, release + 1):
        pose = poses[frame - 1]
        if isinstance(pose, dict) and pose.get("pose_detected") is True:
            angle = landmark_joint_angle(pose, side, "knee")
            if angle is not None:
                seen.append((angle, frame))
    if len(seen) < MIN_WINDOW_COVERAGE * nominal_frames:
        return {"angle": None, "frame": None}
    angle, frame = min(seen)
    # Still bending when the window opens: the deepest point was not seen.
    return {"angle": None, "frame": None} if frame == first else {"angle": round(angle, 1), "frame": frame}


def _arm_note(peaks: dict, poses: list, side: str, first: int, release: int) -> str | None:
    """Line for hidden arm joints; "far side" only if the other arm is clearer."""
    if NOT_VISIBLE not in (peaks["shoulder"]["state"], peaks["elbow"]["state"]):
        return None

    def visibility(name: str) -> float:
        return sum(float(((pose or {}).get(f"{name}_elbow") or {}).get("visibility") or 0)
                   for pose in poses[first - 1:release])

    other = "left" if side == "right" else "right"
    far = visibility(other) > visibility(side)
    return "Arm hidden before release" + (" (far side of camera)" if far else "")


def sequence_status(peaks: dict) -> str:
    """Status from the observed order joints; see the module docstring."""
    frames = [peaks[j]["frame"] for j in ORDER_JOINTS if peaks[j]["observed"]]
    if len(frames) < 2:
        return INSUFFICIENT
    steps = [b - a for a, b in zip(frames, frames[1:])]
    if any(step < 0 for step in steps):
        return DIFFERENT_ORDER
    if 0 in steps:
        return ORDER_NOT_RESOLVED
    return IN_SEQUENCE if len(frames) == len(ORDER_JOINTS) else PARTIAL_IN_SEQUENCE


def _join(names: list) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def sequence_verdict(peaks: dict) -> str:
    """One line about the observed order joints, then the ones left out."""
    status = sequence_status(peaks)
    by_frame: dict = {}
    for joint in ORDER_JOINTS:
        if peaks[joint]["observed"]:
            by_frame.setdefault(peaks[joint]["frame"], []).append(VERDICT_NAMES[joint])
    order = " \u2192 ".join(" + ".join(by_frame[frame]) for frame in sorted(by_frame))
    text = {
        IN_SEQUENCE: f"{order} in order",
        PARTIAL_IN_SEQUENCE: f"{order} in order",
        DIFFERENT_ORDER: f"Order differs (unvalidated): {order}",
        ORDER_NOT_RESOLVED: f"Order not resolved (same frame): {order}",
        INSUFFICIENT: f"Only {order.lower()} measured, no order" if order else "No order measured",
    }[status]
    missing: dict = {}
    for joint in ORDER_JOINTS:
        if not peaks[joint]["observed"]:
            missing.setdefault(peaks[joint]["state"], []).append(VERDICT_NAMES[joint].lower())
    hidden = missing.get(NOT_VISIBLE, [])
    if "elbow" in hidden and peaks["wrist"]["state"] == NOT_VISIBLE:
        hidden[hidden.index("elbow")] = "arm"
    for state, label in ((NOT_VISIBLE, "not visible"), (TOO_LITTLE_VIDEO, "seen too briefly"),
                         (TRACKING_UNCLEAR, "tracking unclear"),
                         (NO_CLEAR_PEAK, "no clear peak")):
        if state in missing:
            text += f"; {_join(missing[state])}{' ' if state == NOT_VISIBLE else ': '}{label}"
    return text


def _valid_shot(shot: Any, frame_count: int) -> bool:
    return (isinstance(shot, dict) and shot.get("arm") in ("left", "right")
            and type(shot.get("release_frame")) is int
            and 1 <= shot["release_frame"] <= frame_count)


def set_frames_of(metric_shots: list) -> list:
    """The set-point frame of each shot in saved metrics, or None."""
    frames = []
    for shot in metric_shots or []:
        data = shot.get("shooting_metrics", shot) if isinstance(shot, dict) else {}
        frame = (data.get("set") or {}).get("frame")
        frames.append(frame if type(frame) is int else None)
    return frames


def analyze_sequence(shots: list, pose_frames: list, fps: float, set_frames: list | None = None) -> dict:
    """Peaks, order and velocity curves for every shot. ``set_frames`` holds
    the set-point frame (or None) per shot."""
    fps = _check_fps(fps)
    if not isinstance(shots, list) or not isinstance(pose_frames, list):
        raise ValueError("shots and pose_frames must be lists")
    count = len(pose_frames)
    reach = round(PEAK_WINDOW_SECONDS * fps)
    approach = round(APPROACH_SECONDS * fps)
    angles: dict = {}
    reports = []
    for position, shot in enumerate(shots):
        report = {"shot_number": shot.get("shot_number"), "arm": shot.get("arm"),
                  "release_frame": shot.get("release_frame")}
        if not _valid_shot(shot, count):
            peaks = {joint: _missing(NOT_ANALYZED, "No release frame or shooting arm") for joint in JOINTS}
            reports.append({**report, "status": INSUFFICIENT,
                            "verdict": "No release frame or shooting arm", "observed_peak_count": 0,
                            "peak_order": [], "peaks": peaks, "curves": None,
                            "arm_note": None, "knee_bend": {"angle": None, "frame": None}})
            continue
        side, release = shot["arm"], shot["release_frame"]
        if side not in angles:
            angles[side] = {joint: [
                landmark_signed_angle(pose, side, joint)
                if isinstance(pose, dict) and pose.get("pose_detected") is True else None
                for pose in pose_frames] for joint in JOINTS}
        # Stay clear of the previous shot, and of the lift to the set point.
        begins = max(1, release - approach)
        if position and type(shots[position - 1].get("release_frame")) is int:
            begins = min(release, max(begins, shots[position - 1]["release_frame"] + 1))
        first, nominal = max(begins, release - reach), reach + 1
        set_frame = set_frames[position] if set_frames and position < len(set_frames) else None
        if type(set_frame) is int and first <= set_frame < release:
            first = set_frame + 1
            nominal = release - first + 1
        curves, peaks = {}, {}
        for joint in JOINTS:
            series = angles[side][joint]
            sign = _bend_sign(series, begins, release)
            curves[joint] = [None if v is None else round(sign * v, 1)
                             for v in angular_velocity(series, fps)]
            peaks[joint] = _find_peak(series, [_rejected(p, side, joint) for p in pose_frames], curves[joint], first, release, nominal, fps)
        resolved = fps >= MIN_ORDER_FPS
        observed = [joint for joint in ORDER_JOINTS if peaks[joint]["observed"]]
        reports.append({
            **report, "status": sequence_status(peaks) if resolved else FRAME_RATE_TOO_LOW,
            "verdict": sequence_verdict(peaks) if resolved else
            f"Frame rate too low to resolve order ({fps:.0f} fps)",
            "observed_peak_count": len(observed),
            "peak_order": sorted(observed, key=lambda j: (peaks[j]["frame"], JOINTS.index(j))) if resolved else [],
            "peaks": peaks, "curves": curves, "peak_window": [first, release],
            "arm_note": _arm_note(peaks, pose_frames, side, first, release),
            "knee_bend": _knee_bend(pose_frames, side, begins, release, approach + 1),
        })
    return {
        "schema_version": SCHEMA_VERSION, "status": "EXPERIMENTAL",
        "measurement": "2d_image_plane_uncalibrated", "unit": "degrees_per_second",
        "expected_order": list(ORDER_JOINTS), "fps": fps,
        "frame_resolution_seconds": round(1.0 / fps, 4),
        "smoothing": {"method": "savitzky_golay", "window_frames": smoothing_window(fps),
                      "polynomial_order": POLYNOMIAL_ORDER},
        "shots": reports, "limitations": list(LIMITATIONS),
    }


def shot_summary(report: dict, shot_index: int) -> dict:
    """One shot without its curves, for ``shooting_metrics.json``."""
    shot = {key: value for key, value in report["shots"][shot_index].items() if key != "curves"}
    return {**shot, "schema_version": report["schema_version"],
            "measurement": report["measurement"],
            "frame_resolution_seconds": report["frame_resolution_seconds"],
            "limitations": report["limitations"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Kinematic sequence from saved overlay_data.json")
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        report = analyze_sequence(data["shots"], data["pose_frames"], data["fps"],
                                  set_frames_of(data["metrics"]["shots"]))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps([shot_summary(report, i) for i in range(len(report["shots"]))], indent=2))


if __name__ == "__main__":
    main()
