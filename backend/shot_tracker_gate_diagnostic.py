r"""Read-only early shot-tracker gate audit from saved Bullseye API and ball evidence.

Run from backend:
  python shot_tracker_gate_diagnostic.py

It does NOT reproduce the full tracker: its saved detector evidence excludes
interpolation and there are no persisted per-frame rim or scene-cut streams.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

RELEASE_WINDOWS = {
    5: [(12.30, 12.70)],
    9: [(2.90, 3.30), (14.60, 15.10)],
}
HAND_NEAR = 2.5
RELEASE_DIST = 1.5
MIN_POSSESSION_FRAMES = 3


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def closest_wrist_ratio(pose: dict, obs: dict):
    """Image-pixel wrist distance / detector box width. None if unavailable."""
    if not pose.get("pose_detected"):
        return None
    diameter = max(float(obs["x2"]) - float(obs["x1"]), 1.0)
    best = None
    for key in ("left_wrist", "right_wrist"):
        wrist = pose.get(key)
        if not isinstance(wrist, dict):
            continue
        wx, wy = wrist.get("x"), wrist.get("y")
        if not all(map(finite_number, (wx, wy))):
            continue
        distance = math.hypot(wx - obs["x"], wy - obs["y"]) / diameter
        best = min(best, distance) if best is not None else distance
    return best


def longest_consecutive(frames):
    longest = running = 0
    prev = None
    for frame in sorted(set(frames)):
        running = running + 1 if prev is not None and frame == prev + 1 else 1
        longest = max(longest, running)
        prev = frame
    return longest


def analyze_window(analysis, ball_report, start_s, end_s, margin_s=1.0):
    fps = float(ball_report["fps"])
    if not finite_number(fps) or fps <= 0:
        raise ValueError("Invalid FPS")
    if not 0 <= start_s <= end_s:
        raise ValueError("Invalid annotated release window")
    pose_frames = analysis.get("frames")
    if not isinstance(pose_frames, list) or not pose_frames:
        raise ValueError("API response does not contain analysis.frames")
    pose_by_frame = {
        item["frame"]: item for item in pose_frames
        if isinstance(item, dict) and isinstance(item.get("frame"), int)
    }
    observations = ball_report.get("ball_positions")
    if not isinstance(observations, list):
        raise ValueError("ball_positions absent")
    # frame 1 represents time 0 (confirmed in observation store)
    total = min(int(ball_report["total_frames"]), len(pose_frames))
    lo = max(1, math.floor((start_s - margin_s) * fps) + 1)
    hi = min(total, math.ceil((end_s + margin_s) * fps) + 1)
    direct = {item["frame"]: item for item in observations
              if isinstance(item, dict) and lo <= item.get("frame", -1) <= hi}
    nearby_rejected = [
        f for f in ball_report.get("rejected_outlier_frames", [])
        if lo <= f <= hi
    ]
    pose_yes = sum(bool(pose_by_frame.get(f, {}).get("pose_detected"))
                   for f in range(lo, hi+1))
    matched = []
    near_frames = []
    ratios = []
    for frame, item in sorted(direct.items()):
        ratio = closest_wrist_ratio(pose_by_frame.get(frame, {}), item)
        if ratio is not None:
            matched.append(frame)
            ratios.append((ratio, frame))
            if ratio < HAND_NEAR:
                near_frames.append(frame)
    in_release = [f for f in direct
                  if start_s <= (f-1)/fps <= end_s]
    pose_in_release = [
        f for f in range(max(1, math.floor(start_s*fps)+1),
                         min(total, math.ceil(end_s*fps)+1)+1)
        if pose_by_frame.get(f, {}).get("pose_detected")
    ]
    return {
        "frames": [lo, hi],
        "pose_detected_frames": pose_yes,
        "total_inspected_frames": hi-lo+1,
        "direct_accepted_ball_frames": len(direct),
        "direct_ball_frames_inside_release": len(in_release),
        "rejected_ball_frames": len(nearby_rejected),
        "pose_and_accepted_ball_matches": len(matched),
        "ball_near_wrist_frames": len(near_frames),
        "longest_direct_near_wrist_run": longest_consecutive(near_frames),
        "at_least_three_consecutive_direct_near_wrist":
            longest_consecutive(near_frames) >= MIN_POSSESSION_FRAMES,
        "closest_wrist_distance_in_ball_widths":
            {"ratio": round(min(ratios)[0], 3), "frame": min(ratios)[1]}
            if ratios else None,
        "pose_frames_inside_release": len(pose_in_release),
        "note": (
            "This is an accepted-detector-only early-gate diagnostic. "
            "ShotTracker also uses interpolated ball frames and "
            "requires release, scene-cut, flight, and hoop evidence. "
            "A failed direct-observation gate does not prove the tracker failed it; "
            "a passed gate does not prove possession or a shot."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/analyzed"))
    parser.add_argument("--margin-seconds", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if not finite_number(args.margin_seconds) or not 0 <= args.margin_seconds <= 5:
        parser.error("--margin-seconds must be between 0 and 5")
    all_results = {}
    for video, windows in RELEASE_WINDOWS.items():
        path = (args.root / "phase6_decision_batch" /
                f"phase6_api_video{video}.json")
        print(f"\n===== VIDEO {video} =====")
        if not path.is_file():
            print("Missing saved API result:", path)
            continue
        api = json.loads(path.read_text(encoding="utf-8"))
        job = api.get("job_id")
        ball_path = args.root / str(job) / "ball_observations.json"
        if not ball_path.is_file():
            print("Missing ball observation report:", ball_path)
            continue
        ball = json.loads(ball_path.read_text(encoding="utf-8"))
        print("Job:", job, "| FPS:", round(ball["fps"], 3))
        all_results[f"video{video}"] = []
        for start_s, end_s in windows:
            try:
                result = analyze_window(api.get("analysis", {}), ball,
                                        start_s, end_s, args.margin_seconds)
            except (KeyError, TypeError, ValueError) as exc:
                print("Diagnostic cannot run:", exc)
                continue
            all_results[f"video{video}"].append({
                "release_window_seconds": [start_s, end_s], **result
            })
            print(f"\nRelease window {start_s:.2f}–{end_s:.2f}s "
                  f"| inspection frames {result['frames'][0]}–{result['frames'][1]}")
            print("Pose available:",
                  f"{result['pose_detected_frames']}/{result['total_inspected_frames']}",
                  "| inside release:", result["pose_frames_inside_release"])
            print("Accepted ball:", result["direct_accepted_ball_frames"],
                  "| inside release:", result["direct_ball_frames_inside_release"],
                  "| rejected:", result["rejected_ball_frames"])
            print("Same-frame pose + accepted ball:",
                  result["pose_and_accepted_ball_matches"])
            print("Ball close to either wrist:", result["ball_near_wrist_frames"],
                  "| longest consecutive direct run:",
                  result["longest_direct_near_wrist_run"])
            print("Closest ratio (distance/ball width):",
                  result["closest_wrist_distance_in_ball_widths"])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(all_results, indent=2, allow_nan=False),
            encoding="utf-8"
        )
        print("\nSaved:", args.output)
    print("\nCaution: this does not replay the full ShotTracker state machine.")


if __name__ == "__main__":
    main()
