"""Conservative multi-player shooter pose recovery for Bullseye.

Called only as a fallback when the original ShotTracker produces ZERO shots.
Reuses cached YOLO person detections and ball observations, reruns ONLY
MediaPipe pose on a tracked candidate-person crop, and retains the result
only if the unmodified ShotTracker confirms real shot events.

No hardcoded frame times or video-specific decisions.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from app.analysis.joint_angles import stored_angles


KEY_JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "index")


def bbox_iou(a, b):
    if a is None or b is None:
        return 0.0
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    overlap = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


def _box_distance(box, x, y):
    """Ball-to-person-box distance normalized by player height."""
    left, top, right, bottom = box
    h = max(bottom - top, 1.0)
    dx = max(left - x, 0.0, x - right)
    dy = max(top - y, 0.0, y - bottom)
    return math.hypot(dx, dy) / h


def _valid_box(value, width, height):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x0, y0, x1, y1 = map(float, value)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x0,y0,x1,y1)):
        return None
    x0 = min(max(x0, 0), width)
    x1 = min(max(x1, 0), width)
    y0 = min(max(y0, 0), height)
    y1 = min(max(y1, 0), height)
    if x1 - x0 < 12 or y1 - y0 < 25:
        return None
    return (x0,y0,x1,y1)


def person_candidates(frame, width, height):
    choices = []
    for det in frame.get("detections", []):
        if det.get("class_id") != 0:
            continue
        box = _valid_box(det.get("bbox_xyxy"), width, height)
        try:
            confidence = float(det.get("confidence", 0))
        except (ValueError, TypeError):
            continue
        if box is not None and math.isfinite(confidence) and confidence >= .25:
            choices.append((box, confidence))
    return choices


def choose_person(candidates, ball, previous=None, *, max_ball_distance=.55, min_iou=.15):
    """Lock a candidate using the ball during acquisition, then box continuity.

    Never jump to a different person until an explicit reset/cut.
    A candidate is not proven to be the shooter until wrist evidence agrees.
    """
    if not candidates:
        return None
    if previous is not None:
        box, confidence = max(candidates, key=lambda x: bbox_iou(x[0], previous))
        if bbox_iou(box, previous) >= min_iou:
            return box
        return None  # do not jump to a bystander in a busy scene
    if not isinstance(ball, dict):
        return None
    try:
        x, y = float(ball["x"]), float(ball["y"])
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    ranked = sorted(
        candidates,
        key=lambda item: (_box_distance(item[0], x, y), -item[1])
    )
    box, _ = ranked[0]
    if _box_distance(box, x, y) > max_ball_distance:
        return None
    # An ambiguous close pairing should not overwrite another player's pose.
    if len(ranked) >= 2:
        next_distance = _box_distance(ranked[1][0], x, y)
        first_distance = _box_distance(box, x, y)
        if next_distance - first_distance < .08:
            return None
    return box


def pose_from_landmarks(landmarks, bbox_crop, full_width, full_height,
                        frame_number, fps, pose_landmark):
    """Map crop coordinates back to the existing PoseAnalyzer JSON schema."""
    cx0, cy0, cx1, cy1 = bbox_crop
    cw, ch = cx1-cx0, cy1-cy0
    payload = {
        "frame": frame_number, "time": (frame_number - 1) / fps,
        "pose_detected": True, "pose_source": "candidate_shooter_crop"
    }
    for side in ("left", "right"):
        for joint in KEY_JOINTS:
            landmark_name = f"{side.upper()}_{joint.upper()}"
            lm = landmarks[getattr(pose_landmark, landmark_name)]
            px, py = cx0 + lm.x * cw, cy0 + lm.y * ch
            if not math.isfinite(px) or not math.isfinite(py):
                return None
            payload[f"{side}_{joint}"] = {
                "x": float(px), "y": float(py),
                "z": float(lm.z) * cw/full_width,
                "visibility": float(lm.visibility),
            }
    # Same gated pixel-space angles as PoseAnalyzer (joint_angles).
    payload.update(stored_angles(payload))
    return payload


def _pose_near_ball(pose, ball, near_factor=2.5):
    if not pose.get("pose_detected") or not isinstance(ball, dict):
        return False
    try:
        x, y = float(ball["x"]), float(ball["y"])
        diameter = max(float(ball["x2"]) - float(ball["x1"]), 1.0)
    except (TypeError, ValueError, KeyError):
        return False
    for side in ("left","right"):
        wrist = pose.get(f"{side}_wrist")
        if isinstance(wrist, dict):
            dist = math.hypot(float(wrist["x"])-x, float(wrist["y"])-y)
            if dist <= near_factor * diameter:
                return True
    return False


def recovered_wrist_runs(poses, direct_balls, near_factor=2.5):
    """Consecutive direct ball-near-wrist frames in recovered pose."""
    best = run = 0
    for i, pose in enumerate(poses):
        ball = direct_balls[i] if i < len(direct_balls) else None
        if ball is not None and _pose_near_ball(pose, ball, near_factor):
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def read_detection_frames(path, expected_video, width, height, total):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    meta = raw.get("video", {})
    if (meta.get("filename") != Path(expected_video).name
        or meta.get("width") != width or meta.get("height") != height
        or meta.get("frame_count") != total):
        raise ValueError("Cached YOLO detections do not match this video")
    frames = [None]*total
    for item in raw.get("frames", []):
        number = item.get("frame")
        if type(number) is int and 1 <= number <= total:
            frames[number-1] = item
    return [entry or {"detections": []} for entry in frames]


def _crop_box(box, width, height):
    x0,y0,x1,y1=box
    bw,bh=x1-x0,y1-y0
    crop=(max(0,int(x0-.35*bw)),
          max(0,int(y0-.45*bh)),
          min(width,int(x1+.35*bw)),
          min(height,int(y1+.15*bh)))
    if crop[2]-crop[0]<20 or crop[3]-crop[1]<30:
        return None
    return crop


def recover_pose(video_path, detections_path, pose_frames, direct_ball_frames,
                 scene_cuts=(), fps=30, max_frames=None):
    """Rerun only pose crops on selected candidate player, not YOLO/ball.

    Returns (recovered_pose_frames, diagnostics). Caller should keep original
    unless the existing ShotTracker confirms improved events.
    """
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video for shooter pose recovery")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total != len(pose_frames) or total != len(direct_ball_frames):
        cap.release()
        raise ValueError("Pose/ball/video frame count mismatch")
    try:
        detections = read_detection_frames(
            detections_path, video_path, width, height, total
        )
    except Exception:
        cap.release()
        raise
    multiperson = sum(len(person_candidates(frame,width,height)) >= 2
                      for frame in detections)
    if multiperson < 10:
        cap.release()
        return copy.deepcopy(pose_frames), {
            "status": "insufficient_multi_person_evidence",
            "multi_person_frames": multiperson, "selected_frames": 0,
            "recovered_pose_frames": 0, "longest_direct_near_wrist_run": 0,
        }

    output = copy.deepcopy(pose_frames)
    selected = recovered = 0
    track = None
    empty_run = 0
    candidate_pose = mp.solutions.pose.Pose(
        static_image_mode=True, model_complexity=1,
        min_detection_confidence=.5,
    )
    try:
        index = 0
        while index < total and (max_frames is None or index < max_frames):
            success, frame = cap.read()
            if not success:
                break
            if index < len(scene_cuts) and scene_cuts[index]:
                track = None
                empty_run = 0
            candidates = person_candidates(detections[index], width, height)
            direct_ball = direct_ball_frames[index]
            if track is None:
                track = choose_person(candidates, direct_ball)
            else:
                new_box = choose_person(candidates, direct_ball, track)
                if new_box is not None:
                    track = new_box
                    empty_run = 0
                else:
                    empty_run += 1
                    if empty_run > 3:
                        track = None

            if track is not None and empty_run <= 3:
                crop = _crop_box(track, width, height)
                if crop is not None:
                    selected += 1
                    x0,y0,x1,y1=crop
                    rgb=cv2.cvtColor(frame[y0:y1,x0:x1], cv2.COLOR_BGR2RGB)
                    result=candidate_pose.process(rgb)
                    if result.pose_landmarks is not None:
                        pose = pose_from_landmarks(
                            result.pose_landmarks.landmark, crop, width,
                            height, index+1, fps,
                            mp.solutions.pose.PoseLandmark,
                        )
                        if pose is not None:
                            output[index] = pose
                            recovered += 1
            index += 1
    finally:
        cap.release()
        candidate_pose.close()
    return output, {
        "status": "completed",
        "multi_person_frames": multiperson,
        "selected_frames": selected,
        "recovered_pose_frames": recovered,
        "longest_direct_near_wrist_run": recovered_wrist_runs(
            output, direct_ball_frames
        ),
    }


def try_recover_shots(video_path, detections_path, pose_frames, filtered_ball_frames,
                      tracker_ball_frames, rim_frames, scene_cuts, fps):
    """Call this ONLY when default ShotTracker returned zero shots.

    Returns (accepted_pose_frames, accepted_shot_result, diagnostics) or
    (None, None, diagnostics) if the extra pass does not establish shots.
    """
    direct_ball = [
        frame.get("ball") if frame.get("ball_detected") and not
        frame.get("interpolated", False) else None
        for frame in filtered_ball_frames
    ]
    pose, stats = recover_pose(
        video_path, detections_path, pose_frames,
        direct_ball, scene_cuts=scene_cuts, fps=fps
    )
    original_run = recovered_wrist_runs(pose_frames, direct_ball)
    stats["original_direct_near_wrist_run"] = original_run
    if (stats["status"] != "completed"
        or stats["longest_direct_near_wrist_run"] < 3
        or stats["longest_direct_near_wrist_run"] <= original_run):
        stats["status"] = "no_improved_shooter_possession"
        return None, None, stats
    from app.analysis.shot_tracker import ShotTracker
    predicted = ShotTracker().detect(
        pose, tracker_ball_frames, rim_frames, scene_cuts, fps=fps
    )
    stats["recovered_shots"] = len(predicted["shots"])
    if not predicted["shots"]:
        stats["status"] = "no_flight_confirmed_shots"
        return None, None, stats
    direct_shots = []
    for shot in predicted["shots"]:
        f = shot.get("release_frame")
        if (type(f) is int and 1 <= f <= len(filtered_ball_frames)
            and filtered_ball_frames[f-1].get("ball_detected")
            and not filtered_ball_frames[f-1].get("interpolated", False)):
            direct_shots.append(shot)
    stats["direct_release_shots"] = len(direct_shots)
    if not direct_shots:
        stats["status"] = "release_not_directly_observed"
        return None, None, stats
    predicted["shots"] = copy.deepcopy(direct_shots)
    for n, shot in enumerate(predicted["shots"], 1):
        shot["shot_number"] = n
    stats["status"] = "flight_confirmed_recovery"
    return pose, predicted, stats
