"""Bounded hand observations near basketball shot releases.

Only observed 2D landmarks are returned. Handedness is assigned
through visible pose wrists, never through model handedness labels.
This module does not diagnose thumbing, contact, force, or outcome.
"""

import cv2
import mediapipe as mp

from app.analysis.hand_landmark_extraction import (
    extract_hand_observations,
)
from app.analysis.hand_pose_association import (
    associate_hands_to_pose,
)


def select_release_window_frames(
    shots,
    *,
    total_frames,
    window_frames=3,
):
    """Return sorted, unique 1-based frames near shot releases."""
    if not isinstance(shots, list):
        raise ValueError("Shots must be a list")

    if type(total_frames) is not int or total_frames < 0:
        raise ValueError("Invalid total frame count")

    if type(window_frames) is not int or window_frames < 0:
        raise ValueError("Invalid release window")

    selected = set()

    for shot in shots:
        if not isinstance(shot, dict):
            raise ValueError("Invalid shot")

        release = shot.get("release_frame")

        if type(release) is not int or not 1 <= release <= total_frames:
            raise ValueError("Invalid shot release frame")

        first = max(1, release - window_frames)
        last = min(total_frames, release + window_frames)

        selected.update(range(first, last + 1))

    return sorted(selected)


def observe_release_window_hands(
    video_path,
    *,
    shots,
    pose_frames,
    total_frames,
    window_frames=3,
):
    """Detect hands only in bounded release windows.

    Missing video frames, absent poses, and uncertain hand identities
    remain missing or unknown; no observations are fabricated.
    """
    if not isinstance(pose_frames, list):
        raise ValueError("Pose frames must be a list")

    selected = select_release_window_frames(
        shots,
        total_frames=total_frames,
        window_frames=window_frames,
    )

    if not selected:
        return []

    pose_by_frame = {}

    for item in pose_frames:
        if not isinstance(item, dict):
            raise ValueError("Invalid pose frame")

        frame = item.get("frame")

        if type(frame) is not int or frame < 1:
            raise ValueError("Invalid pose frame number")

        if frame in pose_by_frame:
            raise ValueError("Duplicate pose frame")

        pose_by_frame[frame] = item

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        return []

    observations = []

    try:
        with mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.5,
        ) as detector:
            for frame_number in selected:
                pose_frame = pose_by_frame.get(frame_number)

                # Without matching pose, physical identity cannot
                # be established. Do not run a speculative detector.
                if pose_frame is None:
                    continue

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    frame_number - 1,
                )

                success, frame = cap.read()

                if not success or frame is None:
                    continue

                height, width = frame.shape[:2]

                if height < 1 or width < 1:
                    continue

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                results = detector.process(rgb)

                extracted = extract_hand_observations(
                    results,
                    frame=frame_number,
                    width=width,
                    height=height,
                )

                if not extracted:
                    continue

                associated = associate_hands_to_pose(
                    extracted,
                    pose_frame,
                )

                observations.extend(associated)
    finally:
        cap.release()

    return observations