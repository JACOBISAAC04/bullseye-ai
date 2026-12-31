import cv2
from app.analysis.joint_angles import stored_angles
import mediapipe as mp
import math
import os
import json
import time
from pathlib import Path


class PoseAnalyzer:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        # Diagnostic fallback for small players in the full frame.
        self.crop_pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
        )

    def calculate_angle(self, a, b, c):
        angle = math.degrees(
            math.atan2(c[1] - b[1], c[0] - b[0]) -
            math.atan2(a[1] - b[1], a[0] - b[0])
        )

        angle = abs(angle)

        if angle > 180:
            angle = 360 - angle

        return angle


    POSE_JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "index")

    def landmark_payload(self, landmarks, width, height):
        """Pixel landmarks (with visibility) and gated pixel-space angles.

        Angles come from ``joint_angles.stored_angles``: computed on the
        pixel coordinates stored here, None when any of the three landmarks
        has visibility below 0.5 (knee included).
        """
        payload = {"pose_detected": True}
        for side in ("left", "right"):
            for joint in self.POSE_JOINTS:
                landmark = landmarks[getattr(
                    self.mp_pose.PoseLandmark, f"{side.upper()}_{joint.upper()}"
                )]
                payload[f"{side}_{joint}"] = {
                    "x": landmark.x * width,
                    "y": landmark.y * height,
                    "z": landmark.z,
                    "visibility": landmark.visibility,
                }
        payload.update(stored_angles(payload))
        return payload

    @staticmethod
    def load_player_boxes(json_path, video_path, width, height, total_frames):
        with open(json_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        info = data["video"]

        if (
            info["filename"] != Path(video_path).name
            or info["width"] != width
            or info["height"] != height
            or info["frame_count"] != total_frames
        ):
            raise ValueError(
                "YOLO26 detections do not match the selected video"
            )

        boxes = {}
        last_box = None
        last_frame = None

        for entry in sorted(data["frames"], key=lambda e: e["frame"]):
            frame_number = entry["frame"]

            people = [
                detection
                for detection in entry["detections"]
                if detection["class_id"] == 0
            ]

            if people:
                best = max(
                    people,
                    key=lambda detection: detection["confidence"],
                )

                box = best["bbox_xyxy"]

                if len(box) == 4 and box[2] > box[0] and box[3] > box[1]:
                    last_box = box
                    last_frame = frame_number
                    boxes[frame_number] = box

            elif (
                last_box is not None
                and frame_number - last_frame <= 2
            ):
                # Carry the last observed box across brief gaps.
                boxes[frame_number] = last_box

        return boxes


    def analyze_video(self, video_path, player_detections_path=None, progress_callback=None, output_dir=None):
        profile_enabled = os.environ.get("BULLSEYE_PROFILE_POSE") == "1"
        profile_started = time.perf_counter() if profile_enabled else None
        profile_seconds = {}
        profile_calls = {}

        def _pose_timed(name, func, *args, **kwargs):
            if not profile_enabled:
                return func(*args, **kwargs)
            started = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                profile_seconds[name] = profile_seconds.get(name, 0.0) + elapsed
                profile_calls[name] = profile_calls.get(name, 0) + 1

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Could not open video")

        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        detected_frames = 0
        frames = []

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 30

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        player_boxes = None

        if player_detections_path is not None:
            player_boxes = self.load_player_boxes(
                player_detections_path,
                video_path,
                width,
                height,
                int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            )

            print(
                f"YOLO26 player boxes loaded: {len(player_boxes)} frames"
            )

        # The pose overlay goes into the caller's job folder when given (B6);
        # standalone scripts keep the old shared folder.
        if output_dir is None:
            output_dir = "data/analyzed"
        output_dir = str(output_dir)
        os.makedirs(output_dir, exist_ok=True)

        output_filename = os.path.splitext(
            os.path.basename(video_path)
        )[0] + "_pose.mp4"

        output_path = os.path.join(output_dir, output_filename)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        while True:
            success, frame = _pose_timed("decode", cap.read)

            if not success:
                break

            frame_count += 1

            rgb_frame = _pose_timed("color_convert", cv2.cvtColor,
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = _pose_timed("primary_pose", self.pose.process, rgb_frame)


            # Phase 2: use cloud-generated YOLO26 player boxes
            # only when full-frame MediaPipe fails.
            if (
                results.pose_landmarks is None
                and player_boxes is not None
            ):
                bbox = player_boxes.get(frame_count)

                if bbox is not None:
                    x1, y1, x2, y2 = bbox

                    box_width = x2 - x1
                    box_height = y2 - y1

                    # Give MediaPipe room for hands and raised arms.
                    pad_x = box_width * 0.75
                    pad_y = box_height * 0.25

                    crop_x0 = max(0, int(x1 - pad_x))
                    crop_y0 = max(0, int(y1 - pad_y))
                    crop_x1 = min(width, int(x2 + pad_x))
                    crop_y1 = min(height, int(y2 + pad_y))

                    crop_width = crop_x1 - crop_x0
                    crop_height = crop_y1 - crop_y0

                    if crop_width > 0 and crop_height > 0:
                        cropped_rgb = rgb_frame[
                            crop_y0:crop_y1,
                            crop_x0:crop_x1,
                        ]

                        cropped_results = _pose_timed("crop_fallback", self.crop_pose.process,
                            cropped_rgb
                        )

                        if cropped_results.pose_landmarks is not None:
                            for landmark in (
                                cropped_results.pose_landmarks.landmark
                            ):
                                landmark.x = (
                                    crop_x0 + landmark.x * crop_width
                                ) / width

                                landmark.y = (
                                    crop_y0 + landmark.y * crop_height
                                ) / height

                                landmark.z *= crop_width / width

                            results = cropped_results




            # Temporary player-region fallback for video3.mp4.
            # The player is on the right side of this particular video.
            if results.pose_landmarks is None and player_boxes is None:
                x0 = int(width * 0.52)
                y0 = int(height * 0.30)

                cropped_rgb = rgb_frame[y0:height, x0:width]

                cropped_results = _pose_timed("crop_fallback", self.crop_pose.process,cropped_rgb)

                if cropped_results.pose_landmarks is not None:

                    # Convert landmarks from crop coordinates back to
                    # full-video normalized coordinates.
                    crop_width = width - x0
                    crop_height = height - y0

                    for landmark in cropped_results.pose_landmarks.landmark:
                        landmark.x = (
                            x0 + landmark.x * crop_width
                        ) / width

                        landmark.y = (
                            y0 + landmark.y * crop_height
                        ) / height

                    results = cropped_results



            frame_data = {
                "frame": frame_count,
                # Seconds from video start: frame 1 is t=0 (B5; matches ball_analyzer).
                "time": (frame_count - 1) / fps,
                "pose_detected": False
            }

            if results.pose_landmarks:
                detected_frames += 1

                frame_data.update(self.landmark_payload(
                    results.pose_landmarks.landmark, width, height
                ))

                _pose_timed("landmark_drawing", self.mp_drawing.draw_landmarks,
                    frame,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS
                )

            frames.append(frame_data)

            _pose_timed("video_write", writer.write, frame)
            if (
                progress_callback is not None
                and total_frames > 0
                and frame_count <= total_frames
            ):
                _pose_timed("progress_callback", progress_callback, frame_count, total_frames)

        cap.release()
        writer.release()

        if profile_enabled:
            total = time.perf_counter() - profile_started
            print("\n========== BULLSEYE POSE PROFILE ==========", flush=True)
            for name in (
                "decode",
                "color_convert",
                "primary_pose",
                "crop_fallback",
                "landmark_drawing",
                "video_write",
                "progress_callback",
            ):
                seconds = profile_seconds.get(name, 0.0)
                calls = profile_calls.get(name, 0)
                print(f"POSE_PROFILE {name}: {seconds:.4f}s calls={calls}", flush=True)
            remainder = total - sum(profile_seconds.values())
            print(f"POSE_PROFILE OTHER: {remainder:.4f}s", flush=True)
            print(f"POSE_PROFILE ANALYZE_VIDEO_TOTAL: {total:.4f}s", flush=True)
            print("===========================================\n", flush=True)

        if detected_frames == 0:
            raise ValueError("No pose detected in video")

        return {
            "total_frames": frame_count,
            "pose_detected_frames": detected_frames,
            "pose_detection_rate": detected_frames / frame_count,
            "fps": fps,
            "frames": frames,
            "analyzed_video": output_path
        }