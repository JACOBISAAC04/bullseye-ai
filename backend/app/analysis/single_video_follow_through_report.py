"""Per-shot 2D follow-through integration for single-video reports.

Produces descriptive evidence, not biomechanical quality judgments.
Does not change the existing mechanics schema or infer shot outcomes.
"""

from app.analysis.follow_through_evidence import analyze_follow_through
from app.analysis.support_thumb_evidence import assess_support_thumb
from app.analysis.finger_rim_alignment import analyze_finger_rim_alignment
from app.analysis.support_arm_geometry import analyze_support_arm_geometry
from app.analysis.body_displacement_2d import analyze_body_displacement_2d
from app.analysis.support_hand_ball_proximity import analyze_support_hand_ball_proximity
from app.analysis.single_video_shot_analysis import analyze_single_video_shots
from app.analysis.shot_evidence_quality import summarize_shot_evidence


def analyze_shots_with_follow_through(
    job_id,
    shots,
    pose_frames,
    ball_frames,
    hand_observations=None,
    rim_frames=None,
    fps=None,
):
    if not isinstance(shots, list):
        raise ValueError("Shots must be a list")

    if hand_observations is None:
        hand_observations = []

    if not isinstance(hand_observations, list):
        raise ValueError("Hand observations must be a list")

    if rim_frames is None:
        rim_frames = []

    if not isinstance(rim_frames, list):
        raise ValueError("Rim frames must be a list")

    report = analyze_single_video_shots(
        job_id, shots, pose_frames, ball_frames, fps=fps
    )

    if len(report["shots"]) != len(shots):
        raise ValueError("Shot/report count mismatch")

    for shot, item in zip(shots, report["shots"]):
        arm = shot.get("arm")
        if arm not in ("left", "right"):
            raise ValueError("Unknown shooting hand")

        # Same follow-through frame as the panel, overlay and tips.
        follow = analyze_follow_through(
            pose_frames,
            release_frame=shot["release_frame"],
            end_frame=shot["end_frame"],
            shooting_hand=arm,
            follow_through_frame=item["mechanics"]["phases"]["follow_through"],
            fps=fps,
        )

        # This is deliberately separate from schema metrics:
        # 2D descriptive movement is not a validated grip,
        # finger, wrist-flexion or technique-quality assessment.
        item["follow_through_2d"] = follow

        item["support_thumb_evidence"] = assess_support_thumb(
            hand_observations,
            release_frame=shot["release_frame"],
            shooting_hand=arm,
        )

        item["support_arm_evidence"] = analyze_support_arm_geometry(
            pose_frames,
            release_frame=shot["release_frame"],
            shooting_hand=arm,
        )

        # These are image-space intervals, not verified jump or landing events.
        # Older shot records may omit start_frame; never infer one.
        start_frame = shot.get("start_frame")
        if (
            type(start_frame) is int
            and start_frame >= 1
            and start_frame < shot["release_frame"]
        ):
            item["setup_to_release_body_2d"] = analyze_body_displacement_2d(
                pose_frames,
                start_frame=shot["start_frame"],
                end_frame=shot["release_frame"],
            )
        else:
            item["setup_to_release_body_2d"] = {
                "status": "insufficient_evidence",
                "start_frame": None,
                "end_frame": shot["release_frame"],
                "evidence_frames": [],
                "coordinate_system": "2d_image_pixels",
                "dx_2d_pixels": None,
                "dy_2d_pixels": None,
                "distance_2d_pixels": None,
                "jump_height": None,
                "landing_assessment": None,
                "court_direction": None,
                "limitations": (
                    "Missing or invalid shot start frame; "
                    "2D body movement cannot be measured."
                ),
            }

        item["release_to_end_body_2d"] = analyze_body_displacement_2d(
            pose_frames,
            start_frame=shot["release_frame"],
            end_frame=shot["end_frame"],
        )
        item["support_hand_ball_evidence"] = analyze_support_hand_ball_proximity(
            hand_observations,
            ball_frames,
            release_frame=shot["release_frame"],
            shooting_hand=arm,
        )

        release_frame = shot["release_frame"]
        rim_box = None

        if (
            type(release_frame) is int
            and 1 <= release_frame <= len(rim_frames)
        ):
            rim_box = rim_frames[release_frame - 1]

        item["shooting_finger_evidence"] = analyze_finger_rim_alignment(
            hand_observations,
            release_frame=release_frame,
            shooting_hand=arm,
            rim_box=rim_box,
        )

        evidence = []
        if follow["status"] == "observed_descriptive_only":
            evidence = [
                follow["release_frame"],
                follow["follow_through_frame"],
            ]

        item["follow_through_evidence_frames"] = evidence

        # Existing shot outcomes remain unverified.
        if item["shot_outcome"] != "unknown":
            raise ValueError("Unexpected inferred shot outcome")
        item["evidence_quality"] = summarize_shot_evidence(item)

    report["method"] = "single_video_observed_evidence_with_follow_through"
    report["limitations"].append(
        "Follow-through is descriptive 2D arm motion, not a "
        "verified judgment of wrist snap, finger direction, "
        "support-hand mechanics, or shooting success."
    )
    report["limitations"].append(
        "Support-thumb landmarks are descriptive 2D observations; "
        "thumb force, ball contact, and thumbing remain unverified."
    )
    report["limitations"].append(
        "Index/middle finger-to-rim angles are projected 2D "
        "observations only; 3D alignment, finger force, and "
        "technique quality remain unverified."
    )
    report["limitations"].append(
        "Support-arm elbow angles are descriptive projected 2D "
        "measurements only; support-hand placement, ball contact, "
        "grip pressure, and grip quality remain unverified."
    )
    return report