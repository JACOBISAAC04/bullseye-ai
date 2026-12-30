"""Conservative adapter from shot records and observed pose frames.

No outcome classification, hand-contact inference, arc estimation,
or foot-ground-contact inference occurs here. Angles, frames and the
release rule are shared with the overlay and tips (joint_angles,
shot_phases), so all three always show the same values.
"""

from app.analysis.joint_angles import pose_side_angles, release_angles
from app.analysis.shot_phases import detect_shot_phases
from app.analysis.single_video_mechanics_schema import (
    new_shot_mechanics,
    set_metric,
    set_phase_frame,
)


def _frame(value):
    if type(value) is not int or value < 1:
        raise ValueError("Invalid frame number")
    return value


def _pose_index(frames):
    if not isinstance(frames, list):
        raise ValueError("Pose frames must be a list")

    indexed = {}
    for pose in frames:
        if not isinstance(pose, dict):
            raise ValueError("Invalid pose record")
        number = _frame(pose.get("frame"))
        if number in indexed:
            raise ValueError("Duplicate pose frame")
        indexed[number] = pose

    return indexed


# Rows no code fills yet, with the reason the panel can show.
_NOT_MEASURED = {
    "ball_arc": "Reserved for a calibrated measurement; see the 2D "
                "ball-flight angle (uncalibrated, image-space)",
    "release_angle": "Reserved for a calibrated measurement; see the 2D "
                     "ball-flight angle (uncalibrated, image-space)",
    "follow_through": "No validated follow-through assessment; only "
                      "descriptive 2D arm angles are measured",
    "support_thumb_thumbing": "No validated assessment; only descriptive "
                              "hand landmarks near release are recorded",
    "shooting_finger_alignment": "No validated assessment; only descriptive "
                                 "hand landmarks near release are recorded",
    "support_hand_position": "No validated assessment; only descriptive "
                             "support-arm geometry is recorded",
    "grip_assessment": "Not measured by this version",
    "vertical_jump": "Not measured by this version",
    "landing_forward_displacement": "Not measured by this version",
    "landing_lateral_displacement": "Not measured by this version",
    "landing_balance": "Not measured by this version",
}

_JOINTS = ("elbow", "hip", "knee")


def _dense(poses):
    """Pose list where index i is frame i + 1 (None for a missing frame)."""
    last = max(poses, default=0)
    return [poses.get(number) for number in range(1, last + 1)]


def _set_angle(report, name, value, frame, phase_label):
    if value is None:
        return set_metric(
            report, name, state="not_visible",
            reason=(
                f"No pose, or a landmark below 0.5 visibility, at {phase_label} "
                f"frame {frame}"
            ),
        )
    return set_metric(
        report, name, state="observed", value=value, evidence_frames=[frame],
        reason=(
            f"Observed 2D pixel-space pose angle at {phase_label} frame "
            f"{frame}; perspective-dependent"
        ),
    )


def adapt_shot(job_id, shot, pose_frames, *, fps=None, ball_frames=None):
    """Map one tracked shot into evidence-first mechanics output.

    Uses the same frames and values as the video overlay and the tips
    (shooting_metrics): set and follow-through frames from
    ``shot_phases.detect_shot_phases``, the release rule from
    ``joint_angles.release_angles`` and the stored gated pixel-space
    angles. Pose angles are descriptive 2D values.
    """
    if not isinstance(shot, dict):
        raise ValueError("Shot must be an object")

    number = shot.get("shot_number")
    arm = shot.get("arm")
    if arm not in ("left", "right"):
        raise ValueError("Shooting arm must be left or right")

    start = _frame(shot.get("start_frame"))
    release = _frame(shot.get("release_frame"))
    end = _frame(shot.get("end_frame"))
    if not start <= release <= end:
        raise ValueError("Invalid shot frame order")

    # Same fallback as ShootingMetrics.analyze.
    if fps is None or fps <= 0:
        fps = 30

    poses = _pose_index(pose_frames)
    dense = _dense(poses)
    report = new_shot_mechanics(job_id, number, arm)

    for name, reason in _NOT_MEASURED.items():
        report = set_metric(report, name, state="not_assessed", reason=reason)

    phases = detect_shot_phases(
        {**shot, "arm": arm}, dense,
        ball_frames if isinstance(ball_frames, list) else [], fps,
    )
    set_frame = phases["set_frame"]
    follow_frame = phases["follow_through_frame"]

    report = set_phase_frame(report, "release", release)
    if set_frame is not None:
        report = set_phase_frame(report, "setup", set_frame)
    if follow_frame is not None:
        report = set_phase_frame(report, "follow_through", follow_frame)

    for phase_name, frame, label in (
        ("setup", set_frame, "set point"),
        ("follow_through", follow_frame, "follow-through"),
    ):
        if frame is None:
            for joint in _JOINTS:
                report = set_metric(
                    report, f"{joint}_angle_{phase_name}",
                    state="insufficient_evidence",
                    reason=f"{label.capitalize()} frame not detected "
                           "(insufficient pose evidence)",
                )
            continue
        values = pose_side_angles(dense[frame - 1], arm)
        for joint, value in zip(_JOINTS, values):
            report = _set_angle(
                report, f"{joint}_angle_{phase_name}", value, frame, label,
            )

    angles = release_angles(
        dense, release_frame=release, end_frame=end, fps=fps, arm=arm,
    )
    if angles["elbow_angle"] is None:
        report = set_metric(
            report, "elbow_angle_release", state="not_visible",
            reason=(
                "No visible elbow angle in the release window "
                f"(frames {release}-{angles['window_end']})"
            ),
        )
    else:
        report = set_metric(
            report, "elbow_angle_release", state="observed",
            value=angles["elbow_angle"],
            evidence_frames=[angles["angle_frame"]],
            reason=(
                "Largest observed 2D elbow angle in the release window "
                f"(frames {release}-{angles['window_end']}); "
                "perspective-dependent"
            ),
        )
    for joint in ("hip", "knee"):
        report = _set_angle(
            report, f"{joint}_angle_release", angles[f"{joint}_angle"],
            release, "release",
        )

    return report


def adapt_shots(job_id, shots, pose_frames, *, fps=None, ball_frames=None):
    if not isinstance(shots, list):
        raise ValueError("Shots must be a list")

    # Validate once and reject duplicate shot numbers.
    poses = _pose_index(pose_frames)
    indexed_frames = list(poses.values())
    result = []
    seen = set()

    for shot in shots:
        report = adapt_shot(
            job_id, shot, indexed_frames, fps=fps, ball_frames=ball_frames,
        )
        number = report["shot_number"]
        if number in seen:
            raise ValueError("Duplicate shot number")
        seen.add(number)
        result.append(report)

    return result