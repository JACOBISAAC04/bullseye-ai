"""Read-only, scene-safe API adapter for candidate shot evidence."""

from dataclasses import asdict

from app.analysis.shot_outcome_detector import ShotOutcomeDetector


def build_shot_evidence(ball_report: dict, hoop_report: dict) -> dict:
    """Produce 2D supporting evidence, never an automatic made/missed label."""
    if not isinstance(ball_report, dict) or not isinstance(hoop_report, dict):
        raise ValueError("Observation reports must be objects")

    if (
        ball_report.get("schema_version") != "1.0"
        or hoop_report.get("schema_version") != "1.0"
    ):
        raise ValueError("Unsupported observation schema")

    total = ball_report.get("total_frames")

    if (
        type(total) is not int
        or total < 1
        or hoop_report.get("total_frames") != total
    ):
        raise ValueError("Observation frame counts disagree")

    rims = hoop_report.get("rim_frames")
    cuts = hoop_report.get("scene_cuts")
    shots = ball_report.get("shots")
    observations = ball_report.get("ball_positions")

    if (
        not isinstance(rims, list)
        or not isinstance(cuts, list)
        or not isinstance(shots, list)
        or not isinstance(observations, list)
        or len(rims) != total
        or len(cuts) != total
    ):
        raise ValueError("Invalid observation arrays")

    if any(type(flag) is not bool for flag in cuts):
        raise ValueError("Invalid scene-cut flags")

    if cuts[0]:
        raise ValueError("First frame cannot be a scene cut")

    accepted = {}

    for obs in observations:
        if not isinstance(obs, dict):
            raise ValueError("Invalid ball observation")

        frame = obs.get("frame")

        if type(frame) is not int or not 1 <= frame <= total:
            raise ValueError("Invalid observation frame")

        if frame in accepted:
            raise ValueError("Duplicate ball observation frame")

        if (
            obs.get("source") != "BallAnalyzer"
            or obs.get("provenance") != "direct_detector_output"
            or obs.get("accepted_by_existing_outlier_filter") is not True
            or obs.get("interpolated") is not False
        ):
            raise ValueError("Untrusted ball observation provenance")

        if not ShotOutcomeDetector._valid_ball(obs):
            raise ValueError("Invalid ball observation coordinates")

        accepted[frame] = obs

    detector = ShotOutcomeDetector()
    output = []
    used_numbers = set()
    used_windows = []

    for shot in shots:
        if not isinstance(shot, dict):
            raise ValueError("Invalid shot record")

        number = shot.get("shot_number")
        start = shot.get("start_frame")
        release = shot.get("release_frame")
        end = shot.get("end_frame")

        if (
            type(number) is not int
            or number < 1
            or number in used_numbers
            or any(type(v) is not int for v in (start, release, end))
            or not 1 <= start <= release <= end <= total
        ):
            raise ValueError("Invalid shot boundaries")

        if any(start <= b and a <= end for a, b in used_windows):
            raise ValueError("Overlapping shot windows")

        # Per-shot observations must be an exact, unmodified subset
        # of the persisted top-level direct detector observations.
        shot_positions = shot.get("ball_positions")

        if not isinstance(shot_positions, list):
            raise ValueError("Missing per-shot ball observations")

        expected = {
            frame: observation
            for frame, observation in accepted.items()
            if start <= frame <= end
        }

        actual = {}

        for observation in shot_positions:
            if not isinstance(observation, dict):
                raise ValueError("Invalid per-shot ball observation")

            frame = observation.get("frame")

            if type(frame) is not int or frame not in expected:
                raise ValueError("Unexpected per-shot observation frame")

            if frame in actual:
                raise ValueError("Duplicate per-shot observation")

            if observation != expected[frame]:
                raise ValueError("Per-shot observation differs from source")

            actual[frame] = observation

        if actual.keys() != expected.keys():
            raise ValueError("Incomplete per-shot observations")

        used_numbers.add(number)
        used_windows.append((start, end))

        # Only post-release frames can contribute crossing evidence.
        scene_starts = [release] + [
            frame
            for frame in range(release + 1, end + 1)
            if cuts[frame - 1]
        ]

        scene_results = []

        for index, segment_start in enumerate(scene_starts):
            segment_end = (
                scene_starts[index + 1] - 1
                if index + 1 < len(scene_starts)
                else end
            )

            positions = [
                accepted[frame]
                for frame in range(segment_start, segment_end + 1)
                if frame in accepted
            ]

            result = detector.analyze(
                {"ball_positions": positions},
                {"rim_frames": rims},
                segment_start,
                segment_end,
            )

            scene_results.append({
                "start_frame": segment_start,
                "end_frame": segment_end,
                **asdict(result),
            })

        output.append({
            "shot_number": number,
            "start_frame": start,
            "release_frame": release,
            "end_frame": end,
            "outcome": "unknown",
            "reason": (
                "Only detector-observed 2D ball/rim evidence is available; "
                "automatic make/miss classification withheld."
            ),
            "scene_segments": scene_results,
        })

    return {
        "schema_version": "1.0",
        "evidence_type": "candidate_2d_shot_evidence",
        "outcome_policy": "unknown_without_independent_validation",
        "shot_count": len(output),
        "shots": output,
        "limitations": [
            "A 2D rim crossing does not establish a made basket.",
            "Ball observations are detector predictions, not ground truth.",
            "Smoothed or reused rim coordinates are not independent detections.",
            "Scene boundaries prevent trajectory continuity.",
            "Human ground truth is not used to generate predictions.",
        ],
    }
