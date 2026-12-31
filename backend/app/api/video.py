import time





import json





import logging





import shutil





from copy import deepcopy





from pathlib import Path





from uuid import UUID, uuid4











from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Path as ApiPath, Request, UploadFile





from fastapi.responses import FileResponse, JSONResponse





from starlette.concurrency import run_in_threadpool





from app.api.accounts import _require_user, _require_csrf, _store
from app.coaching.coaching_pipeline import CoachingReportPipeline





from app.coaching.measurement_coaching_pipeline import MeasurementCoachingPipeline











from app.analysis.pose_analyzer import PoseAnalyzer





from app.analysis.shooting_phase_detector import ShootingPhaseDetector





from app.analysis.ball_analyzer import BallAnalyzer





from app.analysis.hoop_detector import HoopDetector
from app.analysis.hoop_detector import imgsz_from_env as hoop_imgsz_from_env
from app.analysis import input_quality
from app.analysis.input_quality import VideoQualityError
from app.analysis.hoop_sanity import filter_rims_below_hips
from app.analysis import analysis_jobs
from app.analysis.analysis_jobs import JobLimitError
import threading as _jobs_threading





from app.analysis.shot_tracker import (





    ShotTracker,





    remove_ball_outliers,





    interpolate_ball_gaps,





)





from app.analysis.shooting_metrics import ShootingMetrics





from app.analysis.shooting_analysis_renderer import ShootingAnalysisRenderer
from app.analysis.kinematic_sequence import analyze_sequence, set_frames_of, shot_summary
from app.analysis.side_swap_filter import reject_side_swaps
from app.analysis import job_comparison_video
from app.analysis import vertical_export





from app.analysis.browser_video import ensure_browser_video
from app.analysis.video_orientation import normalize_analysis_video











from tools.detect_yolo26_local import detect_video
from app.analysis.live_progress import live_progress











from app.coaching.ball_observation_store import (





    build_ball_observation_report,





    save_report,





)











from app.analysis.shot_evidence_api import build_shot_evidence





from app.analysis.post_window_evidence import (





    ShotNotFoundError,





    collect_post_window_evidence,





)

















router = APIRouter(prefix="/video", tags=["Video"])





logger = logging.getLogger(__name__)











UPLOAD_DIR = Path("data/videos")





ANALYZED_DIR = Path("data/analyzed")











UPLOAD_DIR.mkdir(parents=True, exist_ok=True)





ANALYZED_DIR.mkdir(parents=True, exist_ok=True)

















def _whole_video_phases(frames):
    """Whole-video set/release/follow-through estimate (optional).

    Its output is informational only, so a failure (e.g. fewer than 20 pose
    frames) is logged and reported as unavailable instead of failing a
    completed analysis.
    """
    try:
        phases = ShootingPhaseDetector().detect(frames)
    except Exception:
        logger.exception("Whole-video phase detection failed; reporting unavailable")
        return {"status": "unavailable"}
    return {**phases, "status": "available"}


def run_full_analysis(video_path: Path, job_id: str, progress_callback=None, output_root=None,
                      shooting_hand=None):
    """Run the whole pipeline and write its outputs to ``<root>/<job_id>/``.

    ``output_root`` defaults to ``ANALYZED_DIR`` (``data/analyzed``), which is
    what the API uses. Other callers (the M1 harness) pass their own root; the
    job folder must then be new, and ``job_id`` must be a plain folder name.
    """
    # Declared shooting hand ('right' / 'left' / None = auto-detect per shot);
    # validated before any work. See app/analysis/shooting_hand.py.
    from app.analysis.shooting_hand import apply_declared_hand, validate_shooting_hand
    shooting_hand = validate_shooting_hand(shooting_hand)

    if output_root is None:
        output_dir = ANALYZED_DIR / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        if (
            not isinstance(job_id, str)
            or job_id in ("", ".", "..")
            or "/" in job_id
            or "\\" in job_id
            or ":" in job_id
        ):
            raise ValueError("job_id must be a plain folder name")
        output_dir = Path(output_root) / job_id
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(exist_ok=False)

    # Rotation-tagged (phone) video: every stage below must read upright
    # frames. Writes <job>/orientation_normalized.mp4 (same frame count and
    # fps, no rotation metadata, so the renderer does not rotate again);
    # unrotated input keeps its original path. Unsupported rotations fail
    # closed rather than analysing sideways frames.
    video_path = normalize_analysis_video(video_path, output_dir)











    # -------------------------------------------





    # PERFORMANCE PROFILING





    # -------------------------------------------











    pipeline_start = time.perf_counter()





    last_stage = pipeline_start











    timings = {}











    def report_time(stage):





        nonlocal last_stage











        now = time.perf_counter()





        elapsed = now - last_stage











        timings[stage] = round(elapsed, 2)











        print(





            f"TIMING {stage}: {elapsed:.2f}s",





            flush=True,





        )











        last_stage = now











    # -------------------------------------------





    # OUTPUT FILE PATHS





    # -------------------------------------------











    detections_path = output_dir / "detections.json"





    metrics_path = output_dir / "shooting_metrics.json"





    rendered_path = output_dir / "shooting_analysis.mp4"











    # Opt-in only: each worker owns its model and video reader.
    # MediaPipe pose still depends on completed player detections.
    from concurrent.futures import ThreadPoolExecutor
    import os as _parallel_os

    _parallel_detection_enabled = (
        _parallel_os.environ.get("BULLSEYE_PARALLEL_DETECTION", "0") == "1"
    )
    _crop_vis_enabled = (
        _parallel_os.environ.get("BULLSEYE_CROP_VISUALIZATION", "0") == "1"
    )
    _hybrid_vis_enabled = (
        _parallel_os.environ.get("BULLSEYE_HYBRID_VISUALIZATION", "0") == "1"
    )

    def _run_ball_worker():
        began = time.perf_counter()
        result = BallAnalyzer(imgsz=640, runtime="openvino_gpu").analyze_video(
            str(video_path),
            enable_crop_recovery=_crop_vis_enabled,
            enable_hybrid_fallback=_hybrid_vis_enabled,
            progress_callback=(
                None if _parallel_detection_enabled or progress_callback is None
                else lambda done, total: progress_callback("ball", done, total)
            ),
        )
        return result, time.perf_counter() - began

    _hoop_imgsz = hoop_imgsz_from_env(_parallel_os.environ)

    # Input-quality gate (fix 2): reject unusable video (resolution, fps,
    # unreadable) before the expensive stages; VideoQualityError -> HTTP 422.
    # The rim pre-check only warns (owner decision 2026-11-28).
    _input_probe = input_quality.probe_video(video_path)
    _input_format_warnings = input_quality.check_video_format(_input_probe)
    _hoop_detector = HoopDetector(imgsz=_hoop_imgsz)
    _rim_precheck = input_quality.sample_rim_presence(
        video_path, _hoop_detector.detect_frame
    )
    _input_format_warnings = _input_format_warnings + input_quality.check_rim_presence(
        _rim_precheck
    )
    report_time("INPUT_QUALITY_PRECHECK")

    def _run_hoop_worker():
        began = time.perf_counter()
        result = _hoop_detector.analyze_video(
            str(video_path),
            detect_every=5,
            progress_callback=(
                None if _parallel_detection_enabled or progress_callback is None
                else lambda done, total: progress_callback("hoop", done, total)
            ),
        )
        return result, time.perf_counter() - began

    _parallel_pool = None
    _ball_future = None
    _hoop_future = None
    if _parallel_detection_enabled:
        print(
            "PARALLEL DETECTION: player/pose + ball + hoop; "
            "two independent background workers",
            flush=True,
        )
        _parallel_pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="bullseye-detection"
        )
        try:
            _ball_future = _parallel_pool.submit(_run_ball_worker)
            _hoop_future = _parallel_pool.submit(_run_hoop_worker)
        except BaseException:
            _parallel_pool.shutdown(wait=True, cancel_futures=True)
            raise

    try:
        # -------------------------------------------





        # STAGE 1: YOLO26 PLAYER DETECTION





        # -------------------------------------------











        print(





            "1/7 Running local YOLO26...",





            flush=True,





        )











        detect_video(





            video_path,





            detections_path,





            progress_callback=(
                (lambda done, total: progress_callback('yolo26', done, total))
                if progress_callback is not None else None
            ),
        )











        report_time("YOLO26")











        # -------------------------------------------





        # STAGE 2: MEDIAPIPE POSE ANALYSIS





        # -------------------------------------------











        print(





            "2/7 Analyzing player pose...",





            flush=True,





        )











        pose_analyzer = PoseAnalyzer()











        try:





            pose_result = pose_analyzer.analyze_video(





                str(video_path),





                player_detections_path=str(detections_path),
                output_dir=output_dir,





                progress_callback=(
                    (lambda done, total: progress_callback('pose', done, total))
                    if progress_callback is not None else None
                ),
            )











        finally:





            for name in ("pose", "crop_pose"):





                detector = getattr(





                    pose_analyzer,





                    name,





                    None,





                )











                if detector is not None:





                    detector.close()











        pose_result["shooting_phases"] = (





            _whole_video_phases(pose_result["frames"])





        )











        report_time("POSE_AND_PHASES")











        # -------------------------------------------





        # STAGE 3: BASKETBALL DETECTION





        # -------------------------------------------











        print(





            "3/7 Detecting basketball...",





            flush=True,





        )











        if _parallel_detection_enabled:
            ball_result, _ball_worker_seconds = _ball_future.result()
            if progress_callback is not None:
                _n = ball_result["total_frames"]
                progress_callback("ball", _n, _n)
        else:
            ball_result, _ball_worker_seconds = _run_ball_worker()











        # Preserve direct detector predictions before outlier filtering.





        # remove_ball_outliers() mutates the frames it receives.





        raw_ball_frames = deepcopy(ball_result["frames"])











        # Keep existing tracking filter settings unchanged.





        ball_result["frames"] = remove_ball_outliers(





            ball_result["frames"],





            max_speed_factor=3.0,





        )











        # These are accepted detector predictions, before interpolation.





        filtered_ball_frames = deepcopy(ball_result["frames"])











        # Preserve the existing interpolated stream for shot tracking.





        ball_result["frames"] = interpolate_ball_gaps(





            ball_result["frames"],





            max_gap=35,





        )











        report_time("BALL_DETECTION")
        if _parallel_detection_enabled:
            timings["BALL_MODEL_ACTIVE_SECONDS"] = round(_ball_worker_seconds, 2)











        # -------------------------------------------





        # STAGE 4: HOOP DETECTION





        # -------------------------------------------











        print(





            "4/7 Detecting hoop...",





            flush=True,





        )











        if _parallel_detection_enabled:
            hoop_result, _hoop_worker_seconds = _hoop_future.result()
            if progress_callback is not None:
                _n = len(hoop_result["rim_frames"])
                progress_callback("hoop", _n, _n)
        else:
            hoop_result, _hoop_worker_seconds = _run_hoop_worker()











        # Fix 4: drop rims below the shooter's hip line (e.g. a shadow
        # on the ground); frames without a pose keep their rim.
        rim_frames, _rims_dropped_below_hips = filter_rims_below_hips(
            hoop_result["rim_frames"], pose_result["frames"]
        )





        scene_cuts = hoop_result["scene_cuts"]











        # Preserve processed hoop positions for later ball-to-hoop analysis.





        # These positions are scene-aware, median-smoothed estimates.





        # YOLO runs every fifth frame; skipped frames reuse detections.





        hoop_observations = {





            "schema_version": "1.0",





            "source": "HoopDetector",





            "position_type": "scene_aware_smoothed_or_reused",





            "detect_every": 5,
            "imgsz": _hoop_imgsz,
            "sanity_filter": {
                "rule": "drop rim when its centre is below the shooter's lower hip",
                "dropped_frame_count": len(_rims_dropped_below_hips),
            },





            "total_frames": len(rim_frames),





            "rim_position_available_count": sum(





                rim is not None for rim in rim_frames





            ),





            "scene_cut_count": sum(bool(cut) for cut in scene_cuts),





            "rim_frames": rim_frames,





            "scene_cuts": scene_cuts,





            "limitations": [





                "Not every frame has an independent YOLO hoop detection.",





                "Coordinates are processed estimates, not verified rim contact.",





                "Hoop proximity alone cannot determine made or missed.",





            ],





        }











        save_report(





            hoop_observations,





            output_dir / "hoop_observations.json",





        )











        report_time("HOOP_DETECTION")
        if _parallel_detection_enabled:
            timings["HOOP_MODEL_ACTIVE_SECONDS"] = round(_hoop_worker_seconds, 2)











    finally:
        if _parallel_pool is not None:
            _parallel_pool.shutdown(wait=True, cancel_futures=True)

    # -------------------------------------------





    # STAGE 5: SHOT TRACKING





    # -------------------------------------------











    print(





        "5/7 Detecting shots...",





        flush=True,





    )











    shot_result = ShotTracker().detect(





        pose_result["frames"],





        ball_result["frames"],





        rim_frames,





        scene_cuts,





        fps=ball_result["fps"],





    )











    # OPTIONAL MULTI-PLAYER SHOOTER RECOVERY (ZERO-SHOT FALLBACK)





    # Never replace an existing shot found by the original tracker.





    if not shot_result["shots"]:





        try:





            from app.analysis.shooter_pose_recovery import try_recover_shots





            recovered_frames, recovered_result, shooter_audit = try_recover_shots(





                video_path=video_path,





                detections_path=detections_path,





                pose_frames=pose_result["frames"],





                filtered_ball_frames=filtered_ball_frames,





                tracker_ball_frames=ball_result["frames"],





                rim_frames=rim_frames,





                scene_cuts=scene_cuts,





                fps=ball_result["fps"],





            )





            if recovered_result is not None and recovered_frames is not None:





                shot_result = recovered_result





                pose_result["frames"] = recovered_frames





                pose_result["pose_detected_frames"] = sum(





                    bool(frame.get("pose_detected")) for frame in recovered_frames





                )





                pose_result["pose_detection_rate"] = (





                    pose_result["pose_detected_frames"] / len(recovered_frames)





                    if recovered_frames else 0.0





                )





                pose_result["shooting_phases"] = (





                    _whole_video_phases(recovered_frames)





                )





                logger.info(





                    "Shooter-aware recovery accepted %s shots for job %s",





                    len(shot_result["shots"]), job_id





                )





            else:





                logger.info(





                    "Shooter-aware recovery did not validate a shot: %s",





                    shooter_audit.get("status"),





                )





            with (output_dir / "shooter_recovery_diagnostic.json").open(





                "w", encoding="utf-8"





            ) as audit_file:





                json.dump(shooter_audit, audit_file, indent=2)





        except Exception:





            logger.exception(





                "Optional shooter recovery failed for %s; keeping original results",





                job_id,





            )











    report_time("SHOT_TRACKING")

    # Declared shooting hand: after shot detection (and recovery), before the
    # ball-observation report and any per-side metric, so every saved report
    # carries the same shot arm (B17: Phase 5 rejected mismatched arms).
    shooting_hand_report = apply_declared_hand(shot_result["shots"], shooting_hand)

    # Joints that jump to the other side of the body for a few frames count as
    # not visible in every measurement below. After shot detection, so the
    # detected shots cannot change. Optional: must not fail the analysis.
    side_swap_report = None
    try:
        pose_result["frames"], side_swap_report = reject_side_swaps(
            pose_result["frames"], float(ball_result["fps"])
        )
    except Exception:
        logger.exception("Side-swap filter failed for job %s", job_id)











    # -------------------------------------------





    # PHASE 5.4: DETECTOR BALL OBSERVATION EVIDENCE





    # -------------------------------------------











    ball_observations = build_ball_observation_report(





        raw_ball_frames,





        filtered_ball_frames,





        shot_result["shots"],





        fps=ball_result["fps"],





    )











    ball_observations_path = output_dir / "ball_observations.json"





    save_report(ball_observations, ball_observations_path)

    # Optional visualization-only observations.
    # Do not insert recovered candidates into ShotTracker inputs.
    if (_crop_vis_enabled or _hybrid_vis_enabled) and not shot_result["shots"]:
        import math as _crop_vis_math

        _visual_positions = [
            dict(item)
            for item in ball_observations.get("ball_positions", [])
            if isinstance(item, dict)
        ]

        _seen_frames = {
            item.get("frame")
            for item in _visual_positions
        }

        _added = 0

        for _record in raw_ball_frames:
            _candidate = _record.get("hybrid_recovery_supported")
            _source = "hybrid_temporally_supported_unverified"
            if _candidate is None:
                _candidate = _record.get("crop_recovery_supported")
                _source = "crop_temporally_supported_unverified"

            if not isinstance(_candidate, dict):
                continue

            _number = _record.get("frame")

            if type(_number) is not int:
                continue

            if _number in _seen_frames:
                continue

            try:
                _x = float(_candidate["x"])
                _y = float(_candidate["y"])
                _confidence = float(_candidate["confidence"])
            except (KeyError, TypeError, ValueError):
                continue

            if not all(
                _crop_vis_math.isfinite(value)
                for value in (_x, _y, _confidence)
            ):
                continue

            _visual_positions.append({
                "frame": _number,
                "x": _x,
                "y": _y,
                "confidence": _confidence,
                "provenance": _source,
                "interpolated": False,
            })

            _seen_frames.add(_number)
            _added += 1

        if _added:
            _visual_positions.sort(
                key=lambda item: item["frame"]
            )

            _visual_report = {
                "method": "optional_crop_and_hybrid_visualization",
                "shot_count": 0,
                "shots": [],
                "limitations": [
                    "Recovery positions are unverified candidates",
                    "No recovered position establishes a shot",
                ],
                "ball_positions": _visual_positions,
            }

            save_report(
                _visual_report,
                output_dir / "ball_visualization_candidates.json",
            )

        print(
            "CROP VISUALIZATION SUPPORTED POSITIONS:",
            _added,
            flush=True,
        )











    print(





        "Ball observations saved:",





        ball_observations["accepted_observation_count"],





        "accepted detections;",





        ball_observations["rejected_outlier_count"],





        "rejected outliers",





        flush=True,





    )











    # -------------------------------------------





    # STAGE 6: SHOOTING METRICS





    # -------------------------------------------











    print(





        "6/7 Calculating metrics...",





        flush=True,





    )











    metrics_result = ShootingMetrics().analyze(





        shot_result,





        pose_result,





        ball_result,





        rim_frames=rim_frames,





        fps=ball_result["fps"],





    )











    _accepted_ball_rate = (
        sum(bool(frame.get("ball_detected")) for frame in filtered_ball_frames)
        / len(filtered_ball_frames)
        if filtered_ball_frames else 0.0
    )
    metrics_result["shooting_hand"] = shooting_hand_report
    metrics_result["side_swap_filter"] = side_swap_report
    metrics_result["input_quality"] = input_quality.build_report(
        _input_probe,
        _input_format_warnings,
        _rim_precheck,
        input_quality.coverage_warnings(
            rim_frames, _accepted_ball_rate, len(shot_result["shots"])
        ),
    )

    # Kinematic sequence (EXPERIMENTAL, 2D): optional, must not fail the
    # analysis. Without it the video is drawn with an empty chart.
    try:
        sequence_report = analyze_sequence(
            shot_result["shots"], pose_result["frames"], float(ball_result["fps"]),
            set_frames_of(metrics_result["shots"]),
        )
        for _index, _metric_shot in enumerate(metrics_result["shots"]):
            _metric_shot["kinematic_sequence"] = shot_summary(sequence_report, _index)
    except Exception:
        logger.exception("Kinematic sequence failed for job %s", job_id)
        for _metric_shot in metrics_result["shots"]:
            _metric_shot.pop("kinematic_sequence", None)
        sequence_report = analyze_sequence(shot_result["shots"], [], 30.0)

    with metrics_path.open(





        "w",





        encoding="utf-8",





    ) as f:





        json.dump(





            metrics_result,





            f,





            indent=2,





        )











    report_time("METRICS")











    # -------------------------------------------





    # STAGE 7: VIDEO RENDERING





    # -------------------------------------------











    print(





        "7/7 Rendering analyzed video...",





        flush=True,





    )











    renderer = ShootingAnalysisRenderer()
    renderer.render(





        str(video_path),





        shot_result,





        metrics_result,





        str(rendered_path),





        rim_frames=rim_frames,





        pose_frames=pose_result["frames"],





        progress_callback=(
            (lambda done, total: progress_callback('render', done, total))
            if progress_callback is not None else None
        ),
        sequence_report=sequence_report,
    )

    # Saved drawing data: the 9:16 export and the comparison video read it.
    try:
        from app.coaching.coaching_decision_engine import write_json_atomic
        write_json_atomic(
            output_dir / vertical_export.OVERLAY_FILENAME,
            vertical_export.build_overlay_data(
                source_name=video_path.name, fps=pose_result["fps"],
                shots=shot_result["shots"], metrics=metrics_result,
                pose_frames=pose_result["frames"], rim_frames=rim_frames,
                sequence_report=sequence_report, layout=renderer.layout_info,
            ),
            compact=True,
        )
    except Exception:
        logger.exception("Overlay data not saved for job %s", job_id)











    report_time("RENDERING")











    # -------------------------------------------





    # VALIDATE RENDERED OUTPUT





    # -------------------------------------------











    if (





        not rendered_path.is_file()





        or rendered_path.stat().st_size == 0





    ):





        raise RuntimeError(





            "Rendered video was not created"





        )











    # -------------------------------------------





    # PHASE 6: BROWSER-COMPATIBLE H.264 VIDEO





    # -------------------------------------------





    # Keep the original MP4; conversion must not block shot analysis.





    browser_video_status = "unavailable"





    try:





        browser_result = ensure_browser_video(rendered_path)





        browser_video_status = "available"





        logger.info(





            "Browser video %s for job %s: %s",





            "created" if browser_result.created else "reused",





            job_id,





            browser_result.path.name,





        )





    except Exception:





        logger.exception(





            "Optional H.264 conversion failed for job %s; "





            "preserving original video and analysis outputs",





            job_id,





        )











    report_time("BROWSER_H264")











    # -------------------------------------------





    # PHASE 4: EVIDENCE-AWARE COACHING REPORT





    # -------------------------------------------











    print(





        "Generating shooting-form comparison...",





        flush=True,





    )











    coaching_path = output_dir / "coaching_report.json"











    coaching_report = CoachingReportPipeline().analyze({





        "analysis": pose_result,





        "metrics": metrics_result,





    })











    if coaching_report["shot_count"] != len(shot_result["shots"]):





        raise RuntimeError(





            "Coaching shot count does not match tracked shots"





        )











    with coaching_path.open("w", encoding="utf-8") as file:





        json.dump(





            coaching_report,





            file,





            indent=2,





        )











    print(





        "Coaching report generated successfully.",





        flush=True,





    )











    # -------------------------------------------





    # PREPARE SHOT SUMMARY





    # -------------------------------------------











    shots = [





        {





            "shot_number": shot["shot_number"],





            "arm": shot["arm"],





            "start_frame": shot["start_frame"],





            "release_frame": shot["release_frame"],





            "end_frame": shot["end_frame"],





            "trajectory_points": len(





                shot["trajectory"]





            ),





        }





        for shot in shot_result["shots"]





    ]











    # -------------------------------------------





    # PHASE 5: MEASUREMENT-BACKED COACHING





    # -------------------------------------------





    # Reuse in-memory pose/metrics and pre-interpolation ball evidence.





    # No second YOLO, MediaPipe, or ball-detector pass is required.











    print("Generating measured coaching feedback...", flush=True)











    # Supplemental coaching must not invalidate a completed shot analysis.





    # A failure is surfaced in the response and logged; no broken URL is returned.





    measured_coaching = None











    try:





        phase5_input = {





            "analysis": pose_result,





            "metrics": metrics_result,





            "shot_count": len(shots),





            "shots": shots,





        }





        phase5_reports = MeasurementCoachingPipeline().analyze(





            phase5_input, ball_observations





        )











        # Store intermediate evidence for audits and troubleshooting.





        phase5_paths = {





            "temporal": "temporal_form.json",





            "mechanics": "mechanics_evidence.json",





            "technique": "technique_reference_review.json",





            "sources": "source_registry_review.json",





            "review": "coaching_review_questions.json",





            "measured": "measured_coaching_report.json",





        }





        for name, filename in phase5_paths.items():





            with (output_dir / filename).open("w", encoding="utf-8") as handle:





                json.dump(phase5_reports[name], handle, indent=2)











        measured_coaching = phase5_reports["measured"]





        print("Measured coaching report generated.", flush=True)











    except Exception:





        logger.exception(





            "Supplemental measured coaching failed for job %s; "





            "preserving completed video, metrics, and Phase 4 coaching",





            job_id,





        )





        (output_dir / "measured_coaching_report.json").unlink(





            missing_ok=True





        )











    report_time("MEASURED_COACHING")











    # -------------------------------------------





    # Phase 30 enrichment is optional: it must not fail a completed analysis.
    try:
        _apply_phase30_mechanics(
            video_path, job_id, shot_result, pose_result, filtered_ball_frames,
            rim_frames, metrics_path, output_dir, fps=ball_result["fps"],
        )
        phase30_mechanics_status = "available"
    except Exception:
        logger.exception("Phase 30 mechanics enrichment failed for job %s", job_id)
        phase30_mechanics_status = "unavailable"

    report_time("PHASE30_MECHANICS")

    # Evidence-gated tips (D4): optional, reads the saved metrics JSON only,
    # must not fail a completed analysis, never overwrites an existing file.
    try:
        from app.coaching.coaching_decision_engine import write_json_atomic
        from app.coaching.evidence_tips import build_tips

        tips_report = build_tips(
            json.loads(metrics_path.read_text(encoding="utf-8")),
            job_id=str(job_id),
        )
        write_json_atomic(output_dir / "shot_tips.json", tips_report)
        tips_status = tips_report["status"]
    except Exception:
        logger.exception("Evidence tips failed for job %s", job_id)
        tips_status = "unavailable"

    report_time("EVIDENCE_TIPS")

    # -------------------------------------------





    # FINAL PERFORMANCE SUMMARY





    # -------------------------------------------











    total_time = (





        time.perf_counter() - pipeline_start





    )











    timings["TOTAL_PIPELINE"] = round(





        total_time,





        2,





    )











    print(





        "\n========== BULLSEYE PERFORMANCE ==========",





        flush=True,





    )











    for stage, elapsed in timings.items():





        print(





            f"TIMING {stage}: {elapsed:.2f}s"





            if stage == "TOTAL_PIPELINE"





            else f"{stage}: {elapsed:.2f}s",





            flush=True,





        )











    print(





        f"Shots detected: {len(shots)}",





        flush=True,





    )











    print(





        "==========================================\n",





        flush=True,





    )











    print(





        f"Analysis complete: {len(shots)} shots",





        flush=True,





    )











    # RETURN ANALYSIS





    # -------------------------------------------











    return {





        "analysis": pose_result,





        "shot_count": len(shots),





        "shots": shots,





        "metrics": metrics_result,





        "processing_time_seconds": round(total_time, 2),





        "stage_timings": timings,
        "ball_runtime": ball_result.get("runtime"),





        "browser_video_status": browser_video_status,
        "phase30_mechanics_status": phase30_mechanics_status,
        "tips_status": tips_status,





        "measured_coaching_summary": (





            {





                "status": "available",





                "intended_form_match": measured_coaching["intended_form_match"],





                "corrections_generated": measured_coaching["corrections_generated"],





                "shot_reviews": [





                    {





                        "shot_number": shot["shot_number"],





                        "review_candidate_count": shot["review_candidate_count"],





                        "timing_quality": shot["timing_quality"],





                    }





                    for shot in measured_coaching["shots"]





                ],





            }





            if measured_coaching is not None





            else {





                "status": "unavailable",





                "detail": "Measured coaching failed; see backend logs.",





            }





        ),





        "coaching_summary": {





            "intended_form_match": coaching_report["intended_form_match"],





            "first_review_suggestion": coaching_report[





                "first_review_suggestion"





            ],





            "shots": coaching_report["shots"],





        },





    }

















# -------------------------------------------





# UPLOAD + ANALYZE ENDPOINT





# -------------------------------------------












def _apply_phase30_mechanics(
    video_path, job_id, shot_result, pose_result, filtered_ball_frames,
    rim_frames, metrics_path, output_dir, fps=None,
):
    """Merge Phase 30 mechanics evidence into shooting_metrics.json.

    Optional enrichment: raises on inconsistent inputs, and the caller
    reports it as unavailable. metrics_path is replaced atomically only
    after every check passes."""
    # PHASE 30 LIVE SINGLE-VIDEO MECHANICS INTEGRATION
    import os
    from app.analysis.release_window_hands import (
        observe_release_window_hands,
    )
    from app.analysis.single_video_follow_through_report import (
        analyze_shots_with_follow_through,
    )

    # Phase 40: observed 2D hand landmarks near shot releases only.
    # Never infer thumbing, thumb force, or ball contact from pose.
    hand_observations = observe_release_window_hands(
        str(video_path),
        shots=shot_result["shots"],
        pose_frames=pose_result["frames"],
        total_frames=len(pose_result["frames"]),
    )

    phase30_report = analyze_shots_with_follow_through(
        job_id=job_id,
        shots=shot_result["shots"],
        pose_frames=pose_result["frames"],
        ball_frames=filtered_ball_frames,
        hand_observations=hand_observations,
        rim_frames=rim_frames,
        # Same fps as ShootingMetrics, so the release window matches.
        fps=fps,
    )

    phase30_shots = phase30_report["shots"]

    if len(phase30_shots) != len(shot_result["shots"]):
        raise RuntimeError("Phase 30 shot count mismatch")

    with metrics_path.open("r", encoding="utf-8") as handle:
        live_metrics = json.load(handle)

    original_shots = live_metrics.get("shots")

    if original_shots is None:
        original_shots = live_metrics.get("shooting_metrics", {}).get("shots")

    if not isinstance(original_shots, list):
        raise RuntimeError("Original shooting metrics shots missing")

    if len(original_shots) != len(phase30_shots):
        raise RuntimeError("Original metrics shot count mismatch")

    enriched_shots = []

    for original, evidence in zip(original_shots, phase30_shots):
        if original.get("shot_number") != evidence.get("shot_number"):
            raise RuntimeError("Shot numbers do not align")

        merged = dict(original)

        for key in (
            "mechanics",
            "trajectory_2d",
            "follow_through_2d",
            "support_thumb_evidence",
            "shooting_finger_evidence",
            "support_arm_evidence",
            "support_hand_ball_evidence",
            "setup_to_release_body_2d",
            "release_to_end_body_2d",
            "evidence_quality",
        ):
            if key in evidence:
                merged[key] = evidence[key]

        enriched_shots.append(merged)

    if isinstance(live_metrics.get("shots"), list):
        live_metrics["shots"] = enriched_shots
    else:
        live_metrics["shooting_metrics"]["shots"] = enriched_shots

    import tempfile

    temporary_metrics = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(output_dir),
            prefix=".phase30_metrics_",
            suffix=".json",
            delete=False,
        ) as handle:
            temporary_metrics = Path(handle.name)
            json.dump(live_metrics, handle, indent=2)

        os.replace(temporary_metrics, metrics_path)
    finally:
        if temporary_metrics is not None:
            temporary_metrics.unlink(missing_ok=True)

    # END PHASE 30 LIVE SINGLE-VIDEO MECHANICS INTEGRATION


# BULLSEYE_PHASE_26E_CACHE
# Reuse only completed, fingerprint-compatible jobs.

def _bullseye_cache_fingerprint():
    import hashlib
    from pathlib import Path

    digest = hashlib.sha256()

    paths = []

    for folder in (Path("app"), Path("tools")):
        if folder.is_dir():
            paths.extend(
                p for p in folder.rglob("*")
                if p.is_file()
                and p.suffix.lower() in {
                    ".py", ".pt", ".yaml", ".yml", ".toml"
                }
            )

    for path in sorted(paths, key=str):
        digest.update(str(path).encode("utf-8"))

        with path.open("rb") as handle:
            for chunk in iter(
                lambda: handle.read(1048576),
                b"",
            ):
                digest.update(chunk)

    return digest.hexdigest()


def _bullseye_cache_hash(path):
    import hashlib

    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for chunk in iter(
            lambda: handle.read(1048576),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def _bullseye_cache_complete(directory):
    return all(
        (directory / name).is_file()
        and (directory / name).stat().st_size > 0
        for name in (
            "shooting_metrics.json",
            "ball_observations.json",
            "hoop_observations.json",
            "shooting_analysis.mp4",
            "shooting_analysis_browser.mp4",
        )
    )


def _bullseye_cache_lookup(video_path):
    import json

    fingerprint = _bullseye_cache_fingerprint()
    content_hash = _bullseye_cache_hash(video_path)

    for directory in ANALYZED_DIR.iterdir():
        if not directory.is_dir():
            continue

        manifest = directory / "phase26e_cache.json"

        if not manifest.is_file():
            continue

        try:
            data = json.loads(
                manifest.read_text(encoding="utf-8")
            )

            if data.get("schema") != 1:
                continue

            if data.get("fingerprint") != fingerprint:
                continue

            if data.get("sha256") != content_hash:
                continue

            if not _bullseye_cache_complete(directory):
                continue

            response = data.get("response")

            if not isinstance(response, dict):
                continue

            if str(response.get("job_id")) != directory.name:
                continue

            return response

        except (OSError, ValueError, TypeError):
            continue

    return None


def _bullseye_cache_commit(video_path, job_id, response):
    import json
    import os
    from fastapi.encoders import jsonable_encoder

    if not isinstance(response, dict):
        return

    encoded = jsonable_encoder(response)

    if not isinstance(encoded, dict):
        return

    if str(encoded.get("job_id")) != str(job_id):
        return

    directory = ANALYZED_DIR / str(job_id)

    if not _bullseye_cache_complete(directory):
        return

    data = {
        "schema": 1,
        "fingerprint": _bullseye_cache_fingerprint(),
        "sha256": _bullseye_cache_hash(video_path),
        "response": encoded,
    }

    destination = directory / "phase26e_cache.json"
    temporary = directory / "phase26e_cache.json.tmp"

    try:
        temporary.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


@router.post("/analyze")





async def analyze_video(
    file: UploadFile = File(...),
    request: Request = None,
    player_id: str | None = Form(None),
    shooting_hand: str = Form("right"),
    request_id: str | None = Header(None, alias='X-Bullseye-Request-ID'),
    user: dict = Depends(_require_user),
    store = Depends(_store),
):











    # Authentication is enforced by _require_user before this handler.
    _require_csrf(request)
    if shooting_hand not in ("right", "left"):
        raise HTTPException(
            status_code=400,
            detail="Shooting hand must be right or left",
        )

    if user["role"] == "coach":
        if not player_id:
            raise HTTPException(
                status_code=400,
                detail="Coach must select a player profile",
            )
        if not any(
            profile["id"] == player_id
            for profile in store.list_players(user["id"])
        ):
            raise HTTPException(
                status_code=404,
                detail="Player profile not found",
            )
    elif player_id is not None:
        raise HTTPException(
            status_code=403,
            detail="Player accounts cannot select coach profiles",
        )

    if not file.filename:





        raise HTTPException(





            status_code=400,





            detail="No file provided",





        )











    extension = Path(





        file.filename





    ).suffix.lower()











    if extension not in {





        ".mp4",





        ".mov",





        ".avi",





        ".mkv",





    }:





        raise HTTPException(





            status_code=400,





            detail="Unsupported video format",





        )











    job_id = str(uuid4())
    # Ownership is recorded only after the video passes the upload checks
    # below (B16: a rejected upload left a ghost history row). The coach/
    # player association is checked above and enforced again by the database.
    if request_id is not None:
        try:
            from uuid import UUID
            UUID(request_id)
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(status_code=400, detail='Invalid progress request ID')

    # Per-user and queue limits (security review R1), checked before the
    # upload is received; submit() re-checks atomically after saving.
    jobs = _analysis_jobs()
    try:
        jobs.store.check_can_submit(str(user["id"]))
    except JobLimitError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.user_message},
        ) from None


    if request_id is not None:
        try:
            live_progress.start(request_id, str(user['id']))
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail='Duplicate progress request ID')







    filename = f"{job_id}{extension}"











    video_path = UPLOAD_DIR / filename











    try:











        # ---------------------------------------





        # SAVE UPLOADED VIDEO





        # ---------------------------------------











        total_uploaded_bytes = 0
        with video_path.open(





            "wb"





        ) as output_file:











            while True:











                chunk = await file.read(





                    1024 * 1024





                )











                if not chunk:





                    break











                total_uploaded_bytes += len(chunk)
                if total_uploaded_bytes > 250 * 1024 * 1024:
                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds the 250 MiB upload limit",
                    )
                output_file.write(chunk)











        # ---------------------------------------





        # RUN FULL PIPELINE





        # ---------------------------------------
        # Deployment upload limit (not part of run_full_analysis, so eval runs
        # on long clips are unaffected). Rejections take the 422 path below.
        try:
            _upload_probe = input_quality.probe_video(video_path)
        except ValueError:
            raise VideoQualityError(
                "unreadable_video",
                "The video could not be opened. Try exporting it again as MP4.",
            ) from None
        import os as _upload_os
        input_quality.check_upload_duration(
            _upload_probe,
            input_quality.max_upload_seconds_from_env(_upload_os.environ),
        )





        print(





            f"UPLOAD CHECK: "





            f"path={video_path.resolve()} "





            f"size={video_path.stat().st_size} bytes",





            flush=True,





        )





        # Queue the analysis (security review R1); one background worker runs
        # jobs in order. The response returns at once with the job id.
        store.assign_job(job_id, user["id"], player_id)
        jobs.submit(job_id, str(user["id"]), video_path, request_id,
                    shooting_hand=shooting_hand)

        # Do not publish private analysis into the shared legacy cache.











    except VideoQualityError as exc:
        if request_id is not None:
            live_progress.fail(request_id)
        logger.info("Video rejected by input-quality check: %s", exc.code)
        video_path.unlink(missing_ok=True)
        shutil.rmtree(
            ANALYZED_DIR / job_id,
            ignore_errors=True,
        )
        raise HTTPException(
            status_code=422,
            detail={"code": exc.code, "message": exc.user_message},
        )
    except JobLimitError as exc:
        if request_id is not None:
            live_progress.fail(request_id)
        video_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.user_message},
        ) from None
    except HTTPException:
        if request_id is not None:
            live_progress.fail(request_id)
        video_path.unlink(missing_ok=True)
        shutil.rmtree(
            ANALYZED_DIR / job_id,
            ignore_errors=True,
        )
        raise
    except Exception as exc:
        if request_id is not None:
            live_progress.fail(request_id)











        logger.exception(





            "Video analysis failed"





        )











        video_path.unlink(





            missing_ok=True





        )











        shutil.rmtree(





            ANALYZED_DIR / job_id,





            ignore_errors=True,





        )











        raise HTTPException(





            status_code=500,





            detail=(





                "Analysis failed. "





                "Check backend logs."





            ),





        ) from exc











    finally:





        await file.close()











    # -------------------------------------------
    # API RESPONSE: queued (202). Results appear under /video/results/{job_id}
    # once the worker finishes; poll /video/results/{job_id}/status.
    # -------------------------------------------
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "state": "queued",
            "status_url": f"/video/results/{job_id}/status",
        },
    )

















# -------------------------------------------





# DOWNLOAD ANALYZED VIDEO





# -------------------------------------------














# Phase 14: read-only comparison with coach-approved reference.


from fastapi import Query as _CoachReferenceQuery








@router.get(


    "/results/{player_job_id}/coach-reference-comparison"


)


def get_coach_reference_comparison(


    player_job_id: UUID,


    reference_job_id: UUID,


    reference_shot_number: int = _CoachReferenceQuery(ge=1),


    coach_approved: bool = _CoachReferenceQuery(default=False),


):


    from app.coaching.coach_reference_comparison import (


        compare_coach_reference,


    )





    if not coach_approved:


        raise HTTPException(


            status_code=422,


            detail="Coach approval must be confirmed",


        )





    if player_job_id == reference_job_id:


        raise HTTPException(


            status_code=422,


            detail="Player and reference jobs must differ",


        )





    def load_metrics(job_id):


        path = (


            ANALYZED_DIR


            / str(job_id)


            / "shooting_metrics.json"


        )





        if not path.is_file():


            raise HTTPException(


                status_code=404,


                detail="Analyzed metrics not found",


            )





        try:


            with path.open("r", encoding="utf-8") as handle:


                return json.load(handle)


        except (OSError, UnicodeError, ValueError) as exc:


            raise HTTPException(


                status_code=422,


                detail="Invalid metrics JSON",


            ) from exc





    player = load_metrics(player_job_id)


    reference = load_metrics(reference_job_id)





    try:


        comparison = compare_coach_reference(


            player,


            reference,


            reference_shot_number,


            reference_approved=True,


        )


    except ValueError as exc:


        raise HTTPException(


            status_code=422,


            detail="Metrics cannot be compared",


        ) from exc





    return {


        "schema_version": "1.0",


        "player_job_id": str(player_job_id),


        "reference_job_id": str(reference_job_id),


        "comparison": comparison,


    }








@router.get("/results/{job_id}/video")





def download_analyzed_video(





    job_id: UUID





):











    path = (





        ANALYZED_DIR





        / str(job_id)





        / "shooting_analysis.mp4"





    )











    if not path.is_file():





        raise HTTPException(





            status_code=404,





            detail="Analyzed video not found",





        )











    return FileResponse(





        path,





        media_type="video/mp4",





        filename=(





            f"{job_id}_analysis.mp4"





        ),





    )

















# -------------------------------------------





# DOWNLOAD SHOOTING METRICS





# -------------------------------------------











@router.get("/results/{job_id}/metrics")





def download_metrics(





    job_id: UUID





):











    path = (





        ANALYZED_DIR





        / str(job_id)





        / "shooting_metrics.json"





    )











    if not path.is_file():





        raise HTTPException(





            status_code=404,





            detail="Metrics not found",





        )











    return FileResponse(





        path,





        media_type="application/json",





        filename=(





            f"{job_id}_metrics.json"





        ),





    )











@router.get("/results/{job_id}/coaching")





def download_coaching_report(job_id: UUID):





    path = (





        ANALYZED_DIR





        / str(job_id)





        / "coaching_report.json"





    )











    if not path.is_file():





        raise HTTPException(





            status_code=404,





            detail="Coaching report not found",





        )











    return FileResponse(





        path,





        media_type="application/json",





        filename=f"{job_id}_coaching_report.json",





    )

















# -------------------------------------------





# DOWNLOAD DIRECT BALL OBSERVATIONS





# -------------------------------------------











@router.get("/results/{job_id}/ball-observations")





def download_ball_observations(job_id: UUID):





    path = (





        ANALYZED_DIR





        / str(job_id)





        / "ball_observations.json"





    )











    if not path.is_file():





        raise HTTPException(





            status_code=404,





            detail="Ball observation report not found",





        )











    return FileResponse(





        path,





        media_type="application/json",





        filename=f"{job_id}_ball_observations.json",





    )

















# -------------------------------------------





# READ-ONLY CANDIDATE SHOT EVIDENCE





# -------------------------------------------











@router.get("/results/{job_id}/shot-evidence")





def get_shot_evidence(job_id: UUID):





    directory = ANALYZED_DIR / str(job_id)





    ball_path = directory / "ball_observations.json"





    hoop_path = directory / "hoop_observations.json"











    if not ball_path.is_file() or not hoop_path.is_file():





        raise HTTPException(





            status_code=404,





            detail="Shot evidence observation reports not found",





        )











    try:





        ball_report = json.loads(





            ball_path.read_text(encoding="utf-8")





        )





        hoop_report = json.loads(





            hoop_path.read_text(encoding="utf-8")





        )











        return build_shot_evidence(ball_report, hoop_report)











    except (ValueError, UnicodeError) as exc:





        logger.warning(





            "Invalid shot evidence for job %s: %s",





            job_id,





            exc,





        )





        raise HTTPException(





            status_code=422,





            detail="Invalid persisted shot evidence",





        ) from exc

















# -------------------------------------------





# READ-ONLY POST-WINDOW MOTION EVIDENCE





# -------------------------------------------











@router.get(





    "/results/{job_id}/shots/{shot_number}/post-window-evidence"





)





def get_post_window_evidence(job_id: UUID, shot_number: int = ApiPath(ge=1)):





    directory = ANALYZED_DIR / str(job_id)





    ball_path = directory / "ball_observations.json"





    hoop_path = directory / "hoop_observations.json"











    if not ball_path.is_file() or not hoop_path.is_file():





        raise HTTPException(





            status_code=404,





            detail="Post-window observation reports not found",





        )











    try:





        ball_report = json.loads(





            ball_path.read_text(encoding="utf-8")





        )





        hoop_report = json.loads(





            hoop_path.read_text(encoding="utf-8")





        )











        # Validate the complete reports before distinguishing





        # a missing shot from malformed persisted evidence.





        result = collect_post_window_evidence(





            ball_report,





            hoop_report,





            shot_number,





        )











        return result











    except ShotNotFoundError as exc:





        raise HTTPException(





            status_code=404,





            detail="Shot not found",





        ) from exc











    except (ValueError, UnicodeError) as exc:





        logger.warning(





            "Invalid post-window evidence for job %s, shot %s: %s",





            job_id,





            shot_number,





            exc,





        )











        raise HTTPException(





            status_code=422,





            detail="Invalid persisted post-window evidence",





        ) from exc

















# -------------------------------------------





# READ-ONLY COMBINED SHOT REVIEW





# -------------------------------------------











@router.get(





    "/results/{job_id}/shots/{shot_number}/review"





)





def get_shot_review(





    job_id: UUID,





    shot_number: int = ApiPath(ge=1),





):





    directory = ANALYZED_DIR / str(job_id)





    ball_path = directory / "ball_observations.json"





    hoop_path = directory / "hoop_observations.json"











    if not ball_path.is_file() or not hoop_path.is_file():





        raise HTTPException(





            status_code=404,





            detail="Shot review observation reports not found",





        )











    try:





        ball_report = json.loads(





            ball_path.read_text(encoding="utf-8")





        )





        hoop_report = json.loads(





            hoop_path.read_text(encoding="utf-8")





        )











        # Reuse the strict original-evidence validator.





        original_report = build_shot_evidence(





            ball_report,





            hoop_report,





        )











        matching = [





            shot





            for shot in original_report["shots"]





            if shot["shot_number"] == shot_number





        ]











        if not matching:





            raise HTTPException(





                status_code=404,





                detail="Shot not found",





            )











        original = matching[0]











        continuation = collect_post_window_evidence(





            ball_report,





            hoop_report,





            shot_number,





        )











        return {





            "schema_version": "1.0",





            "shot_number": shot_number,





            "outcome": "unknown",





            "original_evidence": original,





            "post_window_evidence": continuation,





        }











    except (ValueError, UnicodeError) as exc:





        logger.warning(





            "Invalid shot review for job %s, shot %s: %s",





            job_id,





            shot_number,





            exc,





        )





        raise HTTPException(





            status_code=422,





            detail="Invalid persisted shot review evidence",





        ) from exc

















# -------------------------------------------





# READ-ONLY PLAYER-FRIENDLY SHOT SUMMARY





# -------------------------------------------











@router.get(





    "/results/{job_id}/shots/{shot_number}/player-summary"





)





def get_player_shot_summary(





    job_id: UUID,





    shot_number: int = ApiPath(ge=1),





):





    from app.analysis.player_shot_summary import (





        build_player_shot_summary,





    )











    review = get_shot_review(job_id, shot_number)











    try:





        return build_player_shot_summary(review)





    except ValueError as exc:





        logger.warning(





            "Invalid player summary for job %s, shot %s: %s",





            job_id,





            shot_number,





            exc,





        )





        raise HTTPException(





            status_code=422,





            detail="Invalid player shot summary evidence",





        ) from exc

















# -------------------------------------------





# DOWNLOAD MEASUREMENT-BACKED COACHING REPORT





# -------------------------------------------











@router.get("/results/{job_id}/measured-coaching")





def download_measured_coaching(job_id: UUID):





    path = (





        ANALYZED_DIR





        / str(job_id)





        / "measured_coaching_report.json"





    )











    if not path.is_file():





        raise HTTPException(





            status_code=404,





            detail="Measured coaching report not found",





        )











    return FileResponse(





        path,





        media_type="application/json",





        filename=f"{job_id}_measured_coaching.json",





    )











@router.get("/results/{job_id}/tips")
def download_shot_tips(job_id: UUID):
    """Evidence-gated tips (D4) saved by run_full_analysis."""
    path = ANALYZED_DIR / str(job_id) / "shot_tips.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Tips not found")
    return FileResponse(
        path,
        media_type="application/json",
        filename=f"{job_id}_shot_tips.json",
    )


COMPARISON_DIR = Path("data/comparisons")
_COMPARISON_ROUTE = "/results/{player_job_id}/shots/{player_shot_number}/comparison-video"


def _comparison_request(
    player_job_id: UUID,
    player_shot_number: int,
    reference_job_id: UUID,
    reference_shot_number: int = 1,
    coach_approved: bool = False,
) -> tuple:
    """Validated (player job, shot, reference job, shot) for the three routes."""
    if not coach_approved:
        raise HTTPException(status_code=422, detail="Coach approval must be confirmed")
    if player_shot_number < 1 or reference_shot_number < 1:
        raise HTTPException(status_code=422, detail="Shot numbers must be positive")
    if player_job_id == reference_job_id:
        raise HTTPException(status_code=422, detail="Player and reference jobs must differ")
    return str(player_job_id), player_shot_number, str(reference_job_id), reference_shot_number


def _comparison_path(pair: tuple) -> Path:
    return COMPARISON_DIR / job_comparison_video.comparison_filename(
        job_comparison_video.comparison_id(*pair))


def _comparison_status(pair: tuple) -> dict:
    return _render_status(
        analysis_jobs.COMPARISON, job_comparison_video.comparison_id(*pair),
        _file_ready(_comparison_path(pair)))


@router.post(_COMPARISON_ROUTE, status_code=202)
def request_comparison_video(pair: tuple = Depends(_comparison_request)):
    """Queue a release-aligned coach comparison MP4.

    It waits in the same single-worker queue as analyses and 9:16 exports.
    Poll ``comparison-video/status``, then GET ``comparison-video``."""
    if _file_ready(_comparison_path(pair)):
        return _comparison_status(pair)
    try:
        job_comparison_video.check_comparison_inputs(ANALYZED_DIR, *pair, coach_approved=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _queue_render(
        _analysis_jobs().submit_comparison, job_comparison_video.comparison_id(*pair), *pair)


@router.get(_COMPARISON_ROUTE + "/status")
def comparison_video_status(pair: tuple = Depends(_comparison_request)):
    return _comparison_status(pair)


@router.get(_COMPARISON_ROUTE)
def download_comparison_video(pair: tuple = Depends(_comparison_request)):
    """Serve the finished comparison video. Never renders: see the POST route."""
    path = _comparison_path(pair)
    if not _file_ready(path):
        raise HTTPException(
            status_code=404,
            detail="The comparison video is not ready. Request it first.",
        )
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@router.get("/results/{job_id}/browser-video")

def stream_browser_video(job_id: UUID):

    """Serve existing H.264 analyzed video for browser playback."""



    path = (

        ANALYZED_DIR

        / str(job_id)

        / "shooting_analysis_browser.mp4"

    )



    if not path.is_file():

        raise HTTPException(

            status_code=404,

            detail="Browser-compatible analyzed video not found",

        )



    return FileResponse(

        path,

        media_type="video/mp4",

        content_disposition_type="inline",

    )


def _file_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _export_ready(job_id: str) -> bool:
    return _file_ready(ANALYZED_DIR / job_id / vertical_export.VERTICAL_FILENAME)


def _render_status(kind: str, job_id: str, ready: bool) -> dict:
    """The file decides "completed": videos made before the queue have no row."""
    status = _analysis_jobs().store.status(job_id, kind=kind)
    base = {"schema_version": analysis_jobs.SCHEMA_VERSION, "job_id": job_id,
            "queue_position": None, "error": None}
    if ready:
        return {**base, "state": "completed"}
    if status is None or status["state"] == "completed":
        return {**base, "state": "not_requested"}
    return status


def _export_status(job_id: str) -> dict:
    return _render_status(analysis_jobs.EXPORT, job_id, _export_ready(job_id))


def _queue_render(submit, *args) -> dict:
    try:
        return submit(*args)
    except JobLimitError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"code": exc.code, "message": exc.user_message},
        ) from exc


@router.post("/results/{job_id}/vertical-video", status_code=202)
def request_vertical_video(job_id: UUID):
    """Queue the 9:16 version for phones (made from saved data, no detectors).

    It waits in the same single-worker queue as analyses. Poll
    ``vertical-video/status``, then GET ``vertical-video``."""
    job_id = str(job_id)
    if not _export_ready(job_id):
        if not (ANALYZED_DIR / job_id / vertical_export.OVERLAY_FILENAME).is_file():
            raise HTTPException(
                status_code=404,
                detail="The 9:16 video is not available for this analysis",
            )
        return _queue_render(_analysis_jobs().submit_export, job_id)
    return _export_status(job_id)


@router.get("/results/{job_id}/vertical-video/status")
def vertical_video_status(job_id: UUID):
    return _export_status(str(job_id))


@router.get("/results/{job_id}/vertical-video")
def download_vertical_video(job_id: UUID):
    """Serve the finished 9:16 video. Never renders: see the POST route."""
    if not _export_ready(str(job_id)):
        raise HTTPException(
            status_code=404,
            detail="The 9:16 video is not ready. Reload the page and request it again.",
        )
    return FileResponse(
        ANALYZED_DIR / str(job_id) / vertical_export.VERTICAL_FILENAME,
        media_type="video/mp4", filename=f"{job_id}_vertical.mp4",
    )


class _ExportSourceMissing(Exception):
    code = "source_missing"
    user_message = "The original video is no longer available."


def _run_queued_job(job: dict) -> None:
    """Worker callback for every kind of job; the worker runs one at a time."""
    if job["kind"] == analysis_jobs.EXPORT:
        try:
            vertical_export.create_vertical_video(ANALYZED_DIR / job["job_id"], UPLOAD_DIR)
        except FileNotFoundError as exc:
            raise _ExportSourceMissing from exc
    elif job["kind"] == analysis_jobs.COMPARISON:
        pair = (job["player_job_id"], job["player_shot_number"],
                job["reference_job_id"], job["reference_shot_number"])
        if not _file_ready(_comparison_path(pair)):
            COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
            job_comparison_video.create_job_comparison_video(
                ANALYZED_DIR, COMPARISON_DIR, *pair, coach_approved=True)
    else:
        _run_analysis_job(job)


def _progress_call(method, request_id, *args):
    """Progress is best-effort: a job queued before a restart has no live
    progress entry, and that must not fail its analysis."""
    if request_id is None:
        return
    try:
        method(request_id, *args)
    except (KeyError, ValueError):
        pass


def _run_analysis_job(job: dict) -> None:
    """Worker callback: run the pipeline for one queued upload.

    On failure the upload and partial outputs are removed (as the synchronous
    handler did) and the exception propagates so the worker records it."""
    job_id = job["job_id"]
    request_id = job.get("request_id")
    video_path = Path(job["video_path"])
    try:
        run_full_analysis(
            video_path,
            job_id,
            shooting_hand=job.get("shooting_hand"),
            progress_callback=(
                (lambda stage, done, total: _progress_call(
                    live_progress.update, request_id, stage, done, total))
                if request_id is not None else None
            ),
        )
    except BaseException:
        _progress_call(live_progress.fail, request_id)
        video_path.unlink(missing_ok=True)
        shutil.rmtree(ANALYZED_DIR / job_id, ignore_errors=True)
        raise
    _progress_call(live_progress.finish, request_id)


_ANALYSIS_JOBS = None
_ANALYSIS_JOBS_LOCK = _jobs_threading.Lock()


def _analysis_jobs():
    """Process-wide job service (single uvicorn worker). Created on first use
    or at startup when BULLSEYE_JOB_WORKER_AUTOSTART=1 (see app.main)."""
    global _ANALYSIS_JOBS
    import os as _jobs_os
    with _ANALYSIS_JOBS_LOCK:
        if _ANALYSIS_JOBS is None:
            daily, queue = analysis_jobs.limits_from_env(_jobs_os.environ)
            store = analysis_jobs.AnalysisJobStore(
                _jobs_os.environ.get("BULLSEYE_JOBS_DB", "data/analysis_jobs.sqlite3"),
                daily_limit=daily,
                queue_limit=queue,
            )
            _ANALYSIS_JOBS = analysis_jobs.AnalysisJobService(store, _run_queued_job)
        return _ANALYSIS_JOBS


@router.get("/results/{job_id}/status")
def analysis_job_status(job_id: UUID):
    """Queue/run state of an uploaded video (owner only, via the result guard)."""
    status = _analysis_jobs().store.status(str(job_id))
    if status is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return status


@router.get('/progress/{request_id}')
async def get_live_progress(
    request_id: str,
    user: dict = Depends(_require_user),
):
    snapshot = live_progress.snapshot(request_id, str(user['id']))
    if snapshot is None:
        raise HTTPException(status_code=404, detail='Progress not found')
    return snapshot
