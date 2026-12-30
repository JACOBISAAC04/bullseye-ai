"""M1 evaluation harness: compare pipeline results with shot labels.

Two modes, run from ``backend/``.

Saved-results mode reads finished job folders (``data/analyzed/<job_id>/``)
and compares their shots with ``eval/labels/<clip_id>.shots.json``::

    python -m tools.evaluate --job video3=data/analyzed/<job_id> --job video8=data/analyzed/<job_id>
    python -m tools.evaluate --jobs-map eval/jobs.json

``--jobs-map`` is a JSON object ``{"<clip_id>": "<job folder>", ...}``.

Run mode runs the current pipeline on every labelled clip in
``eval/manifest.json`` (clips live outside Git, e.g. ``path/to/clips``)::

    python -m tools.evaluate --run --clips-dir path/to/clips [--split test] [--clip video3 ...]

``--split`` keeps only clips whose manifest ``split`` tag matches (dev scores
are optimistic because the pipeline was tuned on them; test clips must not be
mixed in). Without it, a report that mixes splits says so in its limitations.

Each clip's hash is checked against the manifest and its label before
anything runs. Jobs are written to ``eval/runs/<run_id>/<clip_id>/<job_id>/``
through ``run_full_analysis(output_root=...)``, with a fresh UUID4 ``job_id``
per clip, as the API uses (Phase 30 mechanics rejects any other job id): no upload, no account, no database
row, and an existing folder is never reused. A clip on which the pipeline
fails is reported as ``failed`` and its labelled shots count as missed.

Matching: a predicted shot matches a labelled shot when their release frames
differ by at most ``--tolerance`` frames (default 5). Pairs are taken closest
first, each shot at most once. Reports shot precision/recall/F1, release,
start and end frame errors (predicted minus labelled), arm agreement and an
outcome confusion table, per clip and in total. The report goes to
``eval/results/`` (``<date>_<commit>.json`` for saved results,
``<run_id>.json`` for run mode) and never overwrites a file.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import platform
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from tools.shot_labels import (
    DEFAULT_LABELS_DIR,
    OUTCOMES,
    label_path,
    load_json_document,
    load_label_document,
    sha256_file,
    validate_clip_id,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.4"  # 1.1: pipeline_status, run block; 1.2: set/follow-through frame error;
#                          1.3: run.split filter and run.splits (split tag of every clip run)
#                          1.4: run.clips[*].job_id (UUID4); jobs in <run>/<clip_id>/<job_id>/
DEFAULT_TOLERANCE = 5
DEFAULT_RESULTS_DIR = Path("eval/results")
DEFAULT_UPLOADS_DIR = Path("data/videos")
DEFAULT_RUNS_DIR = Path("eval/runs")
FPS_TOLERANCE = 0.01
FRAME_FIELDS = ("release_frame", "start_frame", "end_frame")
# Optional phase frames: scored only where both the label and the prediction have one.
PHASE_FIELDS = ("set_frame", "follow_through_frame")
ERROR_FIELDS = FRAME_FIELDS + PHASE_FIELDS
RECORDED_ENV_FLAGS = (
    "BULLSEYE_PARALLEL_DETECTION",
    "BULLSEYE_CROP_VISUALIZATION",
    "BULLSEYE_HYBRID_VISUALIZATION",
    "BULLSEYE_HOOP_IMGSZ",
)
SAVED_MODE_LIMITATION = (
    "Saved-results mode: predictions come from shooting_metrics.json of finished jobs; nothing is re-run, "
    "so results reflect the code version that produced each job, not necessarily the current commit."
)
RUN_MODE_LIMITATION = (
    "Run mode: every clip was run through the pipeline at git_commit; run.clips.<id>.ball_runtime records the "
    "ball engine actually used (OpenVINO GPU/CPU or PyTorch fallback), which can shift detections slightly."
)
LIMITATIONS = [
    "Shots are matched by release frame only; start/end errors are measured on matched shots.",
    "Set/follow-through error is scored only on matched shots where both label and prediction have the frame. "
    "Predictions without a top-level set_frame/follow_through_frame fall back to set.frame / follow_through.frame "
    "(the legacy start_frame / end_frame); matches record the basis used.",
    "Follow-through error is PROVISIONAL: the follow_through_frame labels are claude-draft (unverified) "
    "and have not been verified by the owner.",
    "Predicted outcome is read from a shot's 'outcome' field when present; the pipeline does not save one "
    "today, so predicted outcomes are 'unknown' (shot outcome is EXPERIMENTAL, D3).",
    "Outcome accuracy uses only matched shots whose label has rim_visible true and outcome made or missed.",
    "Labels are one person's judgement and are not cross-checked.",
]


# ----- matching and metrics (pure) -----------------------------------
def match_shots(labels: list[dict], predictions: list[dict], tolerance: int) -> list[tuple[int, int]]:
    """Return (label_index, prediction_index) pairs matched by release frame.

    Candidate pairs within ``tolerance`` frames are taken in order of
    increasing distance (ties broken by label index, then prediction index);
    each label and each prediction is used at most once.
    """
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError("tolerance must be a non-negative integer")
    candidates = sorted(
        (abs(p["release_frame"] - l["release_frame"]), li, pi)
        for li, l in enumerate(labels)
        for pi, p in enumerate(predictions)
        if abs(p["release_frame"] - l["release_frame"]) <= tolerance
    )
    used_labels: set[int] = set()
    used_predictions: set[int] = set()
    pairs = []
    for _, li, pi in candidates:
        if li in used_labels or pi in used_predictions:
            continue
        used_labels.add(li)
        used_predictions.add(pi)
        pairs.append((li, pi))
    return sorted(pairs)


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def detection_scores(tp: int, fp: int, fn: int) -> dict:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "precision": precision, "recall": recall, "f1": f1}


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of an already sorted, non-empty list."""
    rank = max(1, math.ceil(fraction * len(sorted_values)))
    return sorted_values[rank - 1]


def error_summary(signed_errors: list[int]) -> dict:
    """Summarise signed frame errors (predicted minus labelled)."""
    if not signed_errors:
        return {"count": 0, "median_abs": None, "mean_abs": None, "p90_abs": None,
                "max_abs": None, "mean_signed": None}
    absolute = sorted(abs(value) for value in signed_errors)
    count = len(absolute)
    middle = count // 2
    median = absolute[middle] if count % 2 else (absolute[middle - 1] + absolute[middle]) / 2
    return {
        "count": count,
        "median_abs": median,
        "mean_abs": sum(absolute) / count,
        "p90_abs": _percentile(absolute, 0.9),
        "max_abs": absolute[-1],
        "mean_signed": sum(signed_errors) / count,
    }


def empty_confusion() -> dict:
    return {label: {pred: 0 for pred in OUTCOMES} for label in ("made", "missed")}


def outcome_summary(confusion: dict) -> dict:
    evaluated = sum(sum(row.values()) for row in confusion.values())
    correct = confusion["made"]["made"] + confusion["missed"]["missed"]
    abstained = confusion["made"]["unknown"] + confusion["missed"]["unknown"]
    decided = evaluated - abstained
    return {
        "confusion_label_by_prediction": confusion,
        "evaluated_shots": evaluated,
        "abstained_unknown": abstained,
        "accuracy_all": _ratio(correct, evaluated),
        "accuracy_when_decided": _ratio(correct, decided),
    }


def evaluate_clip(labels: list[dict], predictions: list[dict], tolerance: int) -> dict:
    """Compare one clip's labelled and predicted shots (raw counts and errors)."""
    pairs = match_shots(labels, predictions, tolerance)
    errors: dict[str, list[int]] = {field: [] for field in ERROR_FIELDS}
    coverage = {field: {"labelled": 0, "both": 0} for field in PHASE_FIELDS}
    arm_agree = 0
    confusion = empty_confusion()
    matches = []
    for li, pi in pairs:
        label, prediction = labels[li], predictions[pi]
        for field in FRAME_FIELDS:
            errors[field].append(prediction[field] - label[field])
        phase_errors = {}
        for field in PHASE_FIELDS:
            labelled, predicted = label.get(field), prediction.get(field)
            phase_errors[field] = None
            if labelled is not None:
                coverage[field]["labelled"] += 1
                if predicted is not None:
                    coverage[field]["both"] += 1
                    phase_errors[field] = predicted - labelled
                    errors[field].append(phase_errors[field])
        arm_agree += prediction["arm"] == label["arm"]
        if label["rim_visible"] and label["outcome"] in ("made", "missed"):
            confusion[label["outcome"]][prediction["outcome"]] += 1
        matches.append({
            "label_shot": label["shot_number"],
            "predicted_shot": prediction["shot_number"],
            "release_error": prediction["release_frame"] - label["release_frame"],
            "start_error": prediction["start_frame"] - label["start_frame"],
            "end_error": prediction["end_frame"] - label["end_frame"],
            "set_error": phase_errors["set_frame"],
            "predicted_set_basis": prediction.get("set_basis", "absent"),
            "follow_through_error": phase_errors["follow_through_frame"],
            "predicted_follow_through_basis": prediction.get("follow_through_basis", "absent"),
            "arm_agrees": prediction["arm"] == label["arm"],
            "label_outcome": label["outcome"],
            "predicted_outcome": prediction["outcome"],
        })
    matched_labels = {li for li, _ in pairs}
    matched_predictions = {pi for _, pi in pairs}
    return {
        "labelled_shots": len(labels),
        "predicted_shots": len(predictions),
        "matches": matches,
        "unmatched_label_shots": [s["shot_number"] for i, s in enumerate(labels) if i not in matched_labels],
        "unmatched_predicted_shots": [
            {"shot_number": s["shot_number"], "release_frame": s["release_frame"]}
            for i, s in enumerate(predictions) if i not in matched_predictions
        ],
        "_errors": errors,
        "_coverage": coverage,
        "_arm_agree": arm_agree,
        "_confusion": confusion,
    }


def summarise(raw: dict) -> dict:
    """Turn raw counts (one clip or a merged total) into reported metrics."""
    tp = len(raw["matches"])
    return {
        "shots": detection_scores(tp, raw["predicted_shots"] - tp, raw["labelled_shots"] - tp),
        "release_frame_error": error_summary(raw["_errors"]["release_frame"]),
        "start_frame_error": error_summary(raw["_errors"]["start_frame"]),
        "end_frame_error": error_summary(raw["_errors"]["end_frame"]),
        "set_frame_error": {**error_summary(raw["_errors"]["set_frame"]),
                            "matched_with_label": raw["_coverage"]["set_frame"]["labelled"]},
        "follow_through_frame_error": {**error_summary(raw["_errors"]["follow_through_frame"]),
                                       "matched_with_label": raw["_coverage"]["follow_through_frame"]["labelled"]},
        "arm_agreement": _ratio(raw["_arm_agree"], tp),
        "outcome": outcome_summary(raw["_confusion"]),
    }


def merge_raw(raws: list[dict]) -> dict:
    merged = {"labelled_shots": 0, "predicted_shots": 0, "matches": [],
              "_errors": {field: [] for field in ERROR_FIELDS}, "_arm_agree": 0,
              "_coverage": {field: {"labelled": 0, "both": 0} for field in PHASE_FIELDS},
              "_confusion": empty_confusion()}
    for raw in raws:
        merged["labelled_shots"] += raw["labelled_shots"]
        merged["predicted_shots"] += raw["predicted_shots"]
        merged["matches"] += raw["matches"]
        merged["_arm_agree"] += raw["_arm_agree"]
        for field in ERROR_FIELDS:
            merged["_errors"][field] += raw["_errors"][field]
        for field in PHASE_FIELDS:
            for key in ("labelled", "both"):
                merged["_coverage"][field][key] += raw["_coverage"][field][key]
        for label, row in raw["_confusion"].items():
            for prediction, count in row.items():
                merged["_confusion"][label][prediction] += count
    return merged


# ----- loading job results -------------------------------------------
def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_predicted_shots(job_dir: Path) -> list[dict]:
    """Read and validate the shots in ``<job_dir>/shooting_metrics.json``."""
    metrics = load_json_document(Path(job_dir) / "shooting_metrics.json")
    _require(isinstance(metrics, dict), "shooting_metrics.json must be an object")
    shots = metrics.get("shots")
    if shots is None and isinstance(metrics.get("shooting_metrics"), dict):
        shots = metrics["shooting_metrics"].get("shots")
    _require(isinstance(shots, list), "shooting_metrics.json has no shots list")
    cleaned = []
    seen = set()
    for shot in shots:
        _require(isinstance(shot, dict), "predicted shot must be an object")
        number = shot.get("shot_number")
        _require(type(number) is int and number not in seen, "predicted shot_number must be a unique integer")
        seen.add(number)
        for field in FRAME_FIELDS:
            _require(type(shot.get(field)) is int and shot[field] >= 1,
                     f"predicted shot {number}: {field} must be a positive integer")
        _require(shot.get("arm") in ("left", "right"), f"predicted shot {number}: arm must be left or right")
        outcome = shot.get("outcome", "unknown")
        _require(outcome in OUTCOMES, f"predicted shot {number}: outcome must be one of {OUTCOMES}")
        set_frame, set_basis = _phase_frame(shot, "set_frame", "set", number)
        follow, follow_basis = _phase_frame(shot, "follow_through_frame", "follow_through", number)
        cleaned.append({"shot_number": number, "arm": shot["arm"], "outcome": outcome,
                        **{field: shot[field] for field in FRAME_FIELDS},
                        "set_frame": set_frame, "set_basis": set_basis,
                        "follow_through_frame": follow, "follow_through_basis": follow_basis})
    return cleaned


def _phase_frame(shot: dict, key: str, legacy_block: str, number: int) -> tuple[int | None, str]:
    """Predicted phase frame and where it came from.

    Prefers the per-shot phase detection (top-level key, may be null);
    otherwise the frame of the legacy metric block (start_frame / end_frame).
    """
    if key in shot:
        value = shot[key]
        _require(value is None or (type(value) is int and value >= 1),
                 f"predicted shot {number}: {key} must be a positive integer or null")
        return value, "phase_detection" if value is not None else "phase_detection_unavailable"
    block = shot.get(legacy_block)
    if isinstance(block, dict) and type(block.get("frame")) is int and block["frame"] >= 1:
        return block["frame"], "legacy_metric_frame"
    return None, "absent"


def load_job_video(job_dir: Path) -> dict:
    detections = load_json_document(Path(job_dir) / "detections.json")
    video = detections.get("video") if isinstance(detections, dict) else None
    _require(isinstance(video, dict), "detections.json has no video block")
    _require(isinstance(video.get("filename"), str) and video["filename"] != "", "video filename missing")
    _require(type(video.get("frame_count")) is int, "video frame_count missing")
    _require(type(video.get("fps")) in (int, float) and math.isfinite(video["fps"]), "video fps missing")
    return video


def check_job_matches_label(video: dict, label: dict, uploads_dir: Path, source_path: Path | None = None) -> bool:
    """Raise if the job clearly used another video. Returns True if the hash was verified.

    ``source_path`` (run mode) names the exact clip that was analysed;
    otherwise the upload is looked up by file name in ``uploads_dir``.
    """
    _require(
        video["frame_count"] == label["total_frames"],
        f"job has {video['frame_count']} frames but the label has {label['total_frames']}",
    )
    _require(abs(video["fps"] - label["fps"]) <= FPS_TOLERANCE * label["fps"], "job fps differs from the label")
    name = Path(video["filename"]).name
    _require(name == video["filename"], "job video filename must be a bare file name")
    source = Path(source_path) if source_path is not None else Path(uploads_dir) / name
    if not source.is_file():
        return False
    _require(sha256_file(source) == label["source_sha256"], f"job video {name} has a different sha256 than the label")
    return True


def _clip_entry(clip_id: str, job_dir: Path, verified: bool, raw: dict, status: str, error: str | None) -> dict:
    entry = {
        "clip_id": clip_id,
        "job_id": Path(job_dir).name,
        "pipeline_status": status,
        "source_sha256_verified": verified,
        "labelled_shots": raw["labelled_shots"],
        "predicted_shots": raw["predicted_shots"],
        **summarise(raw),
        "matches": raw["matches"],
        "unmatched_label_shots": raw["unmatched_label_shots"],
        "unmatched_predicted_shots": raw["unmatched_predicted_shots"],
    }
    if error is not None:
        entry["pipeline_error"] = error
    return entry


def evaluate_jobs(
    jobs: dict[str, Path],
    labels_dir: Path,
    uploads_dir: Path,
    tolerance: int,
    *,
    source_paths: dict[str, Path] | None = None,
    failed: dict[str, str] | None = None,
    completed_status: str = "saved_result",
) -> dict:
    """Evaluate each clip id against its job folder; returns the report body.

    ``failed`` maps clip ids whose pipeline run raised to a short error; those
    clips are scored with no predicted shots (every labelled shot is a miss).
    """
    _require(len(jobs) > 0, "no jobs given")
    source_paths = source_paths or {}
    failed = failed or {}
    clips = []
    raws = []
    for clip_id in sorted(jobs):
        validate_clip_id(clip_id)
        job_dir = Path(jobs[clip_id])
        try:
            label = load_label_document(label_path(clip_id, labels_dir))
            if clip_id in failed:
                _require(clip_id in source_paths, "a failed clip needs its verified source path")
                raw = evaluate_clip(label["shots"], [], tolerance)
                raws.append(raw)
                clips.append(_clip_entry(clip_id, job_dir, True, raw, "failed", failed[clip_id]))
                continue
            video = load_job_video(job_dir)
            verified = check_job_matches_label(video, label, uploads_dir, source_paths.get(clip_id))
            predictions = load_predicted_shots(job_dir)
            for prediction in predictions:
                _require(prediction["end_frame"] <= label["total_frames"],
                         f"predicted shot {prediction['shot_number']} ends after the last frame")
        except (OSError, ValueError) as error:
            raise ValueError(f"{clip_id}: {error}") from None
        raw = evaluate_clip(label["shots"], predictions, tolerance)
        raws.append(raw)
        clips.append(_clip_entry(clip_id, job_dir, verified, raw, completed_status, None))
    merged = merge_raw(raws)
    return {
        "clips": clips,
        "totals": {"clips": len(clips), "labelled_shots": merged["labelled_shots"],
                   "predicted_shots": merged["predicted_shots"], **summarise(merged)},
    }


# ----- run mode ----------------------------------------------------------
def clip_split(entry: dict) -> str | None:
    """The manifest ``split`` tag of a clip (``dev``, ``test``, ...), or None."""
    return entry.get("tags", {}).get("split")


def select_run_clips(
    manifest: dict, labels_dir: Path, requested: list[str], split: str | None = None,
) -> tuple[list[dict], list[str]]:
    """Return (manifest entries to run, unlabelled clip ids skipped).

    With ``requested`` empty, every manifest clip that has a label file is
    run. A requested clip must be in the manifest and labelled. With
    ``split``, only clips whose ``split`` tag equals it are considered, and a
    requested clip from another split is an error (never silently dropped).
    """
    if split is not None:
        _require(isinstance(split, str) and split.strip() == split and split != "", "--split must be a non-empty name")
    by_id = {entry["clip_id"]: entry for entry in manifest["clips"]}
    if requested:
        _require(len(set(requested)) == len(requested), "--clip given twice for the same clip")
        for clip_id in requested:
            validate_clip_id(clip_id)
            _require(clip_id in by_id, f"clip {clip_id!r} is not in the manifest")
            _require(label_path(clip_id, labels_dir).is_file(), f"clip {clip_id!r} has no label file")
            if split is not None:
                _require(clip_split(by_id[clip_id]) == split,
                         f"clip {clip_id!r} has split={clip_split(by_id[clip_id])!r}, not {split!r}")
        return [by_id[clip_id] for clip_id in requested], []
    pool = [e for e in manifest["clips"] if split is None or clip_split(e) == split]
    selected = [e for e in pool if label_path(e["clip_id"], labels_dir).is_file()]
    skipped = [e["clip_id"] for e in pool if not label_path(e["clip_id"], labels_dir).is_file()]
    _require(len(selected) > 0, "no manifest clip has a label file"
             + (f" in split {split!r}" if split is not None else ""))
    return selected, skipped


def verify_run_sources(entries: list[dict], clips_dir: Path, labels_dir: Path) -> dict[str, Path]:
    """Check every clip exists and matches both the manifest and its label."""
    sources = {}
    for entry in entries:
        path = Path(clips_dir) / entry["file"]
        _require(path.is_file(), f"{entry['clip_id']}: clip not found at {path}")
        digest = sha256_file(path)
        _require(digest == entry["sha256"], f"{entry['clip_id']}: sha256 differs from the manifest")
        label = load_label_document(label_path(entry["clip_id"], labels_dir))
        _require(digest == label["source_sha256"], f"{entry['clip_id']}: sha256 differs from the label")
        sources[entry["clip_id"]] = path
    return sources


def new_run_id(commit: str, now: datetime) -> str:
    return f"{now.strftime('%Y-%m-%d_%H%M%S')}_{commit}_{uuid.uuid4().hex[:8]}"


def _default_analyze(video_path: Path, job_id: str, output_root: Path,
                     shooting_hand: str | None = None) -> Any:
    from app.api.video import run_full_analysis  # heavy import: only in run mode

    return run_full_analysis(video_path, job_id, output_root=output_root,
                             shooting_hand=shooting_hand)


def manifest_shooting_hands(entries: list[dict]) -> dict[str, str | None]:
    """Each clip's declared hand from its manifest ``shooting_hand`` tag
    ('right' / 'left'); anything else means auto-detect (None)."""
    hands = {}
    for entry in entries:
        hand = entry.get("tags", {}).get("shooting_hand")
        hands[entry["clip_id"]] = hand if hand in ("right", "left") else None
    return hands


def run_pipeline(
    sources: dict[str, Path],
    output_root: Path,
    analyze: Callable[[Path, str, Path], Any] = _default_analyze,
    hands: dict[str, str | None] | None = None,
) -> tuple[dict, dict]:
    """Run the pipeline once per clip into ``output_root/<clip_id>/<job_id>``.

    ``hands`` maps clip id to the declared shooting hand (from the manifest);
    it is passed as ``shooting_hand=`` only when set, so the saved results use
    the clip's real side instead of per-shot auto-detection.

    ``job_id`` is a new UUID4 per clip, the same form the API gives a job, so
    stages that validate job ids (Phase 30 mechanics) run as they do live.
    Returns (per-clip run records with ``job_id``, {clip_id: error} for failed
    clips). A failure is recorded and the remaining clips still run.
    """
    _require(not Path(output_root).exists(), f"run folder {output_root} already exists")
    records: dict[str, dict] = {}
    failures: dict[str, str] = {}
    for clip_id, path in sources.items():
        logger.info("running pipeline on %s ...", clip_id)
        started = time.perf_counter()
        job_id = str(uuid.uuid4())
        hand = (hands or {}).get(clip_id)
        extra = {"shooting_hand": hand} if hand is not None else {}
        try:
            result = analyze(path, job_id, Path(output_root) / clip_id, **extra)
        except Exception as error:  # a clip the pipeline cannot process is a result, not a crash
            logger.exception("pipeline failed on %s", clip_id)
            failures[clip_id] = f"{type(error).__name__}: {str(error)[:300]}"
            records[clip_id] = {"status": "failed", "job_id": job_id, "shooting_hand": hand,
                                "seconds": round(time.perf_counter() - started, 2),
                                "stage_timings": None, "ball_runtime": None, "error": failures[clip_id]}
            continue
        timings = result.get("stage_timings") if isinstance(result, dict) else None
        ball_runtime = result.get("ball_runtime") if isinstance(result, dict) else None
        records[clip_id] = {
            "status": "completed",
            "job_id": job_id,
            "shooting_hand": hand,
            "seconds": round(time.perf_counter() - started, 2),
            "stage_timings": timings if isinstance(timings, dict) else None,
            # {requested, effective, device} from BallAnalyzer; None if not reported.
            "ball_runtime": ball_runtime if isinstance(ball_runtime, dict) else None,
            "error": None,
        }
    return records, failures


def recorded_environment() -> dict:
    return {
        "env_flags": {name: os.environ.get(name) for name in RECORDED_ENV_FLAGS},
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def evaluate_run(
    clips_dir: Path,
    manifest: dict,
    labels_dir: Path,
    runs_dir: Path,
    requested: list[str],
    tolerance: int,
    run_id: str,
    analyze: Callable[[Path, str, Path], Any] = _default_analyze,
    split: str | None = None,
) -> tuple[dict, dict]:
    """Verify, run and score the selected clips. Returns (report body, run block)."""
    entries, skipped = select_run_clips(manifest, labels_dir, requested, split)
    sources = verify_run_sources(entries, clips_dir, labels_dir)
    output_root = Path(runs_dir) / run_id
    records, failures = run_pipeline(sources, output_root, analyze,
                                     hands=manifest_shooting_hands(entries))
    jobs = {clip_id: output_root / clip_id / records[clip_id]["job_id"] for clip_id in sources}
    body = evaluate_jobs(jobs, labels_dir, DEFAULT_UPLOADS_DIR, tolerance, source_paths=sources,
                         failed=failures, completed_status="completed")
    run = {
        "run_id": run_id,
        "output_root": output_root.as_posix(),
        "clips": records,
        "skipped_unlabelled": skipped,
        "split": split,
        "splits": {entry["clip_id"]: clip_split(entry) for entry in entries},
        **recorded_environment(),
    }
    return body, run


# ----- report ----------------------------------------------------------
def git_commit() -> tuple[str, bool]:
    """Return (short commit, working tree dirty). ('unknown', True) if git fails."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True, timeout=10).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, check=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown", True
    if not re.fullmatch(r"[0-9a-f]{4,40}", commit):
        return "unknown", True
    return commit, status.strip() != ""


def build_report(body: dict, tolerance: int, commit: str, dirty: bool, now: datetime,
                 run: dict | None = None) -> dict:
    limitations = [RUN_MODE_LIMITATION if run is not None else SAVED_MODE_LIMITATION, *LIMITATIONS]
    unverified = [clip["clip_id"] for clip in body["clips"] if not clip["source_sha256_verified"]]
    if unverified:
        limitations.append(
            "Source video hash not verified (upload not found) for: " + ", ".join(unverified)
            + "; frame count and fps were checked instead."
        )
    failed = [clip["clip_id"] for clip in body["clips"] if clip.get("pipeline_status") == "failed"]
    if failed:
        limitations.append("The pipeline failed on: " + ", ".join(failed)
                           + "; their labelled shots are counted as missed.")
    if run is not None and run.get("split") is None:
        splits = sorted({str(value) for value in run.get("splits", {}).values()})
        if len(splits) > 1:
            limitations.append("Clips from several splits were scored together (" + ", ".join(splits)
                               + "); use --split to keep dev and test scores apart.")
    if run is not None and run.get("skipped_unlabelled"):
        limitations.append("Manifest clips without labels were not run: " + ", ".join(run["skipped_unlabelled"]))
    if dirty:
        limitations.append("The working tree had uncommitted changes when this report was made.")
    report = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": now.isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "mode": "run" if run is not None else "saved_results",
        "settings": {"match_by": "release_frame", "tolerance_frames": tolerance,
                     "error_sign": "predicted_minus_labelled"},
        **body,
        "limitations": limitations,
    }
    if run is not None:
        report["run"] = run
    return report


def default_report_path(results_dir: Path, commit: str, now: datetime) -> Path:
    return Path(results_dir) / f"{now.date().isoformat()}_{commit}.json"


def parse_jobs(pairs: list[str], jobs_map: Path | None) -> dict[str, Path]:
    jobs: dict[str, Path] = {}
    if jobs_map is not None:
        data = load_json_document(jobs_map)
        _require(isinstance(data, dict), "--jobs-map must be a JSON object of clip_id -> job folder")
        for clip_id, folder in data.items():
            _require(isinstance(folder, str) and folder != "", f"job folder for {clip_id!r} must be a string")
            jobs[validate_clip_id(clip_id)] = Path(folder)
    for pair in pairs:
        clip_id, separator, folder = pair.partition("=")
        _require(separator == "=" and folder != "", f"--job {pair!r} must look like clip_id=job_folder")
        validate_clip_id(clip_id)
        _require(clip_id not in jobs, f"clip {clip_id!r} given twice")
        jobs[clip_id] = Path(folder)
    return jobs


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def log_summary(report: dict) -> None:
    for clip in [*report["clips"], {"clip_id": "TOTAL", **report["totals"]}]:
        shots = clip["shots"]
        release = clip["release_frame_error"]
        set_error = clip["set_frame_error"]
        status = "" if clip.get("pipeline_status") != "failed" else "  PIPELINE FAILED"
        logger.info(
            "%-12s labelled=%-3d predicted=%-3d P=%s R=%s F1=%s release |err| median=%s p90=%s bias=%s"
            " | set |err| median=%s bias=%s (n=%d/%d)%s",
            clip["clip_id"], clip["labelled_shots"], clip["predicted_shots"],
            _fmt(shots["precision"]), _fmt(shots["recall"]), _fmt(shots["f1"]),
            _fmt(release["median_abs"], 1), _fmt(release["p90_abs"], 1), _fmt(release["mean_signed"], 1),
            _fmt(set_error["median_abs"], 1), _fmt(set_error["mean_signed"], 1), set_error["count"],
            set_error["matched_with_label"], status,
        )


def main(argv: list[str] | None = None, analyze: Callable[[Path, str, Path], Any] = _default_analyze) -> int:
    from tools.eval_manifest import DEFAULT_MANIFEST, load_manifest, resolve_clips_dir

    parser = argparse.ArgumentParser(description="Evaluate pipeline results against M1 shot labels.")
    parser.add_argument("--job", action="append", default=[], help="saved mode: clip_id=job_folder, repeatable")
    parser.add_argument("--jobs-map", type=Path, default=None, help="saved mode: JSON of clip_id -> job folder")
    parser.add_argument("--uploads-dir", type=Path, default=DEFAULT_UPLOADS_DIR,
                        help="saved mode: where job videos are, used to verify the source hash")
    parser.add_argument("--run", action="store_true", help="run the current pipeline on labelled manifest clips")
    parser.add_argument("--clips-dir", default=None, help="run mode: clips folder (default $BULLSEYE_CLIPS_DIR)")
    parser.add_argument("--clip", action="append", default=[], help="run mode: only these clip ids, repeatable")
    parser.add_argument("--split", default=None, help="run mode: only clips whose manifest split tag is this (e.g. dev, test)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    parser.add_argument("--tolerance", type=int, default=DEFAULT_TOLERANCE, help="release match window (frames)")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--output", type=Path, default=None, help="explicit report path (never overwritten)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        _require(args.tolerance >= 0, "--tolerance must be >= 0")
        commit, dirty = git_commit()
        now = datetime.now(timezone.utc)
        if args.run:
            _require(not args.job and args.jobs_map is None, "--run cannot be combined with --job or --jobs-map")
            clips_dir = resolve_clips_dir(args.clips_dir)
            run_id = new_run_id(commit, now)
            output = args.output or Path(args.results_dir) / f"{run_id}.json"
            _require(not output.exists(), f"refusing to overwrite {output}")
            body, run = evaluate_run(clips_dir, load_manifest(args.manifest), args.labels_dir, args.runs_dir,
                                     args.clip, args.tolerance, run_id, analyze, args.split)
            report = build_report(body, args.tolerance, commit, dirty, now, run)
        else:
            _require(not args.clip and args.clips_dir is None and args.split is None,
                     "--clip, --clips-dir and --split need --run")
            jobs = parse_jobs(args.job, args.jobs_map)
            body = evaluate_jobs(jobs, args.labels_dir, args.uploads_dir, args.tolerance)
            report = build_report(body, args.tolerance, commit, dirty, now)
            output = args.output or default_report_path(args.results_dir, commit, now)
        write_json_atomic(output, report, overwrite=False)
    except (OSError, ValueError) as error:
        logger.error("error: %s", error)
        return 1
    log_summary(report)
    logger.info("report written to %s", output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
