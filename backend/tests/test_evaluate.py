"""Tests for tools/evaluate.py (synthetic labels and job folders)."""

import json
from datetime import datetime, timezone

import pytest

from tools.evaluate import (
    build_report,
    default_report_path,
    detection_scores,
    error_summary,
    evaluate_clip,
    evaluate_jobs,
    load_predicted_shots,
    main,
    match_shots,
    parse_jobs,
)
from tools.shot_labels import new_label_document, save_label_document, sha256_file


def _label(number, release, start=None, end=None, outcome="unknown", rim=False, arm="right"):
    return {"shot_number": number, "start_frame": start or release - 10, "set_frame": None,
            "release_frame": release, "end_frame": end or release + 10, "outcome": outcome,
            "arm": arm, "rim_visible": rim, "notes": ""}


def _pred(number, release, start=None, end=None, outcome="unknown", arm="right"):
    return {"shot_number": number, "start_frame": start or release - 10, "release_frame": release,
            "end_frame": end or release + 10, "arm": arm, "outcome": outcome}


# ----- matching --------------------------------------------------------
def test_match_exact_and_tolerance_edges():
    labels = [_label(1, 50), _label(2, 150)]
    assert match_shots(labels, [_pred(1, 55), _pred(2, 144)], 5) == [(0, 0)]
    assert match_shots(labels, [_pred(1, 45), _pred(2, 156)], 6) == [(0, 0), (1, 1)]


def test_match_closest_first_not_first_come():
    labels = [_label(1, 50), _label(2, 54)]
    # Prediction at 53 is closer to label 2; prediction at 49 should get label 1.
    assert match_shots(labels, [_pred(1, 53), _pred(2, 49)], 5) == [(0, 1), (1, 0)]


def test_match_duplicate_predictions_count_once():
    pairs = match_shots([_label(1, 50)], [_pred(1, 50), _pred(2, 51)], 5)
    assert pairs == [(0, 0)]


def test_match_ties_broken_by_index():
    assert match_shots([_label(1, 50)], [_pred(1, 48), _pred(2, 52)], 5) == [(0, 0)]
    assert match_shots([_label(1, 48), _label(2, 52)], [_pred(1, 50)], 5) == [(0, 0)]


def test_match_empty_inputs():
    assert match_shots([], [_pred(1, 10)], 5) == []
    assert match_shots([_label(1, 20)], [], 5) == []


@pytest.mark.parametrize("tolerance", [-1, 2.0, True])
def test_match_rejects_bad_tolerance(tolerance):
    with pytest.raises(ValueError):
        match_shots([], [], tolerance)


# ----- metrics ---------------------------------------------------------
def test_detection_scores_edges():
    assert detection_scores(2, 1, 1)["precision"] == pytest.approx(2 / 3)
    none_predicted = detection_scores(0, 0, 3)
    assert none_predicted["precision"] is None and none_predicted["recall"] == 0 and none_predicted["f1"] is None
    no_labels = detection_scores(0, 2, 0)
    assert no_labels["recall"] is None and no_labels["precision"] == 0
    assert detection_scores(0, 1, 1)["f1"] == 0.0


def test_error_summary():
    summary = error_summary([-2, 1, 3, 0])
    assert summary == {"count": 4, "median_abs": 1.5, "mean_abs": 1.5, "p90_abs": 3, "max_abs": 3,
                       "mean_signed": 0.5}
    assert error_summary([])["median_abs"] is None
    assert error_summary([4, -1, 2])["median_abs"] == 2


def test_evaluate_clip_counts_and_outcomes():
    labels = [_label(1, 50, outcome="made", rim=True), _label(2, 150, outcome="missed", rim=True),
              _label(3, 250, outcome="unknown", rim=False, arm="left")]
    predictions = [_pred(1, 52, start=41), _pred(2, 151, outcome="missed"), _pred(3, 249), _pred(4, 400)]
    raw = evaluate_clip(labels, predictions, 5)
    assert [m["release_error"] for m in raw["matches"]] == [2, 1, -1]
    assert raw["matches"][0]["start_error"] == 1
    assert raw["unmatched_predicted_shots"] == [{"shot_number": 4, "release_frame": 400}]
    assert raw["_arm_agree"] == 2
    assert raw["_confusion"]["made"]["unknown"] == 1 and raw["_confusion"]["missed"]["missed"] == 1


# ----- job folders -----------------------------------------------------
def _job(tmp_path, name, shots, frame_count=300, fps=30.0, filename="clip.mp4", nested=False):
    folder = tmp_path / "analyzed" / name
    folder.mkdir(parents=True)
    metrics = {"shooting_metrics": {"shots": shots}} if nested else {"shot_count": len(shots), "shots": shots}
    (folder / "shooting_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    video = {"filename": filename, "width": 64, "height": 48, "fps": fps, "frame_count": frame_count}
    (folder / "detections.json").write_text(json.dumps({"video": video, "frames": []}), encoding="utf-8")
    return folder


def _setup(tmp_path, labels, sha=None, upload=b"video-bytes"):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "clip.mp4").write_bytes(upload)
    labels_dir = tmp_path / "labels"
    document = new_label_document("video3", sha or sha256_file(uploads / "clip.mp4"), 30.0, 300, "owner")
    document["shots"] = labels
    save_label_document(labels_dir / "video3.shots.json", document, overwrite=False)
    return labels_dir, uploads


def _metric_shot(number, release, arm="right"):
    return {"shot_number": number, "start_frame": release - 10, "release_frame": release,
            "end_frame": release + 10, "arm": arm, "color": [0, 0, 255], "trajectory": []}


def test_load_predicted_shots_flat_and_nested(tmp_path):
    flat = _job(tmp_path, "a", [_metric_shot(1, 50)])
    nested = _job(tmp_path, "b", [_metric_shot(1, 50)], nested=True)
    assert load_predicted_shots(flat) == load_predicted_shots(nested)
    assert load_predicted_shots(flat)[0]["outcome"] == "unknown"


@pytest.mark.parametrize(
    "shots, message",
    [
        ([{**_metric_shot(1, 50), "release_frame": None}], "release_frame"),
        ([_metric_shot(1, 50), _metric_shot(1, 90)], "unique"),
        ([{**_metric_shot(1, 50), "arm": "both"}], "arm"),
        ([{**_metric_shot(1, 50), "outcome": "swish"}], "outcome"),
    ],
)
def test_load_predicted_shots_rejects_bad(tmp_path, shots, message):
    with pytest.raises(ValueError, match=message):
        load_predicted_shots(_job(tmp_path, "bad", shots))


def test_evaluate_jobs_end_to_end(tmp_path):
    labels_dir, uploads = _setup(tmp_path, [_label(1, 50), _label(2, 150)])
    job = _job(tmp_path, "job1", [_metric_shot(1, 53), _metric_shot(2, 200)])
    body = evaluate_jobs({"video3": job}, labels_dir, uploads, 5)
    clip = body["clips"][0]
    assert clip["source_sha256_verified"] is True and clip["job_id"] == "job1"
    assert clip["shots"]["precision"] == 0.5 and clip["shots"]["recall"] == 0.5
    assert clip["release_frame_error"]["median_abs"] == 3
    assert clip["unmatched_label_shots"] == [2]
    assert body["totals"]["shots"]["true_positives"] == 1
    assert "_errors" not in clip


def test_evaluate_jobs_unverified_when_upload_missing(tmp_path):
    labels_dir, uploads = _setup(tmp_path, [_label(1, 50)])
    (uploads / "clip.mp4").unlink()
    body = evaluate_jobs({"video3": _job(tmp_path, "j", [])}, labels_dir, uploads, 5)
    assert body["clips"][0]["source_sha256_verified"] is False
    report = build_report(body, 5, "abc1234", False, datetime(2026, 11, 22, tzinfo=timezone.utc))
    assert any("not verified" in item for item in report["limitations"])


@pytest.mark.parametrize(
    "job_kwargs, sha, message",
    [
        ({"frame_count": 299}, None, "frames"),
        ({"fps": 25.0}, None, "fps"),
        ({"filename": "../clip.mp4"}, None, "bare file name"),
        ({}, "f" * 64, "different sha256"),
    ],
)
def test_evaluate_jobs_rejects_wrong_video(tmp_path, job_kwargs, sha, message):
    labels_dir, uploads = _setup(tmp_path, [_label(1, 50)], sha=sha)
    job = _job(tmp_path, "j", [_metric_shot(1, 50)], **job_kwargs)
    with pytest.raises(ValueError, match=message):
        evaluate_jobs({"video3": job}, labels_dir, uploads, 5)


def test_evaluate_jobs_requires_label(tmp_path):
    with pytest.raises(ValueError, match="video9"):
        evaluate_jobs({"video9": _job(tmp_path, "j", [])}, tmp_path / "labels", tmp_path, 5)


def test_evaluate_jobs_rejects_prediction_past_end(tmp_path):
    labels_dir, uploads = _setup(tmp_path, [_label(1, 50)])
    job = _job(tmp_path, "j", [_metric_shot(1, 295)])
    with pytest.raises(ValueError, match="after the last frame"):
        evaluate_jobs({"video3": job}, labels_dir, uploads, 5)


def test_parse_jobs(tmp_path):
    jobs_map = tmp_path / "jobs.json"
    jobs_map.write_text(json.dumps({"video3": "data/analyzed/x"}), encoding="utf-8")
    jobs = parse_jobs(["video8=data/analyzed/y"], jobs_map)
    assert sorted(jobs) == ["video3", "video8"]
    with pytest.raises(ValueError, match="twice"):
        parse_jobs(["video3=a"], jobs_map)
    with pytest.raises(ValueError, match="clip_id=job_folder"):
        parse_jobs(["video3"], None)
    with pytest.raises(ValueError):
        parse_jobs(["../x=a"], None)


def test_report_path_and_fields():
    now = datetime(2026, 11, 22, 9, 30, tzinfo=timezone.utc)
    assert default_report_path(__import__("pathlib").Path("r"), "abc1234", now).name == "2026-11-22_abc1234.json"
    report = build_report({"clips": [], "totals": {}}, 5, "abc1234", True, now)
    assert report["schema_version"] == "1.4" and report["mode"] == "saved_results"
    assert any("uncommitted" in item for item in report["limitations"])


def test_main_writes_once(tmp_path):
    labels_dir, uploads = _setup(tmp_path, [_label(1, 50)])
    job = _job(tmp_path, "j", [_metric_shot(1, 50)])
    output = tmp_path / "results" / "report.json"
    args = ["--job", f"video3={job}", "--labels-dir", str(labels_dir), "--uploads-dir", str(uploads),
            "--output", str(output)]
    assert main(args) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["totals"]["shots"]["recall"] == 1.0
    assert main(args) == 1  # refuses to overwrite
    assert main(["--labels-dir", str(labels_dir)]) == 1  # no jobs



# ----- set / follow-through frame error (B3) ----------------------------
def _label_with_set(number, release, set_frame, follow=None):
    shot = _label(number, release)
    shot["set_frame"] = set_frame
    if follow is not None:
        shot["follow_through_frame"] = follow
    return shot


def test_set_error_uses_phase_detection_when_present(tmp_path):
    job = _job(tmp_path, "j", [{**_metric_shot(1, 50), "set_frame": 47, "follow_through_frame": 56,
                                 "set": {"frame": 40}},
                                {**_metric_shot(2, 150), "set_frame": None, "set": {"frame": 140}}])
    predictions = load_predicted_shots(job)
    assert (predictions[0]["set_frame"], predictions[0]["set_basis"]) == (47, "phase_detection")
    assert (predictions[1]["set_frame"], predictions[1]["set_basis"]) == (None, "phase_detection_unavailable")
    raw = evaluate_clip([_label_with_set(1, 50, 45), _label_with_set(2, 150, 146)], predictions, 5)
    assert [m["set_error"] for m in raw["matches"]] == [2, None]
    assert raw["_coverage"]["set_frame"] == {"labelled": 2, "both": 1}


def test_set_error_falls_back_to_legacy_metric_frame(tmp_path):
    job = _job(tmp_path, "j", [{**_metric_shot(1, 50), "set": {"frame": 40}, "follow_through": {"frame": 60}}])
    prediction = load_predicted_shots(job)[0]
    assert (prediction["set_frame"], prediction["set_basis"]) == (40, "legacy_metric_frame")
    assert (prediction["follow_through_frame"], prediction["follow_through_basis"]) == (60, "legacy_metric_frame")
    raw = evaluate_clip([_label_with_set(1, 50, 47)], [prediction], 5)
    assert raw["matches"][0]["set_error"] == -7 and raw["matches"][0]["predicted_set_basis"] == "legacy_metric_frame"
    # No follow-through label: no follow-through error, even with a prediction.
    assert raw["matches"][0]["follow_through_error"] is None and raw["_errors"]["follow_through_frame"] == []


def test_unlabelled_set_is_not_scored(tmp_path):
    job = _job(tmp_path, "j", [{**_metric_shot(1, 50), "set_frame": 47}])
    raw = evaluate_clip([_label(1, 50)], load_predicted_shots(job), 5)  # label set_frame is None
    assert raw["_coverage"]["set_frame"] == {"labelled": 0, "both": 0} and raw["_errors"]["set_frame"] == []


def test_follow_through_scored_when_labelled(tmp_path):
    job = _job(tmp_path, "j", [{**_metric_shot(1, 50), "follow_through_frame": 58}])
    raw = evaluate_clip([_label_with_set(1, 50, None, follow=56)], load_predicted_shots(job), 5)
    assert raw["matches"][0]["follow_through_error"] == 2


@pytest.mark.parametrize("value", [0, 4.0, "47"])
def test_bad_predicted_set_frame_rejected(tmp_path, value):
    with pytest.raises(ValueError, match="set_frame"):
        load_predicted_shots(_job(tmp_path, "j", [{**_metric_shot(1, 50), "set_frame": value}]))


def test_set_error_in_report_totals(tmp_path):
    labels_dir, uploads = _setup(tmp_path, [_label_with_set(1, 50, 45), _label_with_set(2, 150, 146)])
    job = _job(tmp_path, "j1", [{**_metric_shot(1, 50), "set_frame": 48}, {**_metric_shot(2, 150), "set_frame": 145}])
    body = evaluate_jobs({"video3": job}, labels_dir, uploads, 5)
    total = body["totals"]["set_frame_error"]
    assert (total["count"], total["matched_with_label"], total["median_abs"], total["mean_signed"]) == (2, 2, 2.0, 1.0)
    assert body["totals"]["follow_through_frame_error"]["count"] == 0
