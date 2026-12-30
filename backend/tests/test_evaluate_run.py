"""Tests for tools/evaluate.py run mode (a fake pipeline, no models)."""

import json
import uuid
from pathlib import Path

import pytest

from tools import evaluate
from tools.eval_manifest import add_clip, build_entry, empty_manifest
from tools.evaluate import main, run_pipeline, select_run_clips, verify_run_sources
from tools.shot_labels import new_label_document, save_label_document, sha256_file, write_json_atomic


def _probe(_path):
    return {"fps": 30.0, "total_frames": 300, "width": 64, "height": 48}


def _label_shot(number, release):
    return {"shot_number": number, "start_frame": release - 10, "set_frame": None, "release_frame": release,
            "end_frame": release + 10, "outcome": "missed", "arm": "right", "rim_visible": True, "notes": ""}


@pytest.fixture
def workspace(tmp_path):
    """Clips folder, manifest with three clips, labels for two of them."""
    clips = tmp_path / "clips"
    clips.mkdir()
    manifest = empty_manifest()
    for clip_id in ("alpha", "beta", "gamma"):
        (clips / f"{clip_id}.mp4").write_bytes(f"video-{clip_id}".encode())
        manifest = add_clip(manifest, build_entry(clips, f"{clip_id}.mp4", clip_id, {}, probe=_probe))
    manifest_path = tmp_path / "manifest.json"
    write_json_atomic(manifest_path, manifest, overwrite=False)
    labels = tmp_path / "labels"
    for clip_id, releases in (("alpha", [50, 150]), ("beta", [80])):
        document = new_label_document(clip_id, sha256_file(clips / f"{clip_id}.mp4"), 30.0, 300, "owner")
        document["shots"] = [_label_shot(n, r) for n, r in enumerate(releases, start=1)]
        save_label_document(labels / f"{clip_id}.shots.json", document, overwrite=False)
    return {"root": tmp_path, "clips": clips, "manifest": manifest, "manifest_path": manifest_path,
            "labels": labels}


def fake_pipeline(predicted_releases, fail=()):
    """Mimic run_full_analysis: create <root>/<job_id>/ and write its JSON.

    ``predicted_releases`` and ``fail`` are keyed by clip id (the video stem).
    """
    calls = []
    hands_seen = {}

    def analyze(video_path, job_id, output_root, shooting_hand=None):
        calls.append((Path(video_path).name, job_id, Path(output_root)))
        hands_seen[Path(video_path).stem] = shooting_hand
        clip_id = Path(video_path).stem
        folder = Path(output_root) / job_id
        folder.mkdir(parents=True, exist_ok=False)
        if clip_id in fail:
            raise ValueError("No pose detected in video")
        video = {"filename": Path(video_path).name, "width": 64, "height": 48, "fps": 30.0, "frame_count": 300}
        (folder / "detections.json").write_text(json.dumps({"video": video, "frames": []}), encoding="utf-8")
        shots = [{"shot_number": n, "start_frame": r - 12, "release_frame": r, "end_frame": r + 9,
                  "arm": "right"} for n, r in enumerate(predicted_releases.get(clip_id, []), start=1)]
        (folder / "shooting_metrics.json").write_text(json.dumps({"shots": shots}), encoding="utf-8")
        return {"shot_count": len(shots), "stage_timings": {"YOLO26": 1.5, "TOTAL_PIPELINE": 3.0},
                "ball_runtime": {"requested": "openvino_gpu", "effective": "openvino_gpu", "device": "intel:gpu"}}

    analyze.calls = calls
    analyze.hands = hands_seen
    return analyze


def _args(ws, *extra):
    return ["--run", "--clips-dir", str(ws["clips"]), "--manifest", str(ws["manifest_path"]),
            "--labels-dir", str(ws["labels"]), "--runs-dir", str(ws["root"] / "runs"),
            "--results-dir", str(ws["root"] / "results"), *extra]


def _only_report(ws):
    reports = list((ws["root"] / "results").glob("*.json"))
    assert len(reports) == 1
    return json.loads(reports[0].read_text(encoding="utf-8"))


def test_select_labelled_clips_and_skip_unlabelled(workspace):
    entries, skipped = select_run_clips(workspace["manifest"], workspace["labels"], [])
    assert [e["clip_id"] for e in entries] == ["alpha", "beta"] and skipped == ["gamma"]
    entries, skipped = select_run_clips(workspace["manifest"], workspace["labels"], ["beta"])
    assert [e["clip_id"] for e in entries] == ["beta"] and skipped == []


@pytest.mark.parametrize(
    "requested, message",
    [(["delta"], "not in the manifest"), (["gamma"], "no label file"), (["alpha", "alpha"], "twice"),
     (["../x"], "clip_id")],
)
def test_select_rejects_bad_requests(workspace, requested, message):
    with pytest.raises(ValueError, match=message):
        select_run_clips(workspace["manifest"], workspace["labels"], requested)


def test_select_needs_some_labelled_clip(workspace, tmp_path):
    with pytest.raises(ValueError, match="no manifest clip has a label"):
        select_run_clips(workspace["manifest"], tmp_path / "empty", [])


def test_verify_sources_checks_manifest_and_label(workspace):
    entries, _ = select_run_clips(workspace["manifest"], workspace["labels"], [])
    sources = verify_run_sources(entries, workspace["clips"], workspace["labels"])
    assert sources == {"alpha": workspace["clips"] / "alpha.mp4", "beta": workspace["clips"] / "beta.mp4"}
    (workspace["clips"] / "beta.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="beta: sha256 differs from the manifest"):
        verify_run_sources(entries, workspace["clips"], workspace["labels"])
    (workspace["clips"] / "beta.mp4").unlink()
    with pytest.raises(ValueError, match="beta: clip not found"):
        verify_run_sources(entries, workspace["clips"], workspace["labels"])


def test_verify_sources_detects_label_for_other_file(workspace):
    entry = dict(workspace["manifest"]["clips"][0])  # alpha's manifest entry ...
    other = workspace["clips"] / "beta.mp4"          # ... pointing at beta's bytes
    entry["file"] = "beta.mp4"
    entry["sha256"] = sha256_file(other)
    with pytest.raises(ValueError, match="alpha: sha256 differs from the label"):
        verify_run_sources([entry], workspace["clips"], workspace["labels"])


def test_run_mode_end_to_end(workspace):
    analyze = fake_pipeline({"alpha": [52, 150, 260], "beta": [79]})
    assert main(_args(workspace), analyze=analyze) == 0
    report = _only_report(workspace)
    assert report["mode"] == "run" and report["schema_version"] == "1.4"
    assert [c["clip_id"] for c in report["clips"]] == ["alpha", "beta"]
    assert all(c["pipeline_status"] == "completed" and c["source_sha256_verified"] for c in report["clips"])
    totals = report["totals"]["shots"]
    assert (totals["true_positives"], totals["false_positives"], totals["false_negatives"]) == (3, 1, 0)
    run = report["run"]
    assert run["skipped_unlabelled"] == ["gamma"]
    assert run["clips"]["alpha"]["stage_timings"] == {"YOLO26": 1.5, "TOTAL_PIPELINE": 3.0}
    assert run["clips"]["alpha"]["ball_runtime"] == {"requested": "openvino_gpu", "effective": "openvino_gpu",
                                                     "device": "intel:gpu"}
    assert set(run["env_flags"]) == set(evaluate.RECORDED_ENV_FLAGS)
    assert any("Run mode" in item for item in report["limitations"])
    assert any("gamma" in item for item in report["limitations"])
    # Jobs went to eval/runs/<run_id>/<clip_id>/<job_id>, with a fresh UUID4 job id per clip
    # (Phase 30 mechanics rejects other ids); clips read straight from the clips folder.
    run_root = Path(run["output_root"])
    assert run_root.parent == workspace["root"] / "runs"
    assert [(name, root) for name, _, root in analyze.calls] == [
        ("alpha.mp4", run_root / "alpha"), ("beta.mp4", run_root / "beta")]
    job_ids = [job for _, job, _ in analyze.calls]
    assert all(uuid.UUID(job).version == 4 and str(uuid.UUID(job)) == job for job in job_ids)
    assert len(set(job_ids)) == 2
    assert [run["clips"][c]["job_id"] for c in ("alpha", "beta")] == job_ids
    assert [c["job_id"] for c in report["clips"]] == job_ids
    assert (run_root / "alpha" / job_ids[0] / "shooting_metrics.json").is_file()
    assert (workspace["root"] / "results" / f"{run['run_id']}.json").is_file()


def test_run_mode_records_pipeline_failure_and_continues(workspace):
    analyze = fake_pipeline({"beta": [79]}, fail={"alpha"})
    assert main(_args(workspace), analyze=analyze) == 0
    report = _only_report(workspace)
    alpha, beta = report["clips"]
    assert alpha["pipeline_status"] == "failed" and "No pose detected" in alpha["pipeline_error"]
    assert alpha["shots"]["false_negatives"] == 2 and alpha["predicted_shots"] == 0
    assert beta["pipeline_status"] == "completed" and beta["shots"]["recall"] == 1.0
    assert report["run"]["clips"]["alpha"]["status"] == "failed"
    assert uuid.UUID(report["run"]["clips"]["alpha"]["job_id"]).version == 4
    assert report["run"]["clips"]["alpha"]["ball_runtime"] is None
    assert report["totals"]["shots"]["recall"] == pytest.approx(1 / 3)
    assert any("pipeline failed on: alpha" in item for item in report["limitations"])


def test_run_mode_only_requested_clip(workspace):
    analyze = fake_pipeline({"beta": [79]})
    assert main(_args(workspace, "--clip", "beta"), analyze=analyze) == 0
    assert [call[0] for call in analyze.calls] == ["beta.mp4"]
    assert _only_report(workspace)["run"]["skipped_unlabelled"] == []


def test_run_mode_stops_before_running_on_hash_mismatch(workspace):
    (workspace["clips"] / "alpha.mp4").write_bytes(b"tampered")
    analyze = fake_pipeline({})
    assert main(_args(workspace), analyze=analyze) == 1
    assert analyze.calls == [] and not (workspace["root"] / "runs").exists()


def test_run_pipeline_refuses_existing_folder(tmp_path):
    (tmp_path / "run1").mkdir()
    with pytest.raises(ValueError, match="already exists"):
        run_pipeline({"a": tmp_path / "a.mp4"}, tmp_path / "run1", fake_pipeline({}))


@pytest.mark.parametrize(
    "argv",
    [["--run", "--job", "a=b"], ["--clip", "a", "--job", "a=b"], ["--run"]],
)
def test_run_mode_argument_errors(argv, monkeypatch):
    monkeypatch.delenv("BULLSEYE_CLIPS_DIR", raising=False)
    assert main(argv, analyze=fake_pipeline({})) == 1


def test_default_analyze_passes_output_root(monkeypatch, tmp_path):
    from app.api import video

    seen = {}

    def fake_run_full_analysis(video_path, job_id, progress_callback=None, output_root=None,
                               shooting_hand=None):
        seen.update(video_path=video_path, job_id=job_id, output_root=output_root,
                    shooting_hand=shooting_hand)
        return {"stage_timings": {}}

    monkeypatch.setattr(video, "run_full_analysis", fake_run_full_analysis)
    evaluate._default_analyze(tmp_path / "a.mp4", "alpha", tmp_path / "runs" / "r1")
    assert seen == {"video_path": tmp_path / "a.mp4", "job_id": "alpha",
                    "output_root": tmp_path / "runs" / "r1", "shooting_hand": None}
    evaluate._default_analyze(tmp_path / "a.mp4", "alpha", tmp_path / "runs" / "r1", shooting_hand="left")
    assert seen["shooting_hand"] == "left"


# ----- --split ------------------------------------------------------------
@pytest.fixture
def split_workspace(workspace):
    """alpha=dev (labelled), beta=test (labelled), gamma=test (unlabelled)."""
    splits = {"alpha": "dev", "beta": "test", "gamma": "test"}
    for entry in workspace["manifest"]["clips"]:
        entry["tags"] = {"split": splits[entry["clip_id"]]}
    write_json_atomic(workspace["manifest_path"], workspace["manifest"], overwrite=True)
    return workspace


def test_select_by_split(split_workspace):
    ws = split_workspace
    entries, skipped = select_run_clips(ws["manifest"], ws["labels"], [], "test")
    assert [e["clip_id"] for e in entries] == ["beta"] and skipped == ["gamma"]
    entries, skipped = select_run_clips(ws["manifest"], ws["labels"], [], "dev")
    assert [e["clip_id"] for e in entries] == ["alpha"] and skipped == []
    entries, _ = select_run_clips(ws["manifest"], ws["labels"], ["beta"], "test")
    assert [e["clip_id"] for e in entries] == ["beta"]


@pytest.mark.parametrize(
    "requested, split, message",
    [(["alpha"], "test", "split='dev', not 'test'"), ([], "holdout", "in split 'holdout'"),
     ([], "", "non-empty"), ([], " test", "non-empty")],
)
def test_select_by_split_rejects(split_workspace, requested, split, message):
    with pytest.raises(ValueError, match=message):
        select_run_clips(split_workspace["manifest"], split_workspace["labels"], requested, split)


def test_run_mode_split_runs_only_that_split(split_workspace):
    analyze = fake_pipeline({"beta": [79]})
    assert main(_args(split_workspace, "--split", "test"), analyze=analyze) == 0
    assert [call[0] for call in analyze.calls] == ["beta.mp4"]
    report = _only_report(split_workspace)
    assert [c["clip_id"] for c in report["clips"]] == ["beta"]
    assert report["run"]["split"] == "test" and report["run"]["splits"] == {"beta": "test"}
    assert report["run"]["skipped_unlabelled"] == ["gamma"]
    assert not any("several splits" in item for item in report["limitations"])


def test_run_mode_without_split_flags_mixed_splits(split_workspace):
    assert main(_args(split_workspace), analyze=fake_pipeline({"alpha": [50, 150], "beta": [79]})) == 0
    report = _only_report(split_workspace)
    assert report["run"]["split"] is None
    assert report["run"]["splits"] == {"alpha": "dev", "beta": "test"}
    assert any("several splits" in item and "dev, test" in item for item in report["limitations"])


def test_split_needs_run_mode(tmp_path):
    assert main(["--job", f"a={tmp_path}", "--split", "test"], analyze=fake_pipeline({})) == 1


# ----- declared shooting hand from the manifest (2026-12-16) ------------

def test_manifest_shooting_hands_only_accepts_right_or_left():
    entries = [{"clip_id": "a", "tags": {"shooting_hand": "right"}},
               {"clip_id": "b", "tags": {"shooting_hand": "left"}},
               {"clip_id": "c", "tags": {"shooting_hand": "both"}},
               {"clip_id": "d", "tags": {}}]
    assert evaluate.manifest_shooting_hands(entries) == {"a": "right", "b": "left", "c": None, "d": None}


def test_run_mode_passes_each_clips_manifest_hand(tmp_path, workspace):
    manifest = json.loads(workspace["manifest_path"].read_text(encoding="utf-8"))
    for entry in manifest["clips"]:
        if entry["clip_id"] == "alpha":
            entry["tags"]["shooting_hand"] = "left"
    workspace["manifest_path"].write_text(json.dumps(manifest), encoding="utf-8")
    analyze = fake_pipeline({"alpha": [50, 150], "beta": [80]})
    assert main(_args(workspace), analyze=analyze) == 0
    assert analyze.hands == {"alpha": "left", "beta": None}
    run = _only_report(workspace)["run"]
    assert {c: r["shooting_hand"] for c, r in run["clips"].items()} == {"alpha": "left", "beta": None}
