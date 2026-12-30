"""Tests for tools/eval_manifest.py (no real video is decoded)."""

import pytest

from tools.eval_manifest import (
    add_clip,
    build_entry,
    check_clips,
    empty_manifest,
    load_manifest,
    main,
    parse_tags,
    validate_manifest,
    validate_relative_name,
)
from tools.shot_labels import write_json_atomic


def _probe(_path):
    return {"fps": 30.0, "total_frames": 120, "width": 640, "height": 360}


def _clips(tmp_path):
    clips = tmp_path / "clips"
    (clips / "sub").mkdir(parents=True)
    (clips / "a.mp4").write_bytes(b"clip-a")
    (clips / "sub" / "b.mp4").write_bytes(b"clip-b")
    return clips


@pytest.mark.parametrize("name", ["", "/a.mp4", "C:/a.mp4", "a\\b.mp4", "../a.mp4", "a/./b.mp4"])
def test_relative_name_rejects_unsafe(name):
    with pytest.raises(ValueError):
        validate_relative_name(name)


def test_build_and_add_entries(tmp_path):
    clips = _clips(tmp_path)
    a = build_entry(clips, "a.mp4", "a", {"camera_angle": "side"}, probe=_probe)
    b = build_entry(clips, "sub/b.mp4", "b", {}, probe=_probe)
    manifest = add_clip(add_clip(empty_manifest(), a), b)
    assert [entry["file"] for entry in manifest["clips"]] == ["a.mp4", "sub/b.mp4"]
    assert a["size_bytes"] == 6 and len(a["sha256"]) == 64
    assert check_clips(manifest, clips) == []


def test_duplicates_rejected(tmp_path):
    clips = _clips(tmp_path)
    a = build_entry(clips, "a.mp4", "a", {}, probe=_probe)
    manifest = add_clip(empty_manifest(), a)
    with pytest.raises(ValueError, match="duplicate clip_id"):
        add_clip(manifest, {**a, "file": "sub/b.mp4", "sha256": "b" * 64})
    with pytest.raises(ValueError, match="duplicates another clip"):
        add_clip(manifest, {**a, "clip_id": "copy"})


def test_missing_clip_rejected(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        build_entry(_clips(tmp_path), "none.mp4", "none", {}, probe=_probe)


def test_check_reports_missing_and_changed(tmp_path):
    clips = _clips(tmp_path)
    manifest = add_clip(
        add_clip(empty_manifest(), build_entry(clips, "a.mp4", "a", {}, probe=_probe)),
        build_entry(clips, "sub/b.mp4", "b", {}, probe=_probe),
    )
    (clips / "a.mp4").write_bytes(b"changed")
    (clips / "sub" / "b.mp4").unlink()
    problems = check_clips(manifest, clips)
    assert len(problems) == 2
    assert "sha256 mismatch" in problems[0] and "missing" in problems[1]


@pytest.mark.parametrize(
    "pairs, message", [(["angle"], "name=value"), (["a=1", "a=2"], "duplicate")]
)
def test_parse_tags_errors(pairs, message):
    with pytest.raises(ValueError, match=message):
        parse_tags(pairs)


def test_bad_tag_values_rejected(tmp_path):
    clips = _clips(tmp_path)
    with pytest.raises(ValueError, match="tag"):
        build_entry(clips, "a.mp4", "a", {"Angle": "side"}, probe=_probe)
    with pytest.raises(ValueError, match="tag"):
        build_entry(clips, "a.mp4", "a", {"angle": ""}, probe=_probe)


def test_load_missing_manifest_is_empty(tmp_path):
    assert load_manifest(tmp_path / "none.json") == empty_manifest()


def test_validate_rejects_extra_keys():
    with pytest.raises(ValueError):
        validate_manifest({**empty_manifest(), "root": "D:/clips"})


def test_main_check(tmp_path, monkeypatch):
    clips = _clips(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = add_clip(empty_manifest(), build_entry(clips, "a.mp4", "a", {}, probe=_probe))
    write_json_atomic(manifest_path, manifest, overwrite=False)
    monkeypatch.setenv("BULLSEYE_CLIPS_DIR", str(clips))
    assert main(["--manifest", str(manifest_path), "check"]) == 0
    (clips / "a.mp4").write_bytes(b"x")
    assert main(["--manifest", str(manifest_path), "check"]) == 1


def test_main_requires_clips_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("BULLSEYE_CLIPS_DIR", raising=False)
    assert main(["--manifest", str(tmp_path / "m.json"), "check"]) == 1


@pytest.mark.parametrize("before", [True, False])
def test_clips_dir_accepted_before_or_after_subcommand(tmp_path, monkeypatch, before):
    monkeypatch.delenv("BULLSEYE_CLIPS_DIR", raising=False)
    clips = _clips(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr("tools.eval_manifest.probe_video", _probe)
    common = ["--manifest", str(manifest_path)]
    clips_arg = ["--clips-dir", str(clips)]
    add = common + (clips_arg + ["add", "a.mp4"] if before else ["add", "a.mp4"] + clips_arg)
    check = common + (clips_arg + ["check"] if before else ["check"] + clips_arg)
    assert main(add) == 0
    assert main(check) == 0
    assert load_manifest(manifest_path)["clips"][0]["clip_id"] == "a"
