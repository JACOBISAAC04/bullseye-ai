"""Tests for tools/shot_labels.py (M1 label format)."""

import copy
import json

import pytest

from tools.shot_labels import (
    upgrade_to_current,
    label_path,
    load_label_document,
    main,
    new_label_document,
    save_label_document,
    sha256_file,
    validate_label_document,
    write_json_atomic,
)

SHA = "a" * 64


def _shot(number=1, start=10, set_frame=20, release=25, end=40, outcome="made", rim_visible=True):
    return {
        "shot_number": number,
        "start_frame": start,
        "set_frame": set_frame,
        "release_frame": release,
        "end_frame": end,
        "outcome": outcome,
        "arm": "right",
        "rim_visible": rim_visible,
        "notes": "",
    }


def _document(shots=None):
    document = new_label_document("video3", SHA, 24.0, 100, "owner")
    document["shots"] = shots if shots is not None else [_shot()]
    return document


def test_valid_document_passes():
    document = _document([_shot(1), _shot(2, 50, None, 60, 80, "unknown", False)])
    assert validate_label_document(document) is document


def test_empty_document_is_valid():
    assert new_label_document("clip_1", SHA, 30, 10, "owner")["shots"] == []


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.update(schema_version="2.0"), "schema_version"),
        (lambda d: d.update(clip_id="../x"), "clip_id"),
        (lambda d: d.update(source_sha256="ABC"), "source_sha256"),
        (lambda d: d.update(fps=float("nan")), "fps"),
        (lambda d: d.update(fps=0), "fps"),
        (lambda d: d.update(total_frames=True), "total_frames"),
        (lambda d: d.update(frame_numbering="0_based"), "frame_numbering"),
        (lambda d: d.update(labeller=" "), "labeller"),
        (lambda d: d.update(labelled_at_utc="yesterday"), "labelled_at_utc"),
        (lambda d: d.update(extra=1), "keys"),
        (lambda d: d["limitations"].append(3), "limitations"),
    ],
)
def test_document_field_errors(mutate, message):
    document = _document()
    mutate(document)
    with pytest.raises(ValueError, match=message):
        validate_label_document(document)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"start_frame": 0}, "between 1 and 100"),
        ({"end_frame": 101}, "between 1 and 100"),
        ({"release_frame": 25.0}, "integer"),
        ({"set_frame": 30}, "set_frame"),
        ({"set_frame": 5}, "set_frame"),
        ({"release_frame": 45}, "start <= release <= end"),
        ({"start_frame": 40, "set_frame": None, "release_frame": 40}, "before end_frame"),
        ({"outcome": "swish"}, "outcome"),
        ({"arm": "both"}, "arm"),
        ({"rim_visible": 1}, "rim_visible"),
        ({"rim_visible": False}, "rim is not visible"),
        ({"notes": None}, "notes"),
        ({"shot_number": True}, "shot_number"),
    ],
)
def test_shot_field_errors(changes, message):
    shot = _shot()
    shot.update(changes)
    with pytest.raises(ValueError, match=message):
        validate_label_document(_document([shot]))


def test_missing_shot_key_rejected():
    shot = _shot()
    del shot["arm"]
    with pytest.raises(ValueError, match="shot keys"):
        validate_label_document(_document([shot]))


def test_shot_numbers_must_be_sequential():
    with pytest.raises(ValueError, match="1, 2, 3"):
        validate_label_document(_document([_shot(1), _shot(3, 50, 55, 60, 80)]))


def test_overlapping_shots_rejected():
    with pytest.raises(ValueError, match="overlap"):
        validate_label_document(_document([_shot(1), _shot(2, 40, None, 60, 80)]))


def test_out_of_order_shots_rejected():
    with pytest.raises(ValueError, match="overlap or are out of order"):
        validate_label_document(_document([_shot(1, 50, None, 60, 80), _shot(2)]))


def test_label_path_validates_clip_id(tmp_path):
    assert label_path("video3", tmp_path) == tmp_path / "video3.shots.json"
    with pytest.raises(ValueError):
        label_path("a/b", tmp_path)


def test_save_refuses_overwrite_and_round_trips(tmp_path):
    path = tmp_path / "labels" / "video3.shots.json"
    document = _document()
    save_label_document(path, document, overwrite=False)
    assert load_label_document(path) == document
    with pytest.raises(FileExistsError):
        save_label_document(path, document, overwrite=False)
    changed = copy.deepcopy(document)
    changed["shots"][0]["notes"] = "edited"
    save_label_document(path, changed, overwrite=True)
    assert load_label_document(path)["shots"][0]["notes"] == "edited"
    assert sorted(p.name for p in path.parent.iterdir()) == ["video3.shots.json"]


def test_save_rejects_invalid_document_without_writing(tmp_path):
    path = tmp_path / "x.shots.json"
    document = _document()
    document["fps"] = -1
    with pytest.raises(ValueError):
        save_label_document(path, document, overwrite=False)
    assert not path.exists()


def test_write_json_atomic_cleans_up_on_failure(tmp_path):
    path = tmp_path / "out.json"
    with pytest.raises(TypeError):
        write_json_atomic(path, {"bad": object()}, overwrite=False)
    assert list(tmp_path.iterdir()) == []


def test_load_rejects_nan(tmp_path):
    path = tmp_path / "x.shots.json"
    text = json.dumps(_document()).replace('"fps": 24.0', '"fps": NaN')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="NaN"):
        load_label_document(path)


def test_sha256_file(tmp_path):
    path = tmp_path / "a.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_main_reports_valid_and_invalid(tmp_path):
    good = save_label_document(tmp_path / "good.shots.json", _document(), overwrite=False)
    bad = tmp_path / "bad.shots.json"
    bad.write_text("{}", encoding="utf-8")
    assert main([str(good)]) == 0
    assert main([str(good), str(bad)]) == 1


def test_schema_1_0_still_valid_and_rejects_follow_through():
    document = _document()
    document["schema_version"] = "1.0"
    assert validate_label_document(document) is document
    document["shots"][0]["follow_through_frame"] = 30
    with pytest.raises(ValueError, match="shot keys"):
        validate_label_document(document)


@pytest.mark.parametrize("value, ok", [(None, True), (26, True), (100, True), (25, False), (101, False), (30.0, False)])
def test_follow_through_frame_rules(value, ok):
    shot = _shot()
    shot["follow_through_frame"] = value
    document = _document([shot])
    if ok:
        assert validate_label_document(document)["schema_version"] == "1.1"
    else:
        with pytest.raises(ValueError, match="follow_through_frame"):
            validate_label_document(document)


def test_upgrade_to_current_adds_null_follow_through():
    document = _document()
    document["schema_version"] = "1.0"
    upgraded = upgrade_to_current(document)
    assert upgraded["schema_version"] == "1.1" and upgraded["shots"][0]["follow_through_frame"] is None
    assert document["schema_version"] == "1.0"  # input not modified


def test_unknown_schema_rejected():
    document = _document()
    document["schema_version"] = "2.0"
    with pytest.raises(ValueError, match="schema_version"):
        validate_label_document(document)
