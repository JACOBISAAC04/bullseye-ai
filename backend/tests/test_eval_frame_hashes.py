import json

import cv2
import numpy as np
import pytest

from tools import eval_frame_hashes as efh


def _gradient(w=64, h=48):
    row = np.linspace(0, 255, w, dtype=np.uint8)
    return np.dstack([np.tile(row, (h, 1))] * 3)


def test_dhash_survives_resize_and_stretch():
    img = _gradient()
    base = efh.dhash(img)
    assert efh.hamming(base, efh.dhash(cv2.resize(img, (128, 96)))) <= 2
    assert efh.hamming(base, efh.dhash(cv2.resize(img, (640, 640)))) <= 2


def test_dhash_differs_for_flipped_image():
    img = _gradient()
    assert efh.hamming(efh.dhash(img), efh.dhash(img[:, ::-1].copy())) > 32


def test_dhash_grayscale_matches_bgr():
    img = _gradient()
    assert efh.dhash(img) == efh.dhash(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


@pytest.mark.parametrize("bad", [None, np.zeros((4, 4), dtype=np.float32), np.zeros((4, 4, 4), dtype=np.uint8)])
def test_dhash_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        efh.dhash(bad)


def test_hamming_validates():
    assert efh.hamming(0b1011, 0b0001) == 2
    with pytest.raises(ValueError):
        efh.hamming(-1, 0)
    with pytest.raises(ValueError):
        efh.hamming(1.0, 0)


def _write_video(path, frames=7):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(frames):
        frame = _gradient()
        frame[:, : 8 * i] = 0
        writer.write(frame)
    writer.release()


def test_build_and_main(tmp_path):
    _write_video(tmp_path / "a.avi")
    manifest = {"clips": [{"clip_id": "a", "file": "a.avi", "tags": {"split": "test"}}]}
    report = efh.build(manifest, tmp_path, every=3)
    assert report["clips"]["a"]["split"] == "test"
    assert 3 <= len(report["clips"]["a"]["hashes"]) <= 24
    assert all(len(h) == 16 for h in report["clips"]["a"]["hashes"])
    assert report["limitations"]

    manifest_path = tmp_path / "m.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "h.json"
    args = ["--clips-dir", str(tmp_path), "--manifest", str(manifest_path), "--output", str(out)]
    assert efh.main(args) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["hash"] == "dhash"
    assert efh.main(args) == 1  # refuses to overwrite


def test_build_rejects_missing_and_duplicate(tmp_path):
    _write_video(tmp_path / "a.avi")
    with pytest.raises(ValueError):
        efh.build({"clips": [{"clip_id": "x", "file": "missing.avi"}]}, tmp_path)
    dup = {"clips": [{"clip_id": "a", "file": "a.avi"}, {"clip_id": "a", "file": "a.avi"}]}
    with pytest.raises(ValueError):
        efh.build(dup, tmp_path)


def test_hash_video_rejects_bad_every(tmp_path):
    with pytest.raises(ValueError):
        efh.hash_video(tmp_path / "a.avi", every=0)


def test_variant_hashes_cover_rotation_and_flip():
    img = _gradient()
    img[:10, :10] = 0
    variants = efh.variant_hashes(img)
    assert efh.dhash(img) in variants
    for candidate in (cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), cv2.flip(img, 1)):
        assert min(efh.hamming(efh.dhash(candidate), v) for v in variants) == 0
    assert len(variants) == len(set(variants))
