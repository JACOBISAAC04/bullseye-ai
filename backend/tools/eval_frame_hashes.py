"""Perceptual hashes of evaluation-clip frames, for the training leak guard.

The Colab training notebook (``colab/Bullseye_train_hoop_ball_yolo26s.ipynb``)
drops any public-dataset image whose hash is close to a frame of a dev or
test clip, so evaluation footage can never end up in training data (several
test clips came from the web, as public datasets do).

The output holds 64-bit difference hashes only (no pixels). It is safe to
upload to Colab, and it is not committed (regenerate it when the manifest
changes).

Usage (from ``backend/``):
    python -m tools.eval_frame_hashes --clips-dir path/to/clips [--every 5] [--output eval/frame_hashes.json]

The notebook re-implements ``dhash`` with the same steps: grayscale, INTER_AREA
resize to 9x8, compare horizontally adjacent pixels, then pack the 64 bits
row-major, most significant bit first.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

SCHEMA_VERSION = "1.0"
HASH_BITS = 64
DEFAULT_EVERY = 5
DEFAULT_MANIFEST = Path("eval/manifest.json")
DEFAULT_OUTPUT = Path("eval/frame_hashes.json")

LIMITATIONS = [
    "Difference hashes survive resizing, stretching and re-encoding, but not crops, "
    "letterboxing, flips or heavy augmentation; the guard cannot catch those.",
    "Only every Nth frame is hashed; neighbouring frames are near-identical, so "
    "the notebook's Hamming threshold also catches the frames in between.",
]


def dhash(image) -> int:
    """64-bit difference hash of a BGR or grayscale uint8 image."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("image must be a uint8 numpy array")
    if image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError("image must be HxW or HxWx3")
    if gray.shape[0] < 1 or gray.shape[1] < 1:
        raise ValueError("image must not be empty")
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def hamming(a: int, b: int) -> int:
    if type(a) is not int or type(b) is not int or a < 0 or b < 0:
        raise ValueError("hashes must be non-negative ints")
    return bin(a ^ b).count("1")


_ROTATIONS = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)


def variant_hashes(frame) -> list:
    """dhash of the frame in 4 rotations x (plain, mirrored): 8 ints, deduplicated in order.

    Phone clips carry rotation metadata and datasets often flip images, so a
    leaked evaluation frame may appear in any of these orientations.
    """
    out = []
    for rotation in _ROTATIONS:
        rotated = frame if rotation is None else cv2.rotate(frame, rotation)
        for image in (rotated, cv2.flip(rotated, 1)):
            value = dhash(image)
            if value not in out:
                out.append(value)
    return out


def hash_video(video_path, every: int = DEFAULT_EVERY) -> list:
    """Hex hashes (all orientation variants) of frames 0, every, 2*every, ... (0-indexed)."""
    if type(every) is not int or every < 1:
        raise ValueError("every must be a positive int")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("could not open video")
    hashes = []
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % every == 0:
                hashes.extend(f"{value:016x}" for value in variant_hashes(frame))
            index += 1
    finally:
        cap.release()
    if not hashes:
        raise ValueError("no readable frames")
    return hashes


def build(manifest: dict, clips_dir: Path, every: int = DEFAULT_EVERY) -> dict:
    if not isinstance(manifest, dict) or not isinstance(manifest.get("clips"), list):
        raise ValueError("manifest must have a clips list")
    clips = {}
    for clip in manifest["clips"]:
        clip_id = clip.get("clip_id")
        if not isinstance(clip_id, str) or not clip_id:
            raise ValueError("clip_id must be a non-empty string")
        if clip_id in clips:
            raise ValueError(f"duplicate clip_id {clip_id}")
        path = Path(clips_dir) / clip["file"]
        if not path.is_file():
            raise ValueError(f"clip file missing for {clip_id}")
        clips[clip_id] = {
            "split": clip.get("tags", {}).get("split"),
            "hashes": hash_video(path, every),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hash": "dhash",
        "hash_bits": HASH_BITS,
        "every_nth_frame": every,
        "variants": "4 rotations x (plain, horizontal flip)",
        "clips": clips,
        "limitations": list(LIMITATIONS),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips-dir", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--every", type=int, default=DEFAULT_EVERY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = build(manifest, args.clips_dir, args.every)
    if args.output.exists():
        print(f"refusing to overwrite {args.output}; delete it first", file=sys.stderr)
        return 1
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    total = sum(len(c["hashes"]) for c in report["clips"].values())
    print(f"{len(report['clips'])} clips, {total} frame hashes -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
