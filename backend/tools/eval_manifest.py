"""Manifest of the M1 evaluation clips.

The clips live outside the repository (for example ``path/to/clips``).
``eval/manifest.json`` stores only each clip's relative file name, hash and
basic video facts, so the folder can move without editing the manifest.

Run from ``backend/``::

    python -m tools.eval_manifest add --clips-dir path/to/clips video3.mp4 \\
        --tag camera_angle=side --tag shooting_hand=right
    python -m tools.eval_manifest check --clips-dir path/to/clips

``--clips-dir`` may come before or after the subcommand and defaults to the
``BULLSEYE_CLIPS_DIR`` environment variable.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any

from tools.shot_labels import (
    load_json_document,
    sha256_file,
    validate_clip_id,
    write_json_atomic,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"
DEFAULT_MANIFEST = Path("eval/manifest.json")
CLIPS_DIR_ENV = "BULLSEYE_CLIPS_DIR"
_ENTRY_KEYS = {"clip_id", "file", "sha256", "size_bytes", "fps", "total_frames", "width", "height", "tags"}
_TAG_KEY = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
LIMITATIONS = [
    "Clips are stored outside Git; this manifest holds relative names and hashes only.",
    "total_frames and fps are OpenCV container values; the labelling tool counts decoded frames.",
    "Tags are entered by hand and are not verified.",
]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_relative_name(name: Any) -> str:
    _require(isinstance(name, str) and name != "", "file must be a non-empty string")
    _require("\\" not in name and ":" not in name, "file must use '/' separators and no drive letter")
    _require(not PurePosixPath(name).is_absolute(), "file must be relative to the clips folder")
    _require(
        all(part not in ("", ".", "..") for part in name.split("/")),
        "file must not contain empty, '.' or '..' parts",
    )
    return name


def validate_entry(entry: Any) -> dict:
    _require(isinstance(entry, dict), "manifest entry must be an object")
    _require(set(entry) == _ENTRY_KEYS, f"manifest entry keys must be exactly {sorted(_ENTRY_KEYS)}")
    validate_clip_id(entry["clip_id"])
    validate_relative_name(entry["file"])
    _require(
        isinstance(entry["sha256"], str) and _SHA256.match(entry["sha256"]) is not None,
        "sha256 must be 64 lowercase hex characters",
    )
    for key in ("size_bytes", "total_frames", "width", "height"):
        _require(type(entry[key]) is int and entry[key] > 0, f"{key} must be a positive integer")
    _require(
        type(entry["fps"]) in (int, float) and entry["fps"] == entry["fps"] and 0 < entry["fps"] < 1000,
        "fps must be a finite positive number",
    )
    tags = entry["tags"]
    _require(isinstance(tags, dict), "tags must be an object")
    for key, value in tags.items():
        _require(_TAG_KEY.match(key) is not None, f"tag name {key!r} must be lowercase snake_case")
        _require(isinstance(value, str) and value.strip() != "", f"tag {key!r} must be a non-empty string")
    return entry


def validate_manifest(manifest: Any) -> dict:
    _require(isinstance(manifest, dict), "manifest must be an object")
    _require(set(manifest) == {"schema_version", "clips", "limitations"}, "manifest has unexpected keys")
    _require(manifest["schema_version"] == SCHEMA_VERSION, f"schema_version must be '{SCHEMA_VERSION}'")
    _require(isinstance(manifest["limitations"], list), "limitations must be a list")
    clips = manifest["clips"]
    _require(isinstance(clips, list), "clips must be a list")
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for entry in clips:
        validate_entry(entry)
        _require(entry["clip_id"] not in seen_ids, f"duplicate clip_id {entry['clip_id']!r}")
        _require(entry["sha256"] not in seen_hashes, f"clip {entry['clip_id']!r} duplicates another clip's file")
        seen_ids.add(entry["clip_id"])
        seen_hashes.add(entry["sha256"])
    return manifest


def empty_manifest() -> dict:
    return {"schema_version": SCHEMA_VERSION, "clips": [], "limitations": list(LIMITATIONS)}


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict:
    path = Path(path)
    if not path.exists():
        return empty_manifest()
    return validate_manifest(load_json_document(path))


def find_entry(manifest: dict, clip_id: str) -> dict | None:
    for entry in manifest["clips"]:
        if entry["clip_id"] == clip_id:
            return entry
    return None


def probe_video(path: Path) -> dict:
    """Return OpenCV container facts for a clip (no frames are decoded)."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video {path}")
        facts = {
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "total_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()
    return facts


def parse_tags(pairs: list[str]) -> dict:
    tags: dict[str, str] = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        _require(separator == "=", f"tag {pair!r} must look like name=value")
        _require(key not in tags, f"duplicate tag {key!r}")
        tags[key] = value
    return tags


def build_entry(clips_dir: Path, relative_name: str, clip_id: str, tags: dict, probe=None) -> dict:
    validate_relative_name(relative_name)
    probe = probe or probe_video
    path = Path(clips_dir) / relative_name
    _require(path.is_file(), f"clip not found: {path}")
    entry = {
        "clip_id": clip_id,
        "file": relative_name,
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        **probe(path),
        "tags": tags,
    }
    return validate_entry(entry)


def add_clip(manifest: dict, entry: dict) -> dict:
    """Return a new manifest with ``entry`` appended; refuses duplicates."""
    updated = {**manifest, "clips": [*manifest["clips"], entry]}
    return validate_manifest(updated)


def check_clips(manifest: dict, clips_dir: Path) -> list[str]:
    """Return a list of problems (missing files or hash mismatches)."""
    problems = []
    for entry in manifest["clips"]:
        path = Path(clips_dir) / entry["file"]
        if not path.is_file():
            problems.append(f"{entry['clip_id']}: missing {path}")
        elif sha256_file(path) != entry["sha256"]:
            problems.append(f"{entry['clip_id']}: sha256 mismatch for {path}")
    return problems


def resolve_clips_dir(value: str | None) -> Path:
    raw = value or os.environ.get(CLIPS_DIR_ENV)
    if not raw:
        raise ValueError(f"pass --clips-dir or set {CLIPS_DIR_ENV}")
    path = Path(raw)
    _require(path.is_dir(), f"clips folder not found: {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Maintain the M1 evaluation clip manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--clips-dir", default=None, help=f"clips folder (default ${CLIPS_DIR_ENV})")
    # Also accept --clips-dir after the subcommand; SUPPRESS keeps an earlier value.
    clips_dir_option = argparse.ArgumentParser(add_help=False)
    clips_dir_option.add_argument("--clips-dir", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", parents=[clips_dir_option], help="hash a clip and add it to the manifest")
    add.add_argument("file", help="clip path relative to the clips folder, with '/' separators")
    add.add_argument("--clip-id", default=None, help="defaults to the file name without extension")
    add.add_argument("--tag", action="append", default=[], help="name=value, repeatable")
    commands.add_parser("check", parents=[clips_dir_option], help="verify every clip exists and matches its hash")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        clips_dir = resolve_clips_dir(args.clips_dir)
        manifest = load_manifest(args.manifest)
        if args.command == "add":
            clip_id = args.clip_id or PurePosixPath(args.file).stem
            entry = build_entry(clips_dir, args.file, clip_id, parse_tags(args.tag))
            write_json_atomic(args.manifest, add_clip(manifest, entry), overwrite=True)
            logger.info("added %s (%s, %d frames)", clip_id, entry["sha256"][:12], entry["total_frames"])
            return 0
        problems = check_clips(manifest, clips_dir)
    except (OSError, ValueError) as error:
        logger.error("error: %s", error)
        return 1
    for problem in problems:
        logger.error(problem)
    logger.info("%d clips, %d problems", len(manifest["clips"]), len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
