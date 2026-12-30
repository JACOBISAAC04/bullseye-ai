"""Ground-truth shot label format for the M1 evaluation set.

One JSON file per clip, stored at ``eval/labels/<clip_id>.shots.json``
(relative to ``backend/``). The clips themselves live outside the repository;
``eval/manifest.json`` records their relative names and SHA-256 hashes.

Frame numbers are 1-based and inclusive, matching the pipeline's shot dicts.

Document shape (schema 1.0)::

    {
      "schema_version": "1.0",
      "clip_id": "video3",
      "source_sha256": "<64 hex>",
      "fps": 24.0,
      "total_frames": 502,
      "frame_numbering": "1_based_inclusive",
      "labeller": "owner",
      "labelled_at_utc": "2026-11-22T10:00:00+00:00",
      "shots": [
        {"shot_number": 1, "start_frame": 40, "set_frame": 61,
         "release_frame": 66, "end_frame": 95, "outcome": "made",
         "arm": "right", "rim_visible": true, "notes": ""}
      ],
      "limitations": ["..."]
    }

``set_frame`` may be ``null`` when the set point cannot be seen. ``outcome``
must be ``unknown`` unless ``rim_visible`` is true.

Schema 1.1 adds an optional per-shot ``follow_through_frame`` (absent or
``null`` when not labelled; otherwise after ``release_frame``). Schema 1.0 files, which do not
have the key, remain valid.

Run from ``backend/`` to validate files::

    python -m tools.shot_labels eval/labels/video3.shots.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.1"
SUPPORTED_SCHEMA_VERSIONS = ("1.0", "1.1")
FRAME_NUMBERING = "1_based_inclusive"
OUTCOMES = ("made", "missed", "unknown")
ARMS = ("left", "right")
DEFAULT_LABELS_DIR = Path("eval/labels")
LABEL_SUFFIX = ".shots.json"
DEFAULT_LIMITATIONS = (
    "Labels are one person's judgement from 2D video; frame marks can be off by a frame or two.",
    "The set point is subjective; set_frame is null where it could not be judged.",
    "Outcome is labelled only when the rim is visible; otherwise it is 'unknown'.",
)

_DOCUMENT_KEYS = {
    "schema_version",
    "clip_id",
    "source_sha256",
    "fps",
    "total_frames",
    "frame_numbering",
    "labeller",
    "labelled_at_utc",
    "shots",
    "limitations",
}
_SHOT_KEYS = {
    "shot_number",
    "start_frame",
    "set_frame",
    "release_frame",
    "end_frame",
    "outcome",
    "arm",
    "rim_visible",
    "notes",
}
_SHOT_KEYS_BY_VERSION = {
    "1.0": _SHOT_KEYS,
    "1.1": _SHOT_KEYS | {"follow_through_frame"},
}
_CLIP_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_clip_id(clip_id: Any) -> str:
    _require(
        isinstance(clip_id, str) and _CLIP_ID.match(clip_id) is not None,
        "clip_id must be 1-64 characters of letters, digits, '_', '-' or '.'",
    )
    return clip_id


def validate_shot(shot: Any, total_frames: int, schema_version: str = SCHEMA_VERSION) -> dict:
    """Validate one labelled shot and return it unchanged."""
    _require(isinstance(shot, dict), "shot must be an object")
    allowed = _SHOT_KEYS_BY_VERSION[schema_version]
    _require(
        _SHOT_KEYS <= set(shot) <= allowed,
        f"shot keys must be {sorted(_SHOT_KEYS)}" + (" plus optional follow_through_frame" if allowed != _SHOT_KEYS else ""),
    )
    _require(
        _is_int(shot["shot_number"]) and shot["shot_number"] >= 1,
        "shot_number must be a positive integer",
    )
    number = shot["shot_number"]
    for name in ("start_frame", "release_frame", "end_frame"):
        value = shot[name]
        _require(_is_int(value), f"shot {number}: {name} must be an integer")
        _require(
            1 <= value <= total_frames,
            f"shot {number}: {name} must be between 1 and {total_frames}",
        )
    set_frame = shot["set_frame"]
    if set_frame is not None:
        _require(_is_int(set_frame), f"shot {number}: set_frame must be an integer or null")
        _require(
            shot["start_frame"] <= set_frame <= shot["release_frame"],
            f"shot {number}: set_frame must lie between start_frame and release_frame",
        )
    _require(
        shot["start_frame"] <= shot["release_frame"] <= shot["end_frame"],
        f"shot {number}: frames must satisfy start <= release <= end",
    )
    _require(
        shot["start_frame"] < shot["end_frame"],
        f"shot {number}: start_frame must be before end_frame",
    )
    _require(shot["outcome"] in OUTCOMES, f"shot {number}: outcome must be one of {OUTCOMES}")
    _require(shot["arm"] in ARMS, f"shot {number}: arm must be one of {ARMS}")
    _require(type(shot["rim_visible"]) is bool, f"shot {number}: rim_visible must be true or false")
    _require(
        shot["rim_visible"] or shot["outcome"] == "unknown",
        f"shot {number}: outcome must be 'unknown' when the rim is not visible",
    )
    _require(isinstance(shot["notes"], str), f"shot {number}: notes must be a string")
    follow = shot.get("follow_through_frame")
    if follow is not None:
        _require(_is_int(follow), f"shot {number}: follow_through_frame must be an integer or null")
        _require(
            shot["release_frame"] < follow <= total_frames,
            f"shot {number}: follow_through_frame must be after release_frame and within the clip",
        )
    return shot


def validate_label_document(document: Any) -> dict:
    """Validate a whole label document and return it unchanged.

    Raises ``ValueError`` with a short message on the first problem found.
    """
    _require(isinstance(document, dict), "label document must be an object")
    _require(
        set(document) == _DOCUMENT_KEYS,
        f"label document keys must be exactly {sorted(_DOCUMENT_KEYS)}",
    )
    _require(
        document["schema_version"] in SUPPORTED_SCHEMA_VERSIONS,
        f"schema_version must be one of {SUPPORTED_SCHEMA_VERSIONS}",
    )
    validate_clip_id(document["clip_id"])
    _require(
        isinstance(document["source_sha256"], str) and _SHA256.match(document["source_sha256"]) is not None,
        "source_sha256 must be 64 lowercase hex characters",
    )
    _require(
        _is_finite_number(document["fps"]) and document["fps"] > 0,
        "fps must be a finite positive number",
    )
    _require(
        _is_int(document["total_frames"]) and document["total_frames"] > 0,
        "total_frames must be a positive integer",
    )
    _require(document["frame_numbering"] == FRAME_NUMBERING, f"frame_numbering must be '{FRAME_NUMBERING}'")
    _require(
        isinstance(document["labeller"], str) and document["labeller"].strip() != "",
        "labeller must be a non-empty string",
    )
    _require(isinstance(document["labelled_at_utc"], str), "labelled_at_utc must be a string")
    try:
        datetime.fromisoformat(document["labelled_at_utc"])
    except ValueError:
        raise ValueError("labelled_at_utc must be an ISO 8601 timestamp") from None
    _require(isinstance(document["limitations"], list), "limitations must be a list")
    _require(
        all(isinstance(item, str) for item in document["limitations"]),
        "limitations must contain only strings",
    )
    shots = document["shots"]
    _require(isinstance(shots, list), "shots must be a list")
    total_frames = document["total_frames"]
    for shot in shots:
        validate_shot(shot, total_frames, document["schema_version"])
    numbers = [shot["shot_number"] for shot in shots]
    _require(numbers == list(range(1, len(shots) + 1)), "shot_number values must be 1, 2, 3, ... in order")
    for previous, current in zip(shots, shots[1:]):
        _require(
            previous["end_frame"] < current["start_frame"],
            f"shots {previous['shot_number']} and {current['shot_number']} overlap or are out of order",
        )
    return document


def upgrade_to_current(document: dict) -> dict:
    """Return a copy of a valid document in the current schema (adds null follow-through)."""
    validate_label_document(document)
    upgraded = {**document, "schema_version": SCHEMA_VERSION,
                "shots": [{**shot, "follow_through_frame": shot.get("follow_through_frame")} for shot in document["shots"]]}
    return validate_label_document(upgraded)


def new_label_document(
    clip_id: str,
    source_sha256: str,
    fps: float,
    total_frames: int,
    labeller: str,
) -> dict:
    """Return an empty, valid label document."""
    document = {
        "schema_version": SCHEMA_VERSION,
        "clip_id": clip_id,
        "source_sha256": source_sha256,
        "fps": float(fps),
        "total_frames": total_frames,
        "frame_numbering": FRAME_NUMBERING,
        "labeller": labeller,
        "labelled_at_utc": utc_now(),
        "shots": [],
        "limitations": list(DEFAULT_LIMITATIONS),
    }
    return validate_label_document(document)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def label_path(clip_id: str, labels_dir: Path = DEFAULT_LABELS_DIR) -> Path:
    return Path(labels_dir) / f"{validate_clip_id(clip_id)}{LABEL_SUFFIX}"


def _reject_constant(name: str) -> None:
    raise ValueError(f"invalid JSON number {name}")


def load_json_document(path: Path) -> Any:
    """Read JSON, rejecting NaN and Infinity."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle, parse_constant=_reject_constant)


def load_label_document(path: Path) -> dict:
    return validate_label_document(load_json_document(path))


def write_json_atomic(path: Path, data: Any, *, overwrite: bool) -> Path:
    """Write JSON through a temporary file in the same folder.

    With ``overwrite=False`` an existing file is never replaced: the file is
    published with a hard link, which fails if the destination exists.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
            temporary.unlink()
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path


def save_label_document(path: Path, document: dict, *, overwrite: bool) -> Path:
    validate_label_document(document)
    return write_json_atomic(path, document, overwrite=overwrite)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate M1 shot label files.")
    parser.add_argument("paths", nargs="+", type=Path, help="label files to validate")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failures = 0
    for path in args.paths:
        try:
            document = load_label_document(path)
        except (OSError, ValueError) as error:
            failures += 1
            logger.error("%s: INVALID: %s", path, error)
        else:
            logger.info("%s: OK (%d shots)", path, len(document["shots"]))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
