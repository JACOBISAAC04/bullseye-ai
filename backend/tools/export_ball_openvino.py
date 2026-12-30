"""Regenerate the OpenVINO ball-detector export from the LFS ``ball.pt``.

The API's default ball runtime (``openvino_gpu``) loads
``app/models/ball_detector/ball_openvino_model``. That folder is generated,
gitignored, and reproducible: exporting ``ball.pt`` with these settings gives
byte-identical ``ball.xml``/``ball.bin`` to the export used in production.

Run from ``backend/``::

    python -m tools.export_ball_openvino

The export is built in a temporary folder and published with one rename. An
existing export is never overwritten; move it aside first.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = Path("app/models/ball_detector/ball.pt")
DEFAULT_OUTPUT = Path("app/models/ball_detector/ball_openvino_model")
# Must match the production export (see metadata.yaml "args").
EXPORT_SETTINGS = {
    "format": "openvino",
    "dynamic": True,
    "imgsz": 640,
    "nms": False,
    "batch": 1,
}
REQUIRED_FILES = ("ball.xml", "ball.bin", "metadata.yaml")


def export_ball_openvino(weights: Path, output: Path) -> Path:
    """Export ``weights`` to ``output`` atomically; refuse to overwrite."""
    weights = Path(weights)
    output = Path(output)
    if not weights.is_file():
        raise ValueError("Weights file not found")
    if weights.stat().st_size < 1_000_000:
        raise ValueError("Weights look like a Git LFS pointer; run git lfs pull")
    if output.name != "ball_openvino_model":
        raise ValueError("Output folder must be named ball_openvino_model")
    if output.exists():
        raise FileExistsError("Export already exists; move it aside first")
    output.parent.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".ball_export_"
    ) as temporary:
        staged_weights = Path(temporary) / "ball.pt"
        shutil.copy2(weights, staged_weights)
        exported = Path(YOLO(str(staged_weights)).export(**EXPORT_SETTINGS))
        missing = [n for n in REQUIRED_FILES if not (exported / n).is_file()]
        if missing:
            raise RuntimeError("Export incomplete: missing " + ", ".join(missing))
        exported.rename(output)
    logger.info("OpenVINO ball export written to %s", output)
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        export_ball_openvino(args.weights, args.output)
    except (ValueError, FileExistsError, RuntimeError) as error:
        logger.error("Export failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
