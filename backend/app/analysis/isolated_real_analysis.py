"""Opt-in isolated real-analysis subprocess runner.

Not registered in production API. Real inference requires an
explicit call. Existing analyzed jobs must never be overwritten.
"""

import json
import subprocess
import sys
from pathlib import Path

from app.analysis.isolated_subprocess_probe import canonical_job_id
from app.analysis.worker_adapter import validate_worker_inputs
from app.analysis.video_output_guard import exclusive_video_output


def validate_isolated_root(output_root):
    root = Path(output_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Output root must be a directory")

    production = (Path.cwd() / "data" / "analyzed").resolve()
    if root == production or production in root.parents:
        raise ValueError("Production output root is forbidden")
    if root in production.parents:
        raise ValueError("Output root cannot contain production data")
    return root


def invoke_isolated_analysis(
    video_path, job_id, output_root, *, python=None, timeout=1800
):
    path, normalized = validate_worker_inputs(video_path, job_id)
    if normalized != job_id:
        raise ValueError("Noncanonical job ID")

    root = validate_isolated_root(output_root)
    if (
        not isinstance(timeout, (int, float))
        or isinstance(timeout, bool)
        or not 0 < timeout <= 3600
    ):
        raise ValueError("Invalid timeout")

    with exclusive_video_output(root, job_id) as output:
        if output.exists() or output.is_symlink():
            raise FileExistsError("Existing output protected")

        command = [
            str(python or sys.executable),
            "-m", "app.analysis.isolated_real_analysis",
            "--real-child", str(path.resolve(strict=True)),
            job_id, str(root),
        ]
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        manifest_path = output / "isolated_runner_result.json"
        if not manifest_path.is_file():
            raise RuntimeError("Missing child result manifest")

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        if (
            not isinstance(manifest, dict)
            or manifest.get("job_id") != job_id
            or manifest.get("completed") is not True
        ):
            raise ValueError("Invalid result manifest")
        return manifest


def real_child(
    video_path, job_id, output_root, *, analysis_function=None
):
    job_id = canonical_job_id(job_id)
    path, normalized = validate_worker_inputs(video_path, job_id)
    if normalized != job_id:
        raise ValueError("Noncanonical job ID")

    root = validate_isolated_root(output_root)
    output = root / job_id
    if output.exists() or output.is_symlink():
        raise FileExistsError("Existing output protected")

    from app.api import video as video_api

    original = video_api.ANALYZED_DIR
    try:
        video_api.ANALYZED_DIR = root
        selected = (
            analysis_function
            if analysis_function is not None
            else video_api.run_full_analysis
        )
        result = selected(path.resolve(strict=True), job_id)
    finally:
        video_api.ANALYZED_DIR = original

    if not isinstance(result, dict):
        raise ValueError("Invalid analysis result")
    if not output.is_dir():
        raise RuntimeError("Analysis did not create output directory")

    manifest = {
        "job_id": job_id,
        "mode": "isolated_real_analysis",
        "completed": True,
    }
    (output / "isolated_runner_result.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--real-child":
        raise SystemExit("Explicit child invocation required")
    real_child(sys.argv[2], sys.argv[3], sys.argv[4])