"""Fake-only subprocess probe. No production inference imports."""

import json
import subprocess
import sys
from pathlib import Path
from uuid import UUID


def canonical_job_id(value):
    if not isinstance(value, str):
        raise ValueError("Invalid job ID")
    try:
        parsed = UUID(value)
    except (ValueError, AttributeError) as exc:
        raise ValueError("Invalid job ID") from exc
    if parsed.version != 4 or str(parsed) != value:
        raise ValueError("Expected canonical UUIDv4")
    return value


def run_fake_subprocess(output_root, job_id, *, python=None):
    """Execute fake analysis in a separate Python interpreter."""
    job_id = canonical_job_id(job_id)
    root = Path(output_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Output root must be a directory")
    if (root / job_id).exists() or (root / job_id).is_symlink():
        raise FileExistsError("Existing output is protected")

    interpreter = str(python or sys.executable)
    command = [
        interpreter, "-m",
        "app.analysis.isolated_subprocess_probe",
        "--fake-child", str(root), job_id,
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return json.loads(completed.stdout)


def fake_child(output_root, job_id):
    """Create fake output only under the caller-supplied root."""
    job_id = canonical_job_id(job_id)
    root = Path(output_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Output root must exist")

    # Exclusive creation: never reuse an existing job directory.
    output = root / job_id
    output.mkdir(exist_ok=False)

    result = {
        "job_id": job_id,
        "mode": "fake_subprocess_only",
        "shot_count": 0,
    }
    (output / "probe.json").write_text(
        json.dumps(result),
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--fake-child":
        raise SystemExit("Fake-child mode only")
    print(json.dumps(fake_child(sys.argv[2], sys.argv[3])))