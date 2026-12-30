import json
import sys
from uuid import uuid4

import pytest

from app.analysis.isolated_subprocess_probe import (
    canonical_job_id,
    fake_child,
    run_fake_subprocess,
)


def test_canonical_uuid():
    value = str(uuid4())
    assert canonical_job_id(value) == value


@pytest.mark.parametrize(
    "value",
    ["invalid", "../escape", str(uuid4()).upper(), None],
)
def test_invalid_uuid(value):
    with pytest.raises(ValueError):
        canonical_job_id(value)


def test_real_subprocess_creates_isolated_fake_output(tmp_path):
    job = str(uuid4())
    result = run_fake_subprocess(tmp_path, job, python=sys.executable)
    assert result["job_id"] == job
    assert result["mode"] == "fake_subprocess_only"
    saved = json.loads(
        (tmp_path / job / "probe.json").read_text(encoding="utf-8")
    )
    assert saved == result


def test_existing_output_protected(tmp_path):
    job = str(uuid4())
    directory = tmp_path / job
    directory.mkdir()
    marker = directory / "keep.txt"
    marker.write_text("unchanged", encoding="utf-8")

    with pytest.raises(FileExistsError):
        run_fake_subprocess(tmp_path, job)

    assert marker.read_text(encoding="utf-8") == "unchanged"


def test_second_child_cannot_reuse_job(tmp_path):
    job = str(uuid4())
    fake_child(tmp_path, job)
    with pytest.raises(FileExistsError):
        fake_child(tmp_path, job)


def test_missing_root_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_fake_subprocess(tmp_path / "missing", str(uuid4()))


def test_fake_child_does_not_touch_other_jobs(tmp_path):
    old_job = str(uuid4())
    old_dir = tmp_path / old_job
    old_dir.mkdir()
    marker = old_dir / "keep.txt"
    marker.write_text("protected", encoding="utf-8")

    fake_child(tmp_path, str(uuid4()))
    assert marker.read_text(encoding="utf-8") == "protected"