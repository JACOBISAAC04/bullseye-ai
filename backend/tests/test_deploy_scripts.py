"""deploy/backup.sh and deploy/redeploy.sh carry the same job check."""

from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"
START, END = "# --- job check:", "# --- end of job check ---"


@pytest.mark.skipif(not DEPLOY.is_dir(), reason="deploy scripts are not part of this copy")
def test_both_scripts_check_for_jobs_first():
    texts = {name: (DEPLOY / name).read_bytes().decode() for name in ("backup.sh", "redeploy.sh")}
    blocks = set()
    for text in texts.values():
        assert "\r" not in text                       # bash fails on CRLF
        blocks.add(text[text.index(START):text.index(END)])
    assert len(blocks) == 1
    backup, redeploy = (text[text.index(END):] for text in texts.values())
    assert backup.index("\nrequire_idle\n") < backup.index("docker compose stop")
    assert redeploy.index("\nrequire_idle\n") < redeploy.index("git fetch")
    assert redeploy.index("docker compose build") < redeploy.index("( require_idle )") < redeploy.index("docker compose up")
