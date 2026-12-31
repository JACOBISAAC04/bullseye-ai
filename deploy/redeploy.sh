#!/bin/bash
# Update a Bullseye deployment to the latest commit of the checked-out branch
# and rebuild. Git runs as APP_USER; docker runs as the calling user.
# Fast-forward only: a diverged or dirty checkout is refused rather than merged
# or reset. Refuses while any job (analysis, 9:16 export or coach comparison) is queued or running, or when the job database cannot be
# read: checked at the start and again after the build, just before the
# containers are replaced. WAIT_SECONDS=600 waits up to that long, each time,
# before refusing (default 0: refuse at once).
# Settings, all required: copy deploy/deploy.env.example, fill it in, and load it
# with: set -a; . /path/to/deploy.env; set +a
set -u
APP_USER="${APP_USER:?set APP_USER}"
APP_DIR="${APP_DIR:?set APP_DIR}"
EXPECT="${1:-}"   # optional: commit the result must be at (short or full hash)
cd "$APP_DIR" || { echo "missing $APP_DIR"; exit 1; }
as_app() { if [ "$(id -un)" = "$APP_USER" ]; then "$@"; else sudo -u "$APP_USER" -H "$@"; fi; }

# --- job check: keep identical in backup.sh and redeploy.sh ---
# (each script stands alone, so it can be sent to a server as one file)
# Every "*_jobs" table counts, so a new kind of job is covered automatically.
# A stopped backend runs no jobs, so it can still be backed up or repaired.
count_jobs() {
  local up
  up=$(docker compose ps -q --status running backend) || return 1
  if [ -z "$up" ]; then echo "0 backend not running"; return 0; fi
  docker compose exec -T backend python - <<'PY'
import sqlite3
db = sqlite3.connect("file:data/analysis_jobs.sqlite3?mode=ro", uri=True, timeout=30)
tables = [t for (t,) in db.execute(
    "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE '%!_jobs' ESCAPE '!' ORDER BY name")]
if "analysis_jobs" not in tables:
    raise SystemExit("no analysis_jobs table")
counts = {t: db.execute(
    f"SELECT COUNT(*) FROM {t} WHERE state IN ('queued', 'running')").fetchone()[0] for t in tables}
print(sum(counts.values()), " ".join(f"{t}={n}" for t, n in counts.items()))
PY
}

WAIT_SECONDS="${WAIT_SECONDS:-0}"
case "$WAIT_SECONDS" in ''|*[!0-9]*) echo "REFUSED: WAIT_SECONDS must be a whole number"; exit 1;; esac
require_idle() {
  local jobs deadline
  deadline=$(( $(date +%s) + WAIT_SECONDS ))
  while true; do
    if ! jobs=$(count_jobs); then echo "REFUSED: cannot read the job database"; exit 1; fi
    case "${jobs%% *}" in
      0) break ;;
      ''|*[!0-9]*) echo "REFUSED: cannot read the job database"; exit 1 ;;
    esac
    if [ "$(date +%s)" -ge "$deadline" ]; then
      echo "REFUSED: ${jobs%% *} job(s) queued or running (${jobs#* })"; exit 1
    fi
    sleep 5
  done
}
# --- end of job check ---

if [ -n "$(as_app git status --short --untracked-files=no)" ]; then
  echo "REFUSED: tracked files changed on the server"; as_app git status --short --untracked-files=no; exit 1
fi
require_idle
echo "before:   $(as_app git log --oneline -1)"
as_app git fetch --quiet || { echo "REFUSED: git fetch failed"; exit 1; }
target=$(as_app git rev-parse '@{u}')
if [ -n "$EXPECT" ] && [ "${target#"$EXPECT"}" = "$target" ]; then
  echo "REFUSED: upstream is ${target}, expected ${EXPECT}; nothing changed"; exit 1
fi
as_app git merge --ff-only --quiet '@{u}' || { echo "REFUSED: not a fast-forward; nothing changed"; exit 1; }
as_app git lfs pull || { echo "git lfs pull failed"; exit 1; }
echo "after:    $(as_app git log --oneline -1)"
docker compose build --quiet 2>&1 | tail -5
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "BUILD FAILED: the running site was not touched"; exit 1; fi
# Someone may have started a job during the build.
( require_idle ) || { echo "The new images are built but not started: run this script again later."; exit 1; }
docker compose up -d 2>&1 | grep -E 'Recreated|Started|Running|Error|error' | tail -8
sleep 10
docker compose ps --format '{{.Service}}: {{.State}} ({{.Status}})'
docker compose logs --since 1m backend 2>&1 | grep -E 'startup complete|Traceback|Error' | tail -3
