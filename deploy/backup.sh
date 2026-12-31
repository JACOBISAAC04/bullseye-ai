#!/bin/bash
# Back up the Bullseye data volume (SQLite databases, uploads, results) to
# BACKUP_DIR/bullseye-data-<UTC date-time>.tgz. The backend is stopped
# for the copy so the databases are consistent, and is always started again,
# even if the copy fails. Refuses to overwrite an existing archive, and to run
# while any job (analysis, 9:16 export or coach comparison) is queued or running
# or when the job database cannot be read. WAIT_SECONDS=600 waits up to that
# long for the jobs to finish before refusing (default 0: refuse at once).
# Settings, all required: copy deploy/deploy.env.example, fill it in, and load it
# with: set -a; . /path/to/deploy.env; set +a
set -u
APP_USER="${APP_USER:?set APP_USER}"
APP_DIR="${APP_DIR:?set APP_DIR}"
BACKUP_DIR="${BACKUP_DIR:?set BACKUP_DIR}"
VOLUME="${VOLUME:?set VOLUME}"
OUT="bullseye-data-$(date -u +%Y-%m-%d_%H%M).tgz"
cd "$APP_DIR" || { echo "missing $APP_DIR"; exit 1; }

if [ -e "${BACKUP_DIR}/${OUT}" ]; then echo "REFUSED: ${OUT} exists"; exit 1; fi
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

require_idle
docker compose stop backend
trap 'docker compose start backend' EXIT
docker run --rm -v "${VOLUME}:/data:ro" -v "${BACKUP_DIR}:/backup" busybox \
  tar czf "/backup/${OUT}" -C /data .
rc=$?
chown "${APP_USER}:${APP_USER}" "${BACKUP_DIR}/${OUT}" 2>/dev/null
chmod 600 "${BACKUP_DIR}/${OUT}" 2>/dev/null
echo "tar exit: ${rc}"
echo "archive:  ${BACKUP_DIR}/${OUT}  $(stat -c %s "${BACKUP_DIR}/${OUT}" 2>/dev/null) bytes"
echo "sha256:   $(sha256sum "${BACKUP_DIR}/${OUT}" 2>/dev/null | cut -d' ' -f1)"
exit $rc
