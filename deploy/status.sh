#!/bin/bash
# Read-only status of a Bullseye deployment. Runs as root or as
# APP_USER. Prints a short summary only: no secrets, no database contents.
# Settings, all required: copy deploy/deploy.env.example, fill it in, and load it
# with: set -a; . /path/to/deploy.env; set +a
set -u
APP_USER="${APP_USER:?set APP_USER}"
APP_DIR="${APP_DIR:?set APP_DIR}"
BACKUP_DIR="${BACKUP_DIR:?set BACKUP_DIR}"
cd "$APP_DIR" || { echo "missing $APP_DIR"; exit 1; }
as_app() { if [ "$(id -un)" = "$APP_USER" ]; then "$@"; else sudo -u "$APP_USER" -H "$@"; fi; }

echo "commit:   $(as_app git -C "$APP_DIR" log --oneline -1)"
echo "dirty:    $(as_app git -C "$APP_DIR" status --short | wc -l) file(s)"
docker compose ps --format '{{.Service}}: {{.State}} ({{.Status}})'
df -h / | awk 'NR==2 {print "disk:     " $4 " free of " $2}'
free -m | awk 'NR==2 {print "memory:   " $7 " MB available of " $2}'
echo "backups:"
ls -l "$BACKUP_DIR"/bullseye-data-*.tgz 2>/dev/null | awk '{print "  " $9 "  " $5 " bytes"}'
echo "backend errors in the last hour: $(docker compose logs --since 1h backend 2>&1 | grep -ciE 'traceback|error')"
