#!/usr/bin/env bash
#
# Runs ON THE SERVER (started by scripts/deploy.sh, never by hand).
#
#   remote_deploy.sh check   read-only report; changes nothing
#   remote_deploy.sh deploy  back up -> build -> test the new images -> switch
#                            -> verify; any failure restores the previous version
#
# The output can end up in a public Actions log: never print environment values,
# compose contents or addresses here.
set -uo pipefail
# A dropped SSH connection must not stop a switch or a rollback half way.
trap '' HUP PIPE

MODE="${1:?check or deploy}"
: "${APP:?}"
PAYLOAD_DIR="${PAYLOAD_DIR:-/tmp/vv_deploy}"
BACKUP_ROOT="${BACKUP_ROOT:-$HOME/visivital-backups}"
MIN_FREE_GB="${MIN_FREE_GB:-6}"

say() { echo ">> $*"; }
die() { echo "!! $*"; exit 1; }

cd "$APP" 2>/dev/null || die "app directory not found"
[ -f docker-compose.yml ] || die "docker-compose.yml not found in the app directory"
docker compose version >/dev/null 2>&1 || die "docker compose is not usable by this user"

free_gb() { df -Pk "$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /)" 2>/dev/null | awk 'NR==2 {print int($4/1048576)}'; }
container() { docker compose ps -q "$1" 2>/dev/null | head -1; }
uses_research_model() {
  docker compose exec -T backend python -c 'import sys; from config import Config as C; sys.exit(0 if C.RESEARCH_BP_MODEL_PATH else 1)' </dev/null >/dev/null 2>&1
}

# The running version answers, accepts the configured API key and serves the page.
verify() {
  docker compose exec -T backend python - <<'PY' >/dev/null 2>&1 || return 1
import json, sys, urllib.request
sys.path.insert(0, "/app")
try:
    from config import Config
    key, port = Config.API_KEY, Config.FLASK_PORT
except ImportError:
    key, port = "your-frontend-api-key", 5000
base = "http://127.0.0.1:%s/api" % port
assert json.load(urllib.request.urlopen(base + "/health", timeout=10))["status"] == "ok"
req = urllib.request.Request(base + "/measurement/start", data=b"{}", method="POST",
                             headers={"Content-Type": "application/json", "X-API-Key": key})
assert json.load(urllib.request.urlopen(req, timeout=10))["success"] is True
PY
  docker compose exec -T frontend wget -qO- http://127.0.0.1/ </dev/null 2>/dev/null | grep -q 'id="root"'
}
wait_verify() {
  for _ in $(seq 1 "${1:-24}"); do verify && return 0; sleep 5; done
  return 1
}

report() {
  say "cpu $(uname -m), cores $(nproc), memory $(free -m | awk '/^Mem:/ {print $2" MB, available "$7" MB"}')"
  say "free disk for docker: $(free_gb) GB (needs $MIN_FREE_GB)"
  say "services: $(docker compose config --services 2>/dev/null | sort | tr '\n' ' ')"
  for s in backend frontend; do
    c="$(container $s)"
    if [ -n "$c" ]; then say "$s: $(docker inspect -f '{{.State.Status}}, started {{.State.StartedAt}}' "$c")"; else say "$s: not running"; fi
    say "$s Dockerfile: $(grep -iE '^FROM' $s/Dockerfile 2>/dev/null | tr '\n' ';')"
  done
  say "backend python: $(docker compose exec -T backend python -V </dev/null 2>/dev/null || echo unknown)"
  uses_research_model && say "research BP model: configured" || say "research BP model: not configured"
  verify && say "current version answers: yes" || say "current version answers: no"
}

preconditions() {
  [ "$(free_gb)" -ge "$MIN_FREE_GB" ] || { echo "!! not enough free disk"; return 1; }
  [ -n "$(container backend)" ] && [ -n "$(container frontend)" ] || { echo "!! backend/frontend are not running; nothing to fall back to"; return 1; }
  [ -f frontend/nginx.conf ] || { echo "!! frontend/nginx.conf missing"; return 1; }
  uses_research_model && { echo "!! a research BP model is configured; the new image has no TensorFlow"; return 1; }
  return 0
}

if [ "$MODE" = check ]; then
  report
  if preconditions; then say "ready to deploy"; else say "NOT ready"; exit 1; fi
  exit 0
fi
[ "$MODE" = deploy ] || die "unknown mode"

report
preconditions || die "stopped before changing anything"
[ -d "$PAYLOAD_DIR/new/backend" ] && [ -d "$PAYLOAD_DIR/new/frontend" ] || die "payload missing"

# ── back up files, database and images ───────────────────────────────────────
TS="$(date +%Y%m%d_%H%M%S)"
BACKUP="$BACKUP_ROOT/$TS"
mkdir -p "$BACKUP" && chmod 700 "$BACKUP_ROOT" "$BACKUP" || die "cannot create the backup directory"
tar --exclude=frontend/node_modules --exclude=frontend/build -czf "$BACKUP/app.tgz" frontend backend docker-compose.yml || die "backup failed"
if [ -d data ]; then
  # Written by the container (root), so copy it from inside.
  docker compose exec -T backend sh -c 'cd "$(dirname "${DATABASE_PATH:-/app/data/x}")" && tar -czf - .' </dev/null > "$BACKUP/data.tgz" || die "database backup failed"
fi
IMG_B="$(docker inspect -f '{{.Config.Image}}' "$(container backend)")"
IMG_F="$(docker inspect -f '{{.Config.Image}}' "$(container frontend)")"
docker tag "$(docker inspect -f '{{.Image}}' "$(container backend)")" "visivital-rollback-backend:$TS" || die "cannot keep the old backend image"
docker tag "$(docker inspect -f '{{.Image}}' "$(container frontend)")" "visivital-rollback-frontend:$TS" || die "cannot keep the old frontend image"
say "backup saved ($TS)"

restore_files() {
  rm -rf frontend/src frontend/public frontend/index.html frontend/vite.config.js frontend/package-lock.json
  tar -xzf "$BACKUP/app.tgz" -C .
}
restore_images() {
  docker tag "visivital-rollback-backend:$TS" "$IMG_B" && docker tag "visivital-rollback-frontend:$TS" "$IMG_F"
}
abort_before_switch() {
  echo "!! $1; the running version was not touched"
  restore_files; restore_images
  exit 1
}

# ── apply and build (the old containers keep serving) ────────────────────────
rm -rf frontend/src frontend/public
cp -r "$PAYLOAD_DIR/new/frontend/." frontend/ && cp -r "$PAYLOAD_DIR/new/backend/." backend/ || abort_before_switch "copy failed"
say "building"
docker compose build backend frontend > "$BACKUP/build.log" 2>&1 || { tail -25 "$BACKUP/build.log"; abort_before_switch "build failed"; }

# ── test the new images before they take over ────────────────────────────────
say "testing the new images"
docker compose run --rm --no-deps -T -e DATABASE_PATH=/tmp/preflight.db backend python - <<'PY' || abort_before_switch "backend self-test failed"
import numpy as np
from app import create_app
from routes.measurement import rppg_estimator
client = create_app().test_client()
assert client.get("/api/health").status_code == 200
# Loads the native MediaPipe/OpenGL libraries, which /health never touches.
try:
    rppg_estimator.extract_signal([np.zeros((240, 320, 3), dtype=np.uint8)] * 40, 30.0)
except ValueError:
    print("   face model loads")
PY
KEY_VALUE="$(docker compose run --rm --no-deps -T backend python -c 'from config import Config; print(Config.API_KEY)' </dev/null 2>/dev/null | tr -d '\r\n')"
docker compose run --rm --no-deps -T --entrypoint sh -e K="${KEY_VALUE:-your-frontend-api-key}" frontend \
  -c 'grep -rqF "$K" /usr/share/nginx/html/assets' </dev/null || abort_before_switch "the page was not built with the API key the backend expects"

# ── switch, verify, fall back ────────────────────────────────────────────────
say "switching"
if docker compose up -d --no-deps backend && docker compose up -d --no-deps --force-recreate frontend && wait_verify 24; then
  say "new version answers"
  say "done (rollback images and files kept: $TS)"
  exit 0
fi
echo "!! new version failed; restoring the previous one"
docker compose logs --tail 25 backend 2>&1 | cut -c1-200
restore_files; restore_images
docker compose up -d --no-deps --no-build --force-recreate backend
docker compose up -d --no-deps --no-build --force-recreate frontend
wait_verify 36 && echo "!! previous version is back and answering" || echo "!! previous version is NOT answering; manual help needed (backup $TS)"
exit 1
