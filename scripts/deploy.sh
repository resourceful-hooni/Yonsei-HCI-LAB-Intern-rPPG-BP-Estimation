#!/usr/bin/env bash
#
# Manual deploy of app source to the live server (alternative to the GitHub
# Actions "Deploy (server)" workflow). Surgical + safe: backs up on the server
# before applying, then rebuilds the Docker containers. Windows-friendly
# (tar + scp, no rsync required).
#
#   KEY=/path/to/ssh-key.key SERVER=ubuntu@<HOST> bash scripts/deploy.sh
#
# The server Dockerfiles and requirements.txt must match the current code first
# (docs/DEPLOY.md, section 2).
#
# Optional overrides:
#   APP=/home/ubuntu/Yonsei-HCI-LAB-Intern-rPPG-BP-Estimation/Web/visi-vital
#   HEALTHCHECK_URL=https://yonseihci.kro.kr/api/health
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${KEY:?set KEY=/path/to/ssh-key.key}"
: "${SERVER:?set SERVER=ubuntu@<HOST>}"
APP="${APP:-/home/ubuntu/Yonsei-HCI-LAB-Intern-rPPG-BP-Estimation/Web/visi-vital}"
HEALTHCHECK_URL="${HEALTHCHECK_URL:-https://yonseihci.kro.kr/api/health}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -i "$KEY")

echo ">> staging app source"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/frontend" "$STAGE/backend"
cp -r "$ROOT/frontend/src" "$STAGE/frontend/src"
# public/ holds the PWA manifest, service worker and icons.
cp -r "$ROOT/frontend/public" "$STAGE/frontend/public"
# Vite entry/config and dependency manifests (the in-container build needs all of them).
for f in index.html vite.config.js package.json package-lock.json; do
  cp "$ROOT/frontend/$f" "$STAGE/frontend/$f"
done
for p in models routes utils database config.py app.py; do
  cp -r "$ROOT/backend/$p" "$STAGE/backend/$p"
done
( cd "$STAGE" && find . -name __pycache__ -type d -prune -exec rm -rf {} + ; tar -czf payload.tgz frontend backend )

echo ">> uploading"
ssh "${SSH_OPTS[@]}" "$SERVER" 'rm -rf /tmp/vv_deploy && mkdir -p /tmp/vv_deploy'
scp "${SSH_OPTS[@]}" "$STAGE/payload.tgz" "$SERVER:/tmp/vv_deploy/payload.tgz"

echo ">> applying + rebuilding on server"
ssh "${SSH_OPTS[@]}" "$SERVER" APP="$APP" bash -s <<'REMOTE'
set -euo pipefail
cd "$APP"
TS=$(date +%Y%m%d_%H%M%S)
echo "   backup -> /tmp/vv_backup_$TS.tgz"
EXTRA=$(ls frontend/index.html frontend/vite.config.js frontend/package-lock.json 2>/dev/null || true)
tar -czf "/tmp/vv_backup_$TS.tgz" frontend/src frontend/public frontend/package.json frontend/Dockerfile backend $EXTRA
tar -xzf /tmp/vv_deploy/payload.tgz -C /tmp/vv_deploy
cp -r /tmp/vv_deploy/frontend/. frontend/
cp -r /tmp/vv_deploy/backend/. backend/
docker compose build frontend backend
docker compose up -d
docker ps --format '{{.Names}}\t{{.Status}}'
REMOTE

echo ">> health (backend loads TensorFlow on boot — allow ~90s)"
for i in $(seq 1 18); do
  if curl -fsS --max-time 10 "$HEALTHCHECK_URL" >/dev/null 2>&1; then
    echo "   health OK"; echo ">> done"; exit 0
  fi
  echo "   waiting for backend... ($i/18)"; sleep 5
done
echo "health check did not pass within ~90s — check: docker logs visivital-backend"; exit 1
