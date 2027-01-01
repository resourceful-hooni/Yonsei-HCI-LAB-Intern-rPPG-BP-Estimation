#!/usr/bin/env bash
#
# Send the app to the live server and switch to it safely. Used by the GitHub
# Actions "Deploy (server)" workflow and by hand (Git Bash works; only tar, ssh
# and scp are needed). The steps on the server are in scripts/remote_deploy.sh.
#
#   KEY=/path/to/ssh-key.key SERVER=ubuntu@<HOST> bash scripts/deploy.sh check
#   KEY=/path/to/ssh-key.key SERVER=ubuntu@<HOST> bash scripts/deploy.sh deploy
#
# Optional overrides:
#   APP=/home/ubuntu/Yonsei-HCI-LAB-Intern-rPPG-BP-Estimation/Web/visi-vital
#   HEALTHCHECK_URL=https://yonseihci.kro.kr/api/health
#
set -euo pipefail

MODE="${1:-check}"
case "$MODE" in check|deploy|payload) ;; *) echo "usage: deploy.sh check|deploy"; exit 2 ;; esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
NEW="$STAGE/new"
mkdir -p "$NEW/frontend" "$NEW/backend"

# Everything the two images are built from, except nginx.conf (kept on the server).
for p in src public index.html vite.config.js package.json package-lock.json; do
  cp -r "$ROOT/frontend/$p" "$NEW/frontend/$p"
done
for p in models routes utils database config.py app.py requirements.txt; do
  cp -r "$ROOT/backend/$p" "$NEW/backend/$p"
done
cp "$ROOT/deploy/frontend.Dockerfile" "$NEW/frontend/Dockerfile"
cp "$ROOT/deploy/backend.Dockerfile" "$NEW/backend/Dockerfile"
cp "$ROOT/deploy/frontend.dockerignore" "$NEW/frontend/.dockerignore"
cp "$ROOT/deploy/backend.dockerignore" "$NEW/backend/.dockerignore"
find "$NEW" -name __pycache__ -type d -prune -exec rm -rf {} +
find "$NEW" -name '*.db' -type f -delete
cp "$ROOT/scripts/remote_deploy.sh" "$STAGE/remote_deploy.sh"

# Only for the rehearsal in CI: leave the payload in the given directory.
if [ "$MODE" = payload ]; then
  mkdir -p "$2"; cp -r "$STAGE/." "$2/"; exit 0
fi

: "${KEY:?set KEY=/path/to/ssh-key.key}"
: "${SERVER:?set SERVER=ubuntu@<HOST>}"
APP="${APP:-/home/ubuntu/Yonsei-HCI-LAB-Intern-rPPG-BP-Estimation/Web/visi-vital}"
HEALTHCHECK_URL="${HEALTHCHECK_URL:-https://yonseihci.kro.kr/api/health}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o BatchMode=yes -o ServerAliveInterval=30 -i "$KEY")

if [ "$MODE" = check ]; then
  # Read the whole script first, so commands in it cannot swallow the rest of it.
  ssh "${SSH_OPTS[@]}" "$SERVER" "APP='$APP' bash -c \"\$(cat)\" remote_deploy check" < "$STAGE/remote_deploy.sh"
  exit 0
fi

echo ">> uploading"
tar -czf "$STAGE/payload.tgz" -C "$STAGE" new remote_deploy.sh
ssh "${SSH_OPTS[@]}" "$SERVER" 'rm -rf /tmp/vv_deploy && mkdir -m 700 /tmp/vv_deploy'
scp "${SSH_OPTS[@]}" "$STAGE/payload.tgz" "$SERVER:/tmp/vv_deploy/payload.tgz"
ssh "${SSH_OPTS[@]}" "$SERVER" "tar -xzf /tmp/vv_deploy/payload.tgz -C /tmp/vv_deploy && APP='$APP' bash /tmp/vv_deploy/remote_deploy.sh deploy"

echo ">> checking the public address"
for i in $(seq 1 12); do
  if curl -fsS --max-time 10 "$HEALTHCHECK_URL" >/dev/null 2>&1; then echo ">> public health OK"; exit 0; fi
  sleep 5
done
echo "!! the server answers locally but the public address does not; check caddy"; exit 1
