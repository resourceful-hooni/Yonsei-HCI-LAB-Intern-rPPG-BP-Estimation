#!/usr/bin/env bash
#
# Rehearse scripts/remote_deploy.sh against a throw-away "server" on this machine:
# a small stand-in for the old version must survive a failed build and a failed
# start, a good deploy must take over, and the database must be kept.
# Needs docker. Used by CI; never touches the real server.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
export APP="$WORK/visi-vital" BACKUP_ROOT="$WORK/backups" MIN_FREE_GB=3
export COMPOSE_PROJECT_NAME=vvrehearsal
cleanup() { (cd "$APP" && docker compose down -v --remove-orphans >/dev/null 2>&1) || true; }
trap cleanup EXIT

mkdir -p "$APP"/{backend,frontend/src,frontend/public,data}
cat > "$APP/docker-compose.yml" <<'Y'
services:
  backend:
    build: ./backend
    container_name: vvrehearsal-backend
    environment:
      FLASK_PORT: 5000
      API_KEY: your-frontend-api-key
      DATABASE_PATH: /app/data/visi_vital.db
      RESEARCH_BP_MODEL_PATH: ""
    volumes: ["./data:/app/data"]
    restart: unless-stopped
  frontend:
    container_name: vvrehearsal-frontend
    build:
      context: ./frontend
      args: { REACT_APP_API_BASE_URL: /api }
    depends_on: [backend]
    restart: unless-stopped
Y
cat > "$APP/frontend/nginx.conf" <<'N'
server {
  listen 80;
  root /usr/share/nginx/html;
  location /api/ { proxy_pass http://backend:5000/api/; }
  location / { try_files $uri /index.html; }
}
N
# Stand-in for the old version.
printf 'FROM python:3.12-slim\nWORKDIR /app\nCOPY . .\nCMD ["python","app.py"]\n' > "$APP/backend/Dockerfile"
cat > "$APP/backend/app.py" <<'P'
import json, os
from http.server import BaseHTTPRequestHandler, HTTPServer
open("/app/data/keep.txt", "a").write("x")
class H(BaseHTTPRequestHandler):
    def _r(self):
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps({"status": "ok", "success": True, "version": "old"}).encode())
    do_GET = do_POST = _r
HTTPServer(("0.0.0.0", 5000), H).serve_forever()
P
printf 'FROM nginx:1.27-alpine\nCOPY nginx.conf /etc/nginx/conf.d/default.conf\nCOPY public /usr/share/nginx/html\n' > "$APP/frontend/Dockerfile"
echo '<div id="root">old</div>' > "$APP/frontend/public/index.html"
echo '// old' > "$APP/frontend/src/index.js"
echo '{}' > "$APP/frontend/package.json"

cd "$APP"
docker compose up -d --build >/dev/null 2>&1
version() { docker compose exec -T backend python -c "import urllib.request as u;print(u.urlopen('http://127.0.0.1:5000/api/health').read().decode())" | grep -q '"version": "old"' && echo old || echo new; }
expect() { [ "$1" = "$2" ] && echo "   OK: $3" || { echo "   FAIL: $3 (got '$1', want '$2')"; exit 1; }; }
payload() { rm -rf "$WORK/p"; bash "$ROOT/scripts/deploy.sh" payload "$WORK/p"; export PAYLOAD_DIR="$WORK/p"; }
run() { bash "$WORK/p/remote_deploy.sh" "$1" 2>&1 | tee "$WORK/out.txt" | sed 's/^/   | /'; return "${PIPESTATUS[0]}"; }
sleep 3

echo "== 1. check changes nothing"
payload; before="$(find . -type f -not -path './data/*' -exec sha256sum {} + | sort | sha256sum)"
# The same way deploy.sh sends it over SSH.
bash -c "$(cat "$WORK/p/remote_deploy.sh")" remote_deploy check 2>&1 | sed 's/^/   | /' && rc=0 || rc=$?
expect "$rc" 0 "check passes"
expect "$(find . -type f -not -path './data/*' -exec sha256sum {} + | sort | sha256sum)" "$before" "files unchanged"

echo "== 2. failed build keeps the old version"
payload; echo 'this-package-does-not-exist-vv==1' >> "$WORK/p/new/backend/requirements.txt"
run deploy && rc=0 || rc=$?
expect "$rc" 1 "deploy reports failure"
expect "$(version)" old "old version still running"
expect "$(cat frontend/src/index.js)" "// old" "files restored"

echo "== 3. version that builds but dies on start is rolled back"
payload
python3 - "$WORK/p/new/backend/app.py" <<'P'
import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
open(p, "w", encoding="utf-8").write(s.replace('if __name__ == "__main__":', 'if __name__ == "__main__":\n    raise SystemExit("broken on purpose")', 1))
P
run deploy && rc=0 || rc=$?
expect "$rc" 1 "deploy reports failure"
grep -q "previous version is back and answering" "$WORK/out.txt" || { echo "   FAIL: no rollback"; exit 1; }
expect "$(version)" old "old version is back"

echo "== 4. good deploy takes over and keeps the data"
payload; run deploy && rc=0 || rc=$?
expect "$rc" 0 "deploy succeeds"
expect "$(version)" new "new version running"
expect "$(docker compose exec -T frontend sh -c 'ls /usr/share/nginx/html/assets | grep -c js')" 1 "new page served"
expect "$(docker compose exec -T backend sh -c 'test -s /app/data/keep.txt && echo kept')" kept "data kept"

echo "== 5. check on the new version"
run check && rc=0 || rc=$?
expect "$rc" 0 "check passes"
echo "REHEARSAL PASSED"
