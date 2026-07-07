#!/usr/bin/env bash
# Run the out-of-process gsplat renderer service from the host.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE="docker compose -f docker/docker-compose.gsplat-service.yml up -d gsplat-service"
SERVICE_URL="${GSPLAT_SERVICE_URL:-http://127.0.0.1:18080/health}"

run() {
  cd "$ROOT"
  eval "$COMPOSE"
}

wait_for_service() {
  python3 - "$SERVICE_URL" <<'PY'
import json
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

url = sys.argv[1]
deadline = time.time() + 60.0
last_error = None
while time.time() < deadline:
    try:
        with urlopen(url, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("ok") and data.get("cuda_available"):
            print(json.dumps(data, sort_keys=True))
            sys.exit(0)
        last_error = f"unhealthy response: {data}"
    except Exception as exc:  # noqa: BLE001
        last_error = str(exc)
    time.sleep(1.0)

print(f"[vlfm-gs] gsplat service did not become healthy within 60s: {last_error}", file=sys.stderr)
sys.exit(1)
PY
}

if docker info >/dev/null 2>&1; then
  run
  wait_for_service
elif command -v sg >/dev/null 2>&1 && groups | grep -qw docker; then
  echo "[vlfm-gs] Using sg docker (docker group not active in this shell)."
  sg docker -c "cd '$ROOT' && $COMPOSE"
  wait_for_service
else
  echo "Cannot access Docker. Try: newgrp docker, or run with sudo:"
  echo "  cd '$ROOT' && sudo $COMPOSE"
  exit 1
fi
