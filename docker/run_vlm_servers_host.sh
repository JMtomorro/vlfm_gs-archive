#!/usr/bin/env bash
# Run VLM Flask servers inside the vlfm Docker image (from the HOST).
# Usage:
#   cd /home/sjm/Habitat/project/vlfm
#   bash docker/run_vlm_servers_host.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=../scripts/lib_require_sjm.sh
source "$ROOT/scripts/lib_require_sjm.sh"
COMPOSE="docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm -it vlfm bash docker/launch_vlm_servers.sh"
PORTS=(12181 12182 12183 12184)

check_ports() {
  python3 - <<'PY'
import socket

ports = [12181, 12182, 12183, 12184]
occupied = []
for port in ports:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.2)
    try:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            occupied.append(port)
    finally:
        sock.close()

if occupied:
    print("occupied:" + ",".join(str(port) for port in occupied))
PY
}

run() {
  cd "$ROOT"
  eval "$COMPOSE"
}

port_status="$(check_ports || true)"
if [[ "$port_status" == occupied:* ]]; then
  echo "[vlfm-docker] VLM ports already in use on localhost: ${port_status#occupied:}"
  echo "[vlfm-docker] Reusing existing servers is usually the right move."
  echo "[vlfm-docker] If they are stale, stop the old process/container first and rerun."
  exit 0
fi

if docker info >/dev/null 2>&1; then
  run
elif command -v sg >/dev/null 2>&1 && groups | grep -qw docker; then
  echo "[vlfm-docker] Using sg docker (docker group not active in this shell)."
  sg docker -c "cd '$ROOT' && $COMPOSE"
else
  echo "Cannot access Docker. Try: newgrp docker"
  exit 1
fi
