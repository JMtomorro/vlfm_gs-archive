#!/usr/bin/env bash
# Run VLM Flask servers inside the vlfm Docker image (from the HOST).
# Usage:
#   cd /home/sjm/Habitat/project/vlfm
#   bash docker/run_vlm_servers_host.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE="docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm -it vlfm bash docker/launch_vlm_servers.sh"

run() {
  cd "$ROOT"
  eval "$COMPOSE"
}

if docker info >/dev/null 2>&1; then
  run
elif command -v sg >/dev/null 2>&1 && groups | grep -qw docker; then
  echo "[vlfm-docker] Using sg docker (docker group not active in this shell)."
  sg docker -c "cd '$ROOT' && $COMPOSE"
else
  echo "Cannot access Docker. Try: newgrp docker"
  exit 1
fi
