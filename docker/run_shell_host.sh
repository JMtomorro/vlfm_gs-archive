#!/usr/bin/env bash
# Interactive shell inside vlfm container (from HOST).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE="docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm -it vlfm bash"

if docker info >/dev/null 2>&1; then
  cd "$ROOT"
  eval "$COMPOSE"
elif command -v sg >/dev/null 2>&1 && groups | grep -qw docker; then
  sg docker -c "cd '$ROOT' && $COMPOSE"
else
  echo "Cannot access Docker. Try: newgrp docker"
  exit 1
fi
