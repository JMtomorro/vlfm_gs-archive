#!/usr/bin/env bash
# Stop parallel eval workers + monitor only (keeps VLM servers running).
#
# Usage:
#   bash docker/stop_eval.sh
#   bash docker/stop_eval.sh --sudo
set -euo pipefail

USE_SUDO=0
if [[ "${1:-}" == "--sudo" ]]; then
  USE_SUDO=1
fi

pkill_as() {
  if [[ "$USE_SUDO" -eq 1 ]]; then
    sudo pkill -9 -f "$1" 2>/dev/null || true
  else
    pkill -9 -f "$1" 2>/dev/null || true
  fi
}

echo "=== Stopping eval monitor / launcher ==="
pkill_as 'monitor_eval_progress.py'
pkill_as 'run_paper_eval_parallel.sh'
pkill_as 'run_paper_eval_fast.sh'
pkill_as 'python -m vlfm.run'

echo "=== Killing vlfm eval Docker containers ==="
kill_cmd='IDS=$(docker ps -q --filter ancestor=vlfm:habitat0.2.4 2>/dev/null); if [ -n "$IDS" ]; then echo "$IDS" | xargs -r docker kill; fi'
if docker info >/dev/null 2>&1; then
  eval "$kill_cmd"
elif [[ "$USE_SUDO" -eq 1 ]] && sudo docker info >/dev/null 2>&1; then
  sudo bash -c "$kill_cmd"
elif command -v sg >/dev/null 2>&1 && groups | grep -qw docker; then
  sg docker -c "$kill_cmd"
else
  echo "  no docker access — try: newgrp docker  OR  bash docker/stop_eval.sh --sudo"
fi

sleep 1
if pgrep -f 'python -m vlfm\.run' >/dev/null 2>&1; then
  echo "Some vlfm.run still alive. Run: bash docker/stop_eval.sh --sudo"
  pgrep -af 'python -m vlfm.run' || true
  exit 1
fi

echo "=== Eval stopped (VLM servers untouched). ==="
