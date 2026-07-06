#!/usr/bin/env bash
# Force-stop stuck VLFM Docker workloads (VLM servers, eval workers, monitor).
# Docker/host-network processes run as root/nobody — plain kill often fails.
#
# Usage:
#   bash docker/stop_all_vlfm.sh          # try docker group + user pkill
#   bash docker/stop_all_vlfm.sh --sudo   # use sudo (recommended if kill failed)
set -euo pipefail

USE_SUDO=0
if [[ "${1:-}" == "--sudo" ]]; then
  USE_SUDO=1
fi

pkill_as() {
  local pat="$1"
  if [[ "$USE_SUDO" -eq 1 ]]; then
    sudo pkill -9 -f "$pat" 2>/dev/null || true
  else
    pkill -9 -f "$pat" 2>/dev/null || true
  fi
}

docker_kill_vlfm() {
  local cmd='IDS=$(docker ps -q --filter ancestor=vlfm:habitat0.2.4); if [ -n "$IDS" ]; then echo "$IDS" | xargs -r docker kill; fi'
  if docker info >/dev/null 2>&1; then
    eval "$cmd"
  elif [[ "$USE_SUDO" -eq 1 ]] && sudo docker info >/dev/null 2>&1; then
    sudo bash -c "$cmd"
  elif command -v sg >/dev/null 2>&1 && groups | grep -qw docker; then
    sg docker -c "$cmd"
  else
    echo "  skip docker kill (no docker access). Use --sudo or: newgrp docker"
    return 1
  fi
}

echo "=== Stopping local monitor / watch ==="
pkill_as 'monitor_eval_progress.py'
pkill_as 'run_paper_eval_parallel.sh'
pkill_as 'run_paper_eval_fast.sh'
if [[ "$USE_SUDO" -eq 1 ]]; then
  sudo pkill -9 -u "$(whoami)" watch 2>/dev/null || true
else
  pkill -9 -u "$(whoami)" watch 2>/dev/null || true
fi

echo "=== Killing vlfm Docker containers ==="
docker_kill_vlfm || true

echo "=== Killing host-network VLM/eval (nobody/root) ==="
PATTERNS=(
  'launch_vlm_servers.sh'
  'vlfm.vlm.grounding_dino'
  'vlfm.vlm.blip2itm'
  'vlfm.vlm.sam'
  'vlfm.vlm.yolov7'
  'python -m vlfm.run'
)
for pat in "${PATTERNS[@]}"; do
  if pgrep -f "$pat" >/dev/null 2>&1; then
    echo "  pkill -f ${pat}"
    pkill_as "$pat"
  fi
done

sleep 1
REMAIN="$(pgrep -af '/opt/conda/envs/vlfm/bin/python -m vlfm\.(vlm|run)|launch_vlm_servers\.sh' 2>/dev/null || true)"
if [[ -n "${REMAIN}" ]]; then
  echo ""
  echo "Still running — run with sudo:"
  echo "  bash docker/stop_all_vlfm.sh --sudo"
  echo ""
  echo "${REMAIN}"
  exit 1
fi

echo "=== Done. Verify: nvidia-smi (no vlfm python on GPUs) ==="
