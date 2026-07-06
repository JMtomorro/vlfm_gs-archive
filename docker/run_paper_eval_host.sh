#!/usr/bin/env bash
# Paper HM3D val eval in Docker (v1, 2000 episodes by default).
# Start VLM first: bash docker/run_vlm_servers_host.sh
#
# Usage:
#   bash docker/run_paper_eval_fast.sh              # fastest: 4 GPUs parallel (~8-10h)
#   bash docker/run_paper_eval_host.sh              # same as fast for full 2000 eps
#   bash docker/run_paper_eval_host.sh 2            # smoke test (single GPU)
#   VLFM_SINGLE_EVAL=1 bash docker/run_paper_eval_host.sh  # force slow single-GPU full eval
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COUNT="${1:--1}"

# Full eval defaults to 4-GPU parallel (much faster). Smoke / forced single stay on one GPU.
if [[ "${COUNT}" == "-1" && "${VLFM_SINGLE_EVAL:-0}" != "1" ]]; then
  echo "[vlfm-docker] Full eval (2000 eps): using 4-GPU parallel mode."
  echo "  Force single-GPU: VLFM_SINGLE_EVAL=1 bash docker/run_paper_eval_host.sh"
  exec bash "$ROOT/docker/run_paper_eval_parallel.sh"
fi

HABITAT_GPU="${VLFM_HABITAT_GPU:-3}"
LOG_DIR="${ROOT}/eval_logs"
mkdir -p "$LOG_DIR"
CONTAINER_WORKDIR="${VLFM_CONTAINER_WORKDIR:-/workspace/project/vlfm_gs}"
PROGRESS_FILE="${CONTAINER_WORKDIR}/eval_logs/single.progress"

PY_CMD="cd \"\${VLFM_WORKDIR:-${CONTAINER_WORKDIR}}\" && python -m vlfm.run habitat_baselines.evaluate=True habitat_baselines.eval.split=val habitat_baselines.test_episode_count=${COUNT} habitat_baselines.num_environments=1 habitat_baselines.load_resume_state_config=False habitat_baselines.torch_gpu_id=${HABITAT_GPU} habitat.simulator.habitat_sim_v0.gpu_device_id=${HABITAT_GPU}"

COMPOSE="docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm -it -e VLFM_EVAL_PROGRESS_FILE=${PROGRESS_FILE} vlfm bash -lc \"$PY_CMD\""

if docker info >/dev/null 2>&1; then
  cd "$ROOT"
  echo "[vlfm-docker] Habitat sim on GPU ${HABITAT_GPU} (VLM on GPUs 0-3)"
  eval "$COMPOSE"
elif command -v sg >/dev/null 2>&1 && groups | grep -qw docker; then
  echo "[vlfm-docker] Using sg docker. Habitat GPU=${HABITAT_GPU}"
  sg docker -c "cd '$ROOT' && VLFM_HABITAT_GPU='${HABITAT_GPU}' $COMPOSE"
else
  echo "Cannot access Docker. Try: newgrp docker"
  exit 1
fi
