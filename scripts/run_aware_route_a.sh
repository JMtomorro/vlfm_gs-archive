#!/usr/bin/env bash
# AWARE Route A MVP eval (graded target commitment + TCP + Phase 0 logs).
# Does NOT touch the currently running ablation job.
# Usage: bash scripts/run_aware_route_a.sh [EPISODES=50] [GPU=0]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../scripts/lib_require_sjm.sh
source "$ROOT/scripts/lib_require_sjm.sh"

EPISODES="${1:-50}"
GPU="${2:-0}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="eval_logs/aware_route_a_${TIMESTAMP}"
JSON_DIR="${LOG_DIR}/json"
mkdir -p "$LOG_DIR" "$JSON_DIR"

export ZSOS_LOG_DIR="/workspace/project/vlfm_gs/${JSON_DIR}"
export PHASE0_LOG_DIR="/workspace/project/vlfm_gs/${JSON_DIR}"

echo "============================================"
echo " AWARE Route A MVP: ${EPISODES} episodes"
echo " GPU: ${GPU}"
echo " JSON dir: ${JSON_DIR}"
echo " Log: ${LOG_DIR}/route_a.log"
echo "============================================"

# Skip entrypoint pip reinstall for faster startup; image already has deps.
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
  -e ZSOS_LOG_DIR="${ZSOS_LOG_DIR}" \
  -e PHASE0_LOG_DIR="${PHASE0_LOG_DIR}" \
  -e VLFM_WORKDIR=/workspace/project/vlfm_gs \
  -e PYTHONPATH=/workspace/project/vlfm_gs \
  -e NUMBA_DISABLE_JIT=1 \
  vlfm -lc "cd /workspace/project/vlfm_gs && \
    SITE=\$(python -c 'import site; print(site.getsitepackages()[0])') && \
    install -m 644 docker/sitecustomize.py \"\$SITE/sitecustomize.py\" && \
    python -m vlfm.run --config-name=experiments/aware_route_a_mvp \
      habitat_baselines.evaluate=True \
      habitat_baselines.eval.split=val \
      habitat_baselines.test_episode_count=${EPISODES} \
      habitat_baselines.num_environments=1 \
      habitat_baselines.load_resume_state_config=False \
      habitat_baselines.torch_gpu_id=${GPU} \
      habitat.simulator.habitat_sim_v0.gpu_device_id=${GPU} \
      'habitat_baselines.eval.video_option=[]'" \
  2>&1 | tee "${LOG_DIR}/route_a.log"

echo ""
echo "Run analysis:"
echo "  python scripts/analyze_phase0.py --json-dir ${JSON_DIR}"
echo "  python scripts/analyze_phase0.py --log ${LOG_DIR}/route_a.log"
echo "  grep -E 'RouteA|failed due to|Phase0' ${LOG_DIR}/route_a.log | tail -50"
