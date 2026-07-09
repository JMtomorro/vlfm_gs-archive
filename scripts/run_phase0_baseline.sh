#!/usr/bin/env bash
# Phase 0 baseline eval with JSON diagnosis output.
# Does NOT touch the currently running ablation job.
# Usage: bash scripts/run_phase0_baseline.sh [EPISODES=50] [GPU=3]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EPISODES="${1:-50}"
GPU="${2:-3}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="eval_logs/phase0_${TIMESTAMP}"
JSON_DIR="${LOG_DIR}/json"
mkdir -p "$LOG_DIR" "$JSON_DIR"

export ZSOS_LOG_DIR="$JSON_DIR"
export PHASE0_LOG_DIR="$JSON_DIR"

COMMON_ARGS="habitat_baselines.evaluate=True \
  habitat_baselines.eval.split=val \
  habitat_baselines.test_episode_count=${EPISODES} \
  habitat_baselines.num_environments=1 \
  habitat_baselines.load_resume_state_config=False \
  habitat_baselines.torch_gpu_id=${GPU} \
  habitat.simulator.habitat_sim_v0.gpu_device_id=${GPU}"

echo "============================================"
echo " Phase 0 Baseline: ${EPISODES} episodes"
echo " JSON dir: ${JSON_DIR}"
echo " Log: ${LOG_DIR}/baseline.log"
echo "============================================"

python -m vlfm.run \
  --config-name=experiments/phase0_baseline \
  ${COMMON_ARGS} \
  2>&1 | tee "${LOG_DIR}/baseline.log"

echo ""
echo "Run analysis:"
echo "  python scripts/analyze_phase0.py --json-dir ${JSON_DIR}"
echo "  python scripts/analyze_phase0.py --log ${LOG_DIR}/baseline.log"
