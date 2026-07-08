#!/usr/bin/env bash
# A/B Ablation: Pure VLFM vs Fast-think vs Fast+Slow-think
# Usage: bash scripts/run_ablation.sh [EPISODES=10] [GPU=3]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

EPISODES="${1:-10}"
GPU="${2:-3}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="eval_logs/ablation_${TIMESTAMP}"
mkdir -p "$LOG_DIR"

COMMON_ARGS="habitat_baselines.evaluate=True \
  habitat_baselines.eval.split=val \
  habitat_baselines.test_episode_count=${EPISODES} \
  habitat_baselines.num_environments=1 \
  habitat_baselines.load_resume_state_config=False \
  habitat_baselines.torch_gpu_id=${GPU} \
  habitat.simulator.habitat_sim_v0.gpu_device_id=${GPU}"

echo "============================================"
echo " Ablation Study: ${EPISODES} episodes"
echo " Conditions: baseline / fast_only / fast_slow"
echo " Logs: ${LOG_DIR}/"
echo "============================================"

# --- Condition A: Pure VLFM baseline (no GS active perception) ---
echo ""
echo "[A] Pure VLFM baseline (HabitatITMPolicyV2, no GS)"
python -m vlfm.run \
  +experiment=vlfm_objectnav_hm3d \
  ${COMMON_ARGS} \
  habitat_baselines.rl.policy.name=HabitatITMPolicyV2 \
  2>&1 | tee "${LOG_DIR}/A_baseline.log"
echo "[A] Done."

# --- Condition B: Fast-think only (GS active perception, slow_think disabled) ---
echo ""
echo "[B] Fast-think only (GS active, slow_think_enabled=false)"
python -m vlfm.run \
  +experiment=vlfm_gs_active_perception \
  ${COMMON_ARGS} \
  gs_active_perception.enabled=true \
  gs_active_perception.slow_think_enabled=false \
  2>&1 | tee "${LOG_DIR}/B_fast_only.log"
echo "[B] Done."

# --- Condition C: Fast + Slow think (GS active perception + panoramic ITM reranking) ---
echo ""
echo "[C] Fast + Slow think (GS active, slow_think_enabled=true)"
python -m vlfm.run \
  +experiment=vlfm_gs_active_perception \
  ${COMMON_ARGS} \
  gs_active_perception.enabled=true \
  gs_active_perception.slow_think_enabled=true \
  gs_active_perception.slow_think_threshold=0.05 \
  gs_active_perception.slow_think_weight=0.3 \
  2>&1 | tee "${LOG_DIR}/C_fast_slow.log"
echo "[C] Done."

# --- Summary ---
echo ""
echo "============================================"
echo " All conditions complete. Logs in: ${LOG_DIR}/"
echo " Parse SR/SPL with:"
echo "   grep -E 'success|spl' ${LOG_DIR}/*.log"
echo "============================================"
