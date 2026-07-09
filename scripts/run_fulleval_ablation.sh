#!/bin/bash
# ==============================================================
# 全量消融实验脚本：fast_and_slow (2000 eps) + baseline (2000 eps)
# 每 100 个 episode 保存一个视频，共 20 个视频/组
# ==============================================================
set -e

cd /workspace/project/vlfm_gs

# 清除 pycache 确保最新代码
find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

VIDEO_DIR_FS="video_dir/ablation/fast_and_slow"
VIDEO_DIR_BL="video_dir/ablation/baseline"
LOG_DIR="eval_logs/ablation_fullrun_$(date +%Y%m%d_%H%M%S)"

mkdir -p "$VIDEO_DIR_FS" "$VIDEO_DIR_BL" "$LOG_DIR"

echo "=========================================="
echo " Phase 1: Fast + Slow (2000 episodes)"
echo " Video every 100 eps -> $VIDEO_DIR_FS"
echo "=========================================="

VIDEO_EVERY_N=100 python -m vlfm.run \
  --config-name=experiments/ablation_fast_slow \
  habitat_baselines.evaluate=True \
  habitat_baselines.test_episode_count=2000 \
  habitat_baselines.num_environments=1 \
  habitat_baselines.load_resume_state_config=False \
  habitat_baselines.torch_gpu_id=3 \
  habitat.simulator.habitat_sim_v0.gpu_device_id=3 \
  'habitat_baselines.eval.video_option=[disk]' \
  habitat_baselines.video_dir="$VIDEO_DIR_FS" \
  2>&1 | tee "$LOG_DIR/fast_and_slow.log"

echo ""
echo "=========================================="
echo " Phase 2: Baseline VLFM (2000 episodes)"
echo " Video every 100 eps -> $VIDEO_DIR_BL"
echo "=========================================="

VIDEO_EVERY_N=100 python -m vlfm.run \
  habitat_baselines.evaluate=True \
  habitat_baselines.test_episode_count=2000 \
  habitat_baselines.num_environments=1 \
  habitat_baselines.load_resume_state_config=False \
  habitat_baselines.torch_gpu_id=3 \
  habitat.simulator.habitat_sim_v0.gpu_device_id=3 \
  'habitat_baselines.eval.video_option=[disk]' \
  habitat_baselines.video_dir="$VIDEO_DIR_BL" \
  2>&1 | tee "$LOG_DIR/baseline.log"

echo ""
echo "=========================================="
echo " Done! Results:"
echo "  Fast+Slow videos: $VIDEO_DIR_FS"
echo "  Baseline videos:  $VIDEO_DIR_BL"
echo "  Logs:             $LOG_DIR"
echo "=========================================="

# 输出指标对比摘要
echo ""
echo "--- Fast+Slow Final Metrics ---"
tail -5 "$LOG_DIR/fast_and_slow.log" | grep -i "SR\|SPL\|success\|distance"
echo ""
echo "--- Baseline Final Metrics ---"
tail -5 "$LOG_DIR/baseline.log" | grep -i "SR\|SPL\|success\|distance"
