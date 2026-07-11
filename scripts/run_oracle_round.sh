#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ $# -lt 2 ]]; then
  echo "Usage: bash scripts/run_oracle_round.sh <gpu> <baseline_main100_run_dir>" >&2
  exit 1
fi

GPU="$1"
BASELINE_RUN_DIR="$2"
QUEUE_ROOT="eval_logs/diagnosis_20260710/oracle_queue"
mkdir -p "$QUEUE_ROOT"
LOCK_DIR="$QUEUE_ROOT/oracle_queue.lock"

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "[oracle-queue] another queue instance is already active: $LOCK_DIR" >&2
  exit 1
fi

cleanup_lock() {
  rmdir "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup_lock EXIT

wait_for_run() {
  local run_dir="$1"
  echo "[oracle-queue] waiting for $run_dir"
  while true; do
    if [[ -f "$run_dir/DONE" ]]; then
      echo "[oracle-queue] done: $run_dir"
      return 0
    fi
    if [[ -f "$run_dir/FAILED" ]]; then
      echo "[oracle-queue] failed: $run_dir" >&2
      return 1
    fi
    sleep 60
  done
}

run_diag() {
  local config="$1"
  local manifest="$2"
  local label="$3"
  bash scripts/run_diagnosis.sh \
    --config "config/experiments/${config}.yaml" \
    --manifest "$manifest" \
    --gpu "$GPU" \
    --seed 100 \
    --output "eval_logs/diagnosis_20260710/${label}"
}

analyze_oracle_suite() {
  local oracle_type="$1"
  local control_episodes="$2"
  local run_dir="$3"
  local paired_out="$4"
  local trigger_out="$5"

  python scripts/analyze_paired_results.py \
    --control "$control_episodes" \
    --treatment "$run_dir/episodes.jsonl" \
    --output "$paired_out"

  python scripts/analyze_oracle_triggers.py \
    --episodes "$run_dir/episodes.jsonl" \
    --events "$run_dir/events.jsonl" \
    --control-episodes "$control_episodes" \
    --oracle-type "$oracle_type" \
    --output "$trigger_out"

  python scripts/check_oracle_leakage.py \
    --run-dir "$run_dir" \
    --expect-oracle-events
}

run_diag oracle_stop eval_manifests/hm3d_val_smoke6.json oracle_stop
OS_SMOKE="$(ls -1dt eval_logs/diagnosis_20260710/oracle_stop/*smoke6* | head -n1)"
wait_for_run "$OS_SMOKE"

run_diag oracle_stop eval_manifests/hm3d_val_debug20.json oracle_stop
OS_DEBUG="$(ls -1dt eval_logs/diagnosis_20260710/oracle_stop/*debug20* | head -n1)"
wait_for_run "$OS_DEBUG"

run_diag oracle_stop eval_manifests/hm3d_val_main100.json oracle_stop
OS_MAIN="$(ls -1dt eval_logs/diagnosis_20260710/oracle_stop/*main100* | head -n1)"
wait_for_run "$OS_MAIN"
analyze_oracle_suite \
  stop \
  "$BASELINE_RUN_DIR/episodes.jsonl" \
  "$OS_MAIN" \
  "eval_logs/diagnosis_20260710/paired_analysis/oracle_stop_vs_baseline" \
  "eval_logs/diagnosis_20260710/oracle_stop/trigger_analysis_main100"

run_diag oracle_candidate_validate eval_manifests/hm3d_val_smoke6.json oracle_candidate_validate
OCV_SMOKE="$(ls -1dt eval_logs/diagnosis_20260710/oracle_candidate_validate/*smoke6* | head -n1)"
wait_for_run "$OCV_SMOKE"

run_diag oracle_candidate_validate eval_manifests/hm3d_val_debug20.json oracle_candidate_validate
OCV_DEBUG="$(ls -1dt eval_logs/diagnosis_20260710/oracle_candidate_validate/*debug20* | head -n1)"
wait_for_run "$OCV_DEBUG"

run_diag oracle_candidate_validate eval_manifests/hm3d_val_main100.json oracle_candidate_validate
OCV_MAIN="$(ls -1dt eval_logs/diagnosis_20260710/oracle_candidate_validate/*main100* | head -n1)"
wait_for_run "$OCV_MAIN"
analyze_oracle_suite \
  candidate_validate \
  "$BASELINE_RUN_DIR/episodes.jsonl" \
  "$OCV_MAIN" \
  "eval_logs/diagnosis_20260710/paired_analysis/oracle_candidate_validate_vs_baseline" \
  "eval_logs/diagnosis_20260710/oracle_candidate_validate/trigger_analysis_main100"

run_diag oracle_candidate_position eval_manifests/hm3d_val_smoke6.json oracle_candidate_position
OCP_SMOKE="$(ls -1dt eval_logs/diagnosis_20260710/oracle_candidate_position/*smoke6* | head -n1)"
wait_for_run "$OCP_SMOKE"

run_diag oracle_candidate_position eval_manifests/hm3d_val_debug20.json oracle_candidate_position
OCP_DEBUG="$(ls -1dt eval_logs/diagnosis_20260710/oracle_candidate_position/*debug20* | head -n1)"
wait_for_run "$OCP_DEBUG"

run_diag oracle_candidate_position eval_manifests/hm3d_val_main100.json oracle_candidate_position
OCP_MAIN="$(ls -1dt eval_logs/diagnosis_20260710/oracle_candidate_position/*main100* | head -n1)"
wait_for_run "$OCP_MAIN"
analyze_oracle_suite \
  candidate_position \
  "$OCV_MAIN/episodes.jsonl" \
  "$OCP_MAIN" \
  "eval_logs/diagnosis_20260710/paired_analysis/oracle_candidate_position_vs_candidate_validate" \
  "eval_logs/diagnosis_20260710/oracle_candidate_position/trigger_analysis_main100"

run_diag oracle_frontier_progress eval_manifests/hm3d_val_smoke6.json oracle_frontier_progress
OFP_SMOKE="$(ls -1dt eval_logs/diagnosis_20260710/oracle_frontier_progress/*smoke6* | head -n1)"
wait_for_run "$OFP_SMOKE"

run_diag oracle_frontier_progress eval_manifests/hm3d_val_debug20.json oracle_frontier_progress
OFP_DEBUG="$(ls -1dt eval_logs/diagnosis_20260710/oracle_frontier_progress/*debug20* | head -n1)"
wait_for_run "$OFP_DEBUG"

run_diag oracle_frontier_progress eval_manifests/hm3d_val_main100.json oracle_frontier_progress
OFP_MAIN="$(ls -1dt eval_logs/diagnosis_20260710/oracle_frontier_progress/*main100* | head -n1)"
wait_for_run "$OFP_MAIN"
analyze_oracle_suite \
  frontier_progress \
  "$BASELINE_RUN_DIR/episodes.jsonl" \
  "$OFP_MAIN" \
  "eval_logs/diagnosis_20260710/paired_analysis/oracle_frontier_progress_vs_baseline" \
  "eval_logs/diagnosis_20260710/oracle_frontier_progress/trigger_analysis_main100"

run_diag oracle_last_meter eval_manifests/hm3d_val_smoke6.json oracle_last_meter
OLM_SMOKE="$(ls -1dt eval_logs/diagnosis_20260710/oracle_last_meter/*smoke6* | head -n1)"
wait_for_run "$OLM_SMOKE"

run_diag oracle_last_meter eval_manifests/hm3d_val_debug20.json oracle_last_meter
OLM_DEBUG="$(ls -1dt eval_logs/diagnosis_20260710/oracle_last_meter/*debug20* | head -n1)"
wait_for_run "$OLM_DEBUG"

run_diag oracle_last_meter eval_manifests/hm3d_val_main100.json oracle_last_meter
OLM_MAIN="$(ls -1dt eval_logs/diagnosis_20260710/oracle_last_meter/*main100* | head -n1)"
wait_for_run "$OLM_MAIN"
analyze_oracle_suite \
  last_meter \
  "$BASELINE_RUN_DIR/episodes.jsonl" \
  "$OLM_MAIN" \
  "eval_logs/diagnosis_20260710/paired_analysis/oracle_last_meter_vs_baseline" \
  "eval_logs/diagnosis_20260710/oracle_last_meter/trigger_analysis_main100"

echo "[oracle-queue] completed queued oracle runs"
