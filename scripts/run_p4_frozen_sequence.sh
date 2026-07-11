#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ $# -lt 3 ]]; then
  echo "Usage: bash scripts/run_p4_frozen_sequence.sh <snapshot_repo> <gpu> <b1_main100_run_dir>" >&2
  exit 1
fi

SNAPSHOT_REPO="$1"
GPU="$2"
B1_RUN_DIR="$3"
QUEUE_ROOT="eval_logs/diagnosis_20260710/p4_frozen_queue"
mkdir -p "$QUEUE_ROOT"
LOCK_DIR="$QUEUE_ROOT/p4_frozen_queue.lock"

if ! mkdir "$LOCK_DIR" 2>/dev/null; then
  echo "[p4-frozen] another queue instance is already active: $LOCK_DIR" >&2
  exit 1
fi

cleanup_lock() {
  rmdir "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup_lock EXIT

wait_for_run() {
  local run_dir="$1"
  echo "[p4-frozen] waiting for $run_dir"
  while true; do
    if [[ -f "$run_dir/DONE" ]]; then
      echo "[p4-frozen] done: $run_dir"
      return 0
    fi
    if [[ -f "$run_dir/FAILED" ]]; then
      echo "[p4-frozen] failed: $run_dir" >&2
      return 1
    fi
    sleep 60
  done
}

run_diag_frozen() {
  local config="$1"
  local manifest="$2"
  local label="$3"
  (
    cd "$SNAPSHOT_REPO"
    bash scripts/run_diagnosis_eval.sh "$config" "$manifest" "$label" "$GPU" "100"
  )
}

wait_for_run "$B1_RUN_DIR"

run_diag_frozen diagnosis_baseline eval_manifests/hm3d_val_main100.json baseline_run2
B2_RUN_DIR="$(ls -1dt "$ROOT"/eval_logs/diagnosis_20260710/baseline_run2/*main100* | head -n1)"
wait_for_run "$B2_RUN_DIR"

python scripts/check_baseline_reproducibility.py \
  --run-a "$B1_RUN_DIR" \
  --run-b "$B2_RUN_DIR" \
  --output "eval_logs/diagnosis_20260710/paired_analysis/baseline_run2_vs_baseline_run1"

run_diag_frozen diagnosis_fast_slow eval_manifests/hm3d_val_smoke6.json fastslow_run1
FS_SMOKE="$(ls -1dt "$ROOT"/eval_logs/diagnosis_20260710/fastslow_run1/*smoke6* | head -n1)"
wait_for_run "$FS_SMOKE"

run_diag_frozen diagnosis_fast_slow eval_manifests/hm3d_val_debug20.json fastslow_run1
FS_DEBUG="$(ls -1dt "$ROOT"/eval_logs/diagnosis_20260710/fastslow_run1/*debug20* | head -n1)"
wait_for_run "$FS_DEBUG"

run_diag_frozen diagnosis_fast_slow eval_manifests/hm3d_val_main100.json fastslow_run1
FS_MAIN="$(ls -1dt "$ROOT"/eval_logs/diagnosis_20260710/fastslow_run1/*main100* | head -n1)"
wait_for_run "$FS_MAIN"

python scripts/analyze_paired_results.py \
  --control "$B1_RUN_DIR/episodes.jsonl" \
  --treatment "$FS_MAIN/episodes.jsonl" \
  --output "eval_logs/diagnosis_20260710/paired_analysis/fastslow_vs_baseline"
python scripts/analyze_failure_taxonomy.py \
  --episodes "$FS_MAIN/episodes.jsonl" \
  --events "$FS_MAIN/events.jsonl" \
  --output "eval_logs/diagnosis_20260710/fastslow_run1/failure_taxonomy_main100"

run_diag_frozen diagnosis_route_a eval_manifests/hm3d_val_smoke6.json routea_run1
RA_SMOKE="$(ls -1dt "$ROOT"/eval_logs/diagnosis_20260710/routea_run1/*smoke6* | head -n1)"
wait_for_run "$RA_SMOKE"

run_diag_frozen diagnosis_route_a eval_manifests/hm3d_val_debug20.json routea_run1
RA_DEBUG="$(ls -1dt "$ROOT"/eval_logs/diagnosis_20260710/routea_run1/*debug20* | head -n1)"
wait_for_run "$RA_DEBUG"

run_diag_frozen diagnosis_route_a eval_manifests/hm3d_val_main100.json routea_run1
RA_MAIN="$(ls -1dt "$ROOT"/eval_logs/diagnosis_20260710/routea_run1/*main100* | head -n1)"
wait_for_run "$RA_MAIN"

python scripts/analyze_paired_results.py \
  --control "$B1_RUN_DIR/episodes.jsonl" \
  --treatment "$RA_MAIN/episodes.jsonl" \
  --output "eval_logs/diagnosis_20260710/paired_analysis/routea_vs_baseline"
python scripts/analyze_failure_taxonomy.py \
  --episodes "$RA_MAIN/episodes.jsonl" \
  --events "$RA_MAIN/events.jsonl" \
  --output "eval_logs/diagnosis_20260710/routea_run1/failure_taxonomy_main100"

python scripts/analyze_failure_taxonomy.py \
  --episodes "$B1_RUN_DIR/episodes.jsonl" \
  --events "$B1_RUN_DIR/events.jsonl" \
  --output "eval_logs/diagnosis_20260710/baseline_run1/failure_taxonomy_main100"
python scripts/analyze_failure_taxonomy.py \
  --episodes "$B2_RUN_DIR/episodes.jsonl" \
  --events "$B2_RUN_DIR/events.jsonl" \
  --output "eval_logs/diagnosis_20260710/baseline_run2/failure_taxonomy_main100"

echo "[p4-frozen] completed all queued P4 runs"
