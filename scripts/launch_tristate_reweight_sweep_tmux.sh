#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMUX_SOCKET="${TMUX_SOCKET:-tri_reweight_0713}"
TRAIN_GPU="${TRAIN_GPU:-3}"
DATASET_JSONL="${DATASET_JSONL:-$ROOT/eval_logs/candidate_learning_round2_tristate_base/candidate_dataset.jsonl}"
DATASET_META="${DATASET_META:-$ROOT/eval_logs/candidate_learning_round2_tristate_base/candidate_dataset.meta.json}"
DATASET_SPLIT="${DATASET_SPLIT:-val}"
TARGET_RECALL="${TARGET_RECALL:-0.97}"

launch_one() {
  local session_name="$1"
  local artifact_dir="$2"
  local first_defer_weight="$3"
  local reject_sample_weight="$4"

  tmux -L "$TMUX_SOCKET" has-session -t "$session_name" 2>/dev/null && {
    echo "[skip] session exists: $session_name"
    return
  }

  tmux -L "$TMUX_SOCKET" new-session -d -s "$session_name" bash -lc "
set -euo pipefail
cd '$ROOT'
export EXISTING_DATASET_JSONL='$DATASET_JSONL'
export EXISTING_DATASET_META='$DATASET_META'
export TARGET_MODE='tristate'
export TRISTATE_LABEL_MODE='oracle'
export TRISTATE_CLASS_BALANCE='none'
export TRISTATE_FIRST_DEFER_WEIGHT='$first_defer_weight'
export TRISTATE_REJECT_SAMPLE_WEIGHT='$reject_sample_weight'
export CALIBRATE_TRISTATE_THRESHOLDS='1'
export TRISTATE_THRESHOLD_TARGET_RECALL='$TARGET_RECALL'
export REQUIRE_REJECT_THRESHOLD='0'
export ALLOW_BELOW_TARGET_RECALL='1'
export MIN_OBSERVATIONS_FOR_ACCEPT='1'
bash scripts/run_candidate_learning_round.sh '' '$artifact_dir' '$TRAIN_GPU' '$DATASET_SPLIT' | tee '/tmp/${session_name}.out'
"
}

launch_one "tri_rw_fd025_rj2_0713" "$ROOT/eval_logs/candidate_learning_round2_tristate_fd025_rj2" "0.25" "2.0"
launch_one "tri_rw_fd010_rj2_0713" "$ROOT/eval_logs/candidate_learning_round2_tristate_fd010_rj2" "0.10" "2.0"
launch_one "tri_rw_fd025_rj3_0713" "$ROOT/eval_logs/candidate_learning_round2_tristate_fd025_rj3" "0.25" "3.0"

tmux -L "$TMUX_SOCKET" ls
