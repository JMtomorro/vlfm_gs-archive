#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMUX_SOCKET="${TMUX_SOCKET:-tri_focal_0713}"
TRAIN_GPU="${TRAIN_GPU:-3}"
DATASET_JSONL="${DATASET_JSONL:-$ROOT/eval_logs/candidate_learning_round2_tristate_base/candidate_dataset.jsonl}"
DATASET_META="${DATASET_META:-$ROOT/eval_logs/candidate_learning_round2_tristate_base/candidate_dataset.meta.json}"
DATASET_SPLIT="${DATASET_SPLIT:-val}"
TARGET_RECALL="${TARGET_RECALL:-0.97}"

launch_one() {
  local session_name="$1"
  local artifact_dir="$2"
  local gamma="$3"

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
export TRISTATE_FOCAL_GAMMA='$gamma'
export CALIBRATE_TRISTATE_THRESHOLDS='1'
export TRISTATE_THRESHOLD_TARGET_RECALL='$TARGET_RECALL'
export REQUIRE_REJECT_THRESHOLD='0'
export ALLOW_BELOW_TARGET_RECALL='1'
export MIN_OBSERVATIONS_FOR_ACCEPT='1'
bash scripts/run_candidate_learning_round.sh '' '$artifact_dir' '$TRAIN_GPU' '$DATASET_SPLIT' | tee '/tmp/${session_name}.out'
"
}

launch_one "tri_focal_g10_0713" "$ROOT/eval_logs/candidate_learning_round2_tristate_focal_g10" "1.0"
launch_one "tri_focal_g15_0713" "$ROOT/eval_logs/candidate_learning_round2_tristate_focal_g15" "1.5"
launch_one "tri_focal_g20_0713" "$ROOT/eval_logs/candidate_learning_round2_tristate_focal_g20" "2.0"

tmux -L "$TMUX_SOCKET" ls
