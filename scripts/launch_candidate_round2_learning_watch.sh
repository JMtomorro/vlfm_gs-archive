#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMUX_SOCKET="${TMUX_SOCKET:-ca_candidate_round2_val}"
SESSION_NAME="${SESSION_NAME:-ca_r2_learn_watch}"
ARTIFACT_DIR="${ARTIFACT_DIR:-$ROOT/eval_logs/candidate_learning_round2_val}"
TRAIN_GPU="${TRAIN_GPU:-3}"
DATASET_SPLIT="${DATASET_SPLIT:-val}"
POLL_SECONDS="${POLL_SECONDS:-120}"
LABEL_PREFIX="${LABEL_PREFIX:-ca_oracle_track_train_round2_val}"
RUN_GLOB="${RUN_GLOB:-eval_logs/diagnosis_20260710/${LABEL_PREFIX}_*/*}"
MAX_FALSE_ADMISSION_RATE="${MAX_FALSE_ADMISSION_RATE:-}"
MAX_FALSE_REJECT_RATE="${MAX_FALSE_REJECT_RATE:-0.02}"
REQUIRE_REJECT_THRESHOLD="${REQUIRE_REJECT_THRESHOLD:-1}"
EXPECTED_COUNT="${EXPECTED_COUNT:-8}"

tmux -L "$TMUX_SOCKET" kill-session -t "$SESSION_NAME" 2>/dev/null || true

tmux -L "$TMUX_SOCKET" new-session -d -s "$SESSION_NAME" bash -lc "
set -euo pipefail
cd '$ROOT'
log_file='/tmp/${SESSION_NAME}.log'
echo '[wait] round2 learning watcher started' | tee \"\$log_file\"
while true; do
  count=\$(find '$ROOT/eval_logs/diagnosis_20260710' -maxdepth 1 -type d -name '${LABEL_PREFIX}_*' | wc -l)
  # Layout is diagnosis_root/label_dir/run_dir/{DONE,FAILED}, so marker files sit at depth 3.
  done_count=\$(find '$ROOT/eval_logs/diagnosis_20260710' -mindepth 3 -maxdepth 3 -type f -path '*/${LABEL_PREFIX}_*/*/DONE' 2>/dev/null | wc -l)
  fail_count=\$(find '$ROOT/eval_logs/diagnosis_20260710' -mindepth 3 -maxdepth 3 -type f -path '*/${LABEL_PREFIX}_*/*/FAILED' 2>/dev/null | wc -l)
  ts=\$(date --iso-8601=seconds)
  echo \"[\$ts] expected=$EXPECTED_COUNT count=\$count done=\$done_count failed=\$fail_count\" >> \"\$log_file\"
  if [[ \$fail_count -gt 0 ]]; then
    echo \"[\$ts] abort: round2 shard failure detected\" | tee -a \"\$log_file\"
    exit 1
  fi
  if [[ \$count -ge '$EXPECTED_COUNT' && \$done_count -ge '$EXPECTED_COUNT' ]]; then
    break
  fi
  sleep '$POLL_SECONDS'
done

MAX_FALSE_ADMISSION_RATE='$MAX_FALSE_ADMISSION_RATE' \
MAX_FALSE_REJECT_RATE='$MAX_FALSE_REJECT_RATE' \
REQUIRE_REJECT_THRESHOLD='$REQUIRE_REJECT_THRESHOLD' \
bash scripts/run_candidate_learning_round.sh \
  '$RUN_GLOB' \
  '$ARTIFACT_DIR' \
  '$TRAIN_GPU' \
  '$DATASET_SPLIT' >> \"\$log_file\" 2>&1
"

tmux -L "$TMUX_SOCKET" ls
