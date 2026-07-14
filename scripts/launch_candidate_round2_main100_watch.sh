#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMUX_SOCKET="${TMUX_SOCKET:-ca_candidate_round2_post}"
SESSION_NAME="${SESSION_NAME:-ca_r2_main100_watch}"
POLL_SECONDS="${POLL_SECONDS:-600}"
ARTIFACT_DIR="${ARTIFACT_DIR:-$ROOT/eval_logs/candidate_learning_round2_val}"
CKPT_PATH="${CKPT_PATH:-$ARTIFACT_DIR/candidate_mlp.pt}"
MODE="${MODE:-learned}"
MAIN100_SOCKET="${MAIN100_SOCKET:-ca_learned_round2_main100}"
LABEL_PREFIX="${LABEL_PREFIX:-ca_learned_round2_main100}"
SESSION_PREFIX="${SESSION_PREFIX:-ca_learned_round2_main100}"
GPU_LIST="${GPU_LIST:-0,1,2,3}"
GPU_UTIL_MAX="${GPU_UTIL_MAX:-40}"
MAIN100_POLL_SECONDS="${MAIN100_POLL_SECONDS:-600}"
IMMEDIATE="${IMMEDIATE:-0}"
MODEL_CKPT="${MODEL_CKPT:-/workspace/project/vlfm_gs/${CKPT_PATH#$ROOT/}}"

tmux -L "$TMUX_SOCKET" kill-session -t "$SESSION_NAME" 2>/dev/null || true

tmux -L "$TMUX_SOCKET" new-session -d -s "$SESSION_NAME" bash -lc "
set -euo pipefail
cd '$ROOT'
log_file='/tmp/${SESSION_NAME}.log'
echo '[wait] round2 main100 watcher started' | tee \"\$log_file\"
while true; do
  ts=\$(date --iso-8601=seconds)
  if [[ -f '$CKPT_PATH' ]]; then
    echo \"[\$ts] checkpoint ready: $CKPT_PATH\" | tee -a \"\$log_file\"
    break
  fi
  echo \"[\$ts] waiting checkpoint: $CKPT_PATH\" >> \"\$log_file\"
  sleep '$POLL_SECONDS'
done

CKPT='$CKPT_PATH' \
MODEL_CKPT='$MODEL_CKPT' \
TMUX_SOCKET='$MAIN100_SOCKET' \
LABEL_PREFIX='$LABEL_PREFIX' \
SESSION_PREFIX='$SESSION_PREFIX' \
MODE='$MODE' \
GPU_LIST='$GPU_LIST' \
GPU_UTIL_MAX='$GPU_UTIL_MAX' \
POLL_SECONDS='$MAIN100_POLL_SECONDS' \
IMMEDIATE='$IMMEDIATE' \
bash scripts/launch_learned_main100_now.sh >> \"\$log_file\" 2>&1
"

tmux -L "$TMUX_SOCKET" ls
