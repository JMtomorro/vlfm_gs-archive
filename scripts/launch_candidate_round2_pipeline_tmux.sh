#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/lib_require_sjm.sh"

ROUND2_SOCKET="${ROUND2_SOCKET:-ca_candidate_round2_val}"
POST_SOCKET="${POST_SOCKET:-ca_candidate_round2_post}"
POLL_SECONDS="${POLL_SECONDS:-600}"
GPU_LIST="${GPU_LIST:-0,1,2,3}"
GPU_UTIL_MAX="${GPU_UTIL_MAX:-40}"
TRAIN_GPU="${TRAIN_GPU:-3}"
TRAIN_GPU_UTIL_MAX="${TRAIN_GPU_UTIL_MAX:-40}"
ORACLE_IMMEDIATE="${ORACLE_IMMEDIATE:-0}"
MAIN100_IMMEDIATE="${MAIN100_IMMEDIATE:-0}"
SCENE_TOKENS="${SCENE_TOKENS:-4ok3usBNeis,6s7QHgap2fW,DYehNKdT76V,Dd4bFSTQ8gi,QaLdnwvtxbs,TEEsavR23oF,bxsVRursffK,cvZr5TUy5C5}"
ARTIFACT_DIR="${ARTIFACT_DIR:-$ROOT/eval_logs/candidate_learning_round2_val}"
MODEL_CKPT="${MODEL_CKPT:-$ARTIFACT_DIR/candidate_mlp.pt}"
MAX_FALSE_REJECT_RATE="${MAX_FALSE_REJECT_RATE:-0.02}"
MAX_FALSE_ADMISSION_RATE="${MAX_FALSE_ADMISSION_RATE:-}"
REQUIRE_REJECT_THRESHOLD="${REQUIRE_REJECT_THRESHOLD:-1}"

ready="$(python3 - <<'PY'
import socket
print(sum(1 for p in (12181, 12182, 12183, 12184) if socket.socket().connect_ex(("127.0.0.1", p)) == 0))
PY
)"
if [[ "$ready" != "4" ]]; then
  echo "[round2] VLM 未就绪 ($ready/4)，尝试拉起 tmux 服务..."
  if ! tmux has-session -t vlm_servers_26531 2>/dev/null && ! tmux has-session -t vlm_servers 2>/dev/null; then
    tmux new-session -d -s vlm_servers \
      "cd '$ROOT' && docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 vlfm -lc 'bash docker/launch_vlm_servers.sh' 2>&1 | tee /tmp/vlm_servers.log"
  fi
fi

IMMEDIATE="$ORACLE_IMMEDIATE" \
GPU_LIST="$GPU_LIST" \
GPU_UTIL_MAX="$GPU_UTIL_MAX" \
POLL_SECONDS="$POLL_SECONDS" \
TMUX_SOCKET="$ROUND2_SOCKET" \
SCENE_TOKENS="$SCENE_TOKENS" \
bash scripts/launch_candidate_round2_train_now.sh

TMUX_SOCKET="$ROUND2_SOCKET" \
POLL_SECONDS="$POLL_SECONDS" \
TRAIN_GPU="$TRAIN_GPU" \
GPU_UTIL_MAX="$TRAIN_GPU_UTIL_MAX" \
ARTIFACT_DIR="$ARTIFACT_DIR" \
RUN_GLOB='eval_logs/diagnosis_20260710/ca_oracle_track_train_round2_val_*/*' \
MAX_FALSE_ADMISSION_RATE="$MAX_FALSE_ADMISSION_RATE" \
MAX_FALSE_REJECT_RATE="$MAX_FALSE_REJECT_RATE" \
REQUIRE_REJECT_THRESHOLD="$REQUIRE_REJECT_THRESHOLD" \
bash scripts/launch_candidate_round2_learning_watch.sh

TMUX_SOCKET="$POST_SOCKET" \
POLL_SECONDS="$POLL_SECONDS" \
ARTIFACT_DIR="$ARTIFACT_DIR" \
CKPT_PATH="$MODEL_CKPT" \
MAIN100_SOCKET="ca_learned_round2_main100" \
LABEL_PREFIX="ca_learned_round2_main100" \
SESSION_PREFIX="ca_learned_round2_main100" \
GPU_LIST="$GPU_LIST" \
GPU_UTIL_MAX="$GPU_UTIL_MAX" \
MAIN100_POLL_SECONDS="$POLL_SECONDS" \
IMMEDIATE="$MAIN100_IMMEDIATE" \
MODE="learned" \
bash scripts/launch_candidate_round2_main100_watch.sh

echo
echo "[round2] queued:"
echo "  oracle/train socket: $ROUND2_SOCKET"
echo "  post/main100 socket: $POST_SOCKET"
echo "  scenes: $SCENE_TOKENS"
