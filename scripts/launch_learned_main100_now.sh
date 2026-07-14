#!/usr/bin/env bash
# 立即 4 卡并行 learned main100（不等 GPU 空闲）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/lib_require_sjm.sh"

TMUX_SOCKET="${TMUX_SOCKET:-ca_learned_main100}"
MANIFEST_DIR="${MANIFEST_DIR:-$ROOT/eval_manifests/learned_main100}"
LABEL_PREFIX="${LABEL_PREFIX:-ca_learned_main100}"
SESSION_PREFIX="${SESSION_PREFIX:-ca_learned_main100}"
MODE="${MODE:-learned}"
CKPT="${CKPT:-$ROOT/eval_logs/candidate_learning_round1/candidate_mlp.pt}"
GPU_LIST="${GPU_LIST:-0,1,2,3}"
GPU_UTIL_MAX="${GPU_UTIL_MAX:-100}"
POLL_SECONDS="${POLL_SECONDS:-10}"
IMMEDIATE="${IMMEDIATE:-1}"

if [[ -z "${MODEL_CKPT:-}" ]]; then
  case "$CKPT" in
    "$ROOT"/*)
      MODEL_CKPT="/workspace/project/vlfm_gs/${CKPT#$ROOT/}"
      ;;
    *)
      echo "CKPT 必须位于仓库内，或显式提供 MODEL_CKPT: $CKPT" >&2
      exit 1
      ;;
  esac
fi

export VLFM_CACHE="${VLFM_CACHE:-/home/sjm/.cache/vlfm-docker}"
export HM3D_SCENES="${HM3D_SCENES:-/home/sjm/Habitat/habitat-lab/data/scene_datasets/hm3d_v0.2}"
export HM3D_RAW="${HM3D_RAW:-/home/sjm/Habitat/dataset/HM3D}"
export OBJECTNAV_DATA="${OBJECTNAV_DATA:-/home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v2}"
export OBJECTNAV_V1_DATA="${OBJECTNAV_V1_DATA:-/home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v1}"

# 清理已结束的旧队列
for sock in ca_candidate_train ca_learned_main100; do
  for s in ca_train_oracle_gpu0_00 ca_train_oracle_gpu1_01 ca_train_oracle_gpu2_02 ca_train_oracle_gpu3_03 \
           ca_train_learn_watch ca_learned_main100_gpu3 \
           ca_learned_main100_gpu0_00 ca_learned_main100_gpu1_01 ca_learned_main100_gpu2_02 ca_learned_main100_gpu3_03; do
    tmux -L "$sock" kill-session -t "$s" 2>/dev/null || true
  done
done

python3 scripts/build_main100_shard_manifests.py

# VLM 必须在线
ready="$(python3 - <<'PY'
import socket
print(sum(1 for p in (12181,12182,12183,12184) if socket.socket().connect_ex(("127.0.0.1", p)) == 0))
PY
)"
if [[ "$ready" != "4" ]]; then
  echo "[learned] VLM 未就绪 ($ready/4)，启动 vlm_servers..."
  if ! tmux has-session -t vlm_servers_26531 2>/dev/null && ! tmux has-session -t vlm_servers 2>/dev/null; then
    tmux new-session -d -s vlm_servers \
      "cd '$ROOT' && docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 vlfm -lc 'bash docker/launch_vlm_servers.sh' 2>&1 | tee /tmp/vlm_servers.log"
  fi
  for i in $(seq 1 60); do
    ready="$(python3 - <<'PY'
import socket
print(sum(1 for p in (12181,12182,12183,12184) if socket.socket().connect_ex(("127.0.0.1", p)) == 0))
PY
)"
    [[ "$ready" == "4" ]] && break
    sleep 5
  done
  [[ "$ready" == "4" ]] || { echo "VLM 启动超时" >&2; exit 1; }
fi

[[ -f "$CKPT" ]] || { echo "缺少 checkpoint: $CKPT" >&2; exit 1; }

echo "[learned] 4×25ep 并行 main100，IMMEDIATE=$IMMEDIATE"
MODEL_CKPT="$MODEL_CKPT" \
IMMEDIATE="$IMMEDIATE" GPU_UTIL_MAX="$GPU_UTIL_MAX" GPU_LIST="$GPU_LIST" POLL_SECONDS="$POLL_SECONDS" \
  TMUX_SOCKET="$TMUX_SOCKET" MANIFEST_DIR="$MANIFEST_DIR" LABEL_PREFIX="$LABEL_PREFIX" \
  SESSION_PREFIX="$SESSION_PREFIX" MODE="$MODE" \
  bash scripts/launch_candidate_train_oracle_tmux.sh

echo
echo "监控: tmux -L $TMUX_SOCKET ls"
echo "日志: tail -f /tmp/${SESSION_PREFIX}_gpu0_00.log"
