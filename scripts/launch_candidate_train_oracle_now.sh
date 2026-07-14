#!/usr/bin/env bash
# 不等 GPU 空闲，立刻启动 4 路 oracle_track 训练采样
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/lib_require_sjm.sh"

TMUX_SOCKET="${TMUX_SOCKET:-ca_candidate_train}"
MANIFEST_DIR="${MANIFEST_DIR:-$ROOT/eval_manifests/candidate_train_val}"
LABEL_PREFIX="${LABEL_PREFIX:-ca_oracle_track_train_val}"
for s in ca_train_oracle_gpu0_00 ca_train_oracle_gpu1_01 ca_train_oracle_gpu2_02 ca_train_oracle_gpu3_03; do
  tmux -L "$TMUX_SOCKET" kill-session -t "$s" 2>/dev/null || true
  : > "/tmp/${s}.log" 2>/dev/null || true
done

echo "[now] 立即启动 oracle_track 采样（与现有 GPU 任务共享算力，会变慢）"
IMMEDIATE=1 GPU_UTIL_MAX=100 bash scripts/launch_candidate_train_oracle_tmux.sh
echo
echo "监控: bash scripts/watch_train_progress.sh"
