#!/usr/bin/env bash
# 直接四卡启动 round2 oracle 采样（不等 GPU 空闲）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/lib_require_sjm.sh"

OUT_DIR="${OUT_DIR:-$ROOT/eval_manifests/candidate_train_round2}"
DATASET_DIR="${DATASET_DIR:-/home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v1/val}"
MANIFEST_PREFIX="${MANIFEST_PREFIX:-hm3d_val_round2_ca}"
NUM_SCENES="${NUM_SCENES:-8}"
EPISODES_PER_SCENE="${EPISODES_PER_SCENE:-25}"
SEED="${SEED:-100}"
TMUX_SOCKET="${TMUX_SOCKET:-ca_candidate_round2_val}"
LABEL_PREFIX="${LABEL_PREFIX:-ca_oracle_track_train_round2_val}"
SCENE_TOKENS="${SCENE_TOKENS:-}"
SESSION_PREFIX="${SESSION_PREFIX:-ca_r2_oracle}"
GPU_LIST="${GPU_LIST:-0,1,2,3}"
GPU_UTIL_MAX="${GPU_UTIL_MAX:-100}"
POLL_SECONDS="${POLL_SECONDS:-10}"
IMMEDIATE="${IMMEDIATE:-1}"
MANIFEST_PATTERN="${MANIFEST_PATTERN:-${MANIFEST_PREFIX}.*_scene[0-9][0-9].*\\.json$}"

BUILD_CMD=(
  python scripts/build_candidate_training_manifests.py
  --dataset-dir "$DATASET_DIR"
  --output-dir "$OUT_DIR"
  --manifest-prefix "$MANIFEST_PREFIX"
  --num-scenes "$NUM_SCENES"
  --episodes-per-scene "$EPISODES_PER_SCENE"
  --seed "$SEED"
  --skip-combined
)

if [[ -n "$SCENE_TOKENS" ]]; then
  IFS=',' read -r -a TOKENS <<< "$SCENE_TOKENS"
  for token in "${TOKENS[@]}"; do
    BUILD_CMD+=(--scene-token "$token")
  done
fi

PYTHONDONTWRITEBYTECODE=1 "${BUILD_CMD[@]}"

for sess in $(tmux -L "$TMUX_SOCKET" ls 2>/dev/null | cut -d: -f1); do
  tmux -L "$TMUX_SOCKET" kill-session -t "$sess" 2>/dev/null || true
done

MANIFEST_DIR="$OUT_DIR" \
TMUX_SOCKET="$TMUX_SOCKET" \
SESSION_PREFIX="$SESSION_PREFIX" \
LABEL_PREFIX="$LABEL_PREFIX" \
MANIFEST_PATTERN="$MANIFEST_PATTERN" \
GPU_LIST="$GPU_LIST" \
GPU_UTIL_MAX="$GPU_UTIL_MAX" \
POLL_SECONDS="$POLL_SECONDS" \
IMMEDIATE="$IMMEDIATE" \
SEED="$SEED" \
bash scripts/launch_candidate_train_oracle_tmux.sh

echo
echo "round2 manifests: $OUT_DIR"
echo "watch: tmux -L $TMUX_SOCKET ls"
