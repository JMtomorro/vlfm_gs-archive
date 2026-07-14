#!/usr/bin/env bash
# 串行跑 sequence GRU focal g10→g15→g20（train + eval + thresholded eval）
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONTAINER_ROOT="/workspace/project/vlfm_gs"
TRAIN_GPU="${TRAIN_GPU:-3}"
DATASET_JSONL="${DATASET_JSONL:-$ROOT/eval_logs/candidate_learning_round2_tristate_base/candidate_dataset.jsonl}"
TARGET_RECALL="${TARGET_RECALL:-0.97}"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

to_container_path() {
  python3 - <<'PY' "$1" "$ROOT" "$CONTAINER_ROOT"
from pathlib import Path
import sys
path = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
print(Path(sys.argv[3]) / path.relative_to(root))
PY
}

DATASET_JSONL_CONTAINER="$(to_container_path "$DATASET_JSONL")"
THREAD_ENV=(
  -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1
  -e OPENBLAS_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1
)

run_one() {
  local artifact_dir="$1" gamma="$2"
  local artifact_dir_container
  artifact_dir_container="$(to_container_path "$artifact_dir")"
  mkdir -p "$artifact_dir"
  rm -f "$artifact_dir/train.progress"

  echo "[$(date '+%H:%M:%S')] === train gamma=$gamma ==="
  docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
    -e VLFM_WORKDIR="$CONTAINER_ROOT" -e PYTHONPATH="$CONTAINER_ROOT" \
    -e CUDA_VISIBLE_DEVICES="$TRAIN_GPU" -e NUMBA_DISABLE_JIT=1 \
    "${THREAD_ENV[@]}" vlfm -lc "
cd '$CONTAINER_ROOT' && python scripts/train_candidate_sequence_verifier.py \
  --dataset-jsonl '$DATASET_JSONL_CONTAINER' \
  --output-ckpt '$artifact_dir_container/candidate_sequence_gru.pt' \
  --output-report '$artifact_dir_container/train_report.json' \
  --tristate-label-mode oracle --tristate-class-balance none \
  --tristate-focal-gamma '$gamma' --epochs 80 --batch-size 256 --lr 1e-3 --seed 100 \
  --min-observations-for-accept 1
" 2>&1 | tee "$artifact_dir/train.log"

  echo "[$(date '+%H:%M:%S')] === eval gamma=$gamma ==="
  docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
    -e VLFM_WORKDIR="$CONTAINER_ROOT" -e PYTHONPATH="$CONTAINER_ROOT" \
    -e CUDA_VISIBLE_DEVICES="$TRAIN_GPU" -e NUMBA_DISABLE_JIT=1 \
    "${THREAD_ENV[@]}" vlfm -lc "
cd '$CONTAINER_ROOT' && python scripts/eval_candidate_sequence_verifier.py \
  --dataset-jsonl '$DATASET_JSONL_CONTAINER' \
  --checkpoint '$artifact_dir_container/candidate_sequence_gru.pt' \
  --output-json '$artifact_dir_container/eval_report_val.json' \
  --split val --min-observations-for-accept 1
" > "$artifact_dir/eval.log" 2>&1

  docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
    -e VLFM_WORKDIR="$CONTAINER_ROOT" -e PYTHONPATH="$CONTAINER_ROOT" \
    -e CUDA_VISIBLE_DEVICES="$TRAIN_GPU" -e NUMBA_DISABLE_JIT=1 \
    "${THREAD_ENV[@]}" vlfm -lc "
cd '$CONTAINER_ROOT' && python scripts/eval_candidate_sequence_verifier.py \
  --dataset-jsonl '$DATASET_JSONL_CONTAINER' \
  --checkpoint '$artifact_dir_container/candidate_sequence_gru.pt' \
  --output-json '$artifact_dir_container/eval_report_val_thresholded.json' \
  --split val --min-observations-for-accept 1 \
  --calibrate-tristate-thresholds --target-recall '$TARGET_RECALL' --allow-below-target-recall
" > "$artifact_dir/eval_thresholded.log" 2>&1

  echo "[$(date '+%H:%M:%S')] === DONE gamma=$gamma ==="
}

run_one "$ROOT/eval_logs/candidate_learning_round2_sequence_tristate_focal_g10" "1.0"
run_one "$ROOT/eval_logs/candidate_learning_round2_sequence_tristate_focal_g15" "1.5"
run_one "$ROOT/eval_logs/candidate_learning_round2_sequence_tristate_focal_g20" "2.0"
echo "[all done] $(date '+%H:%M:%S')"
