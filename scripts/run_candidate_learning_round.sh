#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CONTAINER_ROOT="/workspace/project/vlfm_gs"

if [[ $# -lt 4 ]]; then
  echo "Usage: bash scripts/run_candidate_learning_round.sh <run-dir-glob> <artifact-dir> <train-gpu> <dataset-split>" >&2
  echo "Example: bash scripts/run_candidate_learning_round.sh 'eval_logs/diagnosis_20260710/ca_oracle_track_train_*/*' eval_logs/candidate_learning_round1 3 train" >&2
  exit 1
fi

RUN_GLOB="$1"
ARTIFACT_DIR="$2"
TRAIN_GPU="$3"
DATASET_SPLIT="$4"

ARTIFACT_DIR_ABS="$(python - <<'PY' "$ARTIFACT_DIR"
from pathlib import Path
import sys
print(Path(sys.argv[1]).resolve())
PY
)"

to_container_path() {
  python - <<'PY' "$1" "$ROOT" "$CONTAINER_ROOT"
from pathlib import Path
import sys

path = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
container_root = Path(sys.argv[3])

try:
    rel = path.relative_to(root)
except ValueError as exc:
    raise SystemExit(f"path {path} is outside repo root {root}: {exc}")

print(container_root / rel)
PY
}

mkdir -p "$ARTIFACT_DIR_ABS"/collect
EXISTING_DATASET_JSONL="${EXISTING_DATASET_JSONL:-}"
EXISTING_DATASET_META="${EXISTING_DATASET_META:-}"

mapfile -t RUN_DIRS < <(python - <<'PY' "$RUN_GLOB"
import glob
import sys
for path in sorted(glob.glob(sys.argv[1])):
    print(path)
PY
)

if [[ -z "$EXISTING_DATASET_JSONL" && ${#RUN_DIRS[@]} -eq 0 ]]; then
  echo "No run dirs matched: $RUN_GLOB" >&2
  exit 1
fi

DATASET_JSONL="$ARTIFACT_DIR_ABS/candidate_dataset.jsonl"
DATASET_META="$ARTIFACT_DIR_ABS/candidate_dataset.meta.json"
if [[ -n "$EXISTING_DATASET_JSONL" ]]; then
  cp "$EXISTING_DATASET_JSONL" "$DATASET_JSONL"
  if [[ -n "$EXISTING_DATASET_META" ]]; then
    cp "$EXISTING_DATASET_META" "$DATASET_META"
  elif [[ -f "${EXISTING_DATASET_JSONL%.jsonl}.meta.json" ]]; then
    cp "${EXISTING_DATASET_JSONL%.jsonl}.meta.json" "$DATASET_META"
  fi
else
  for run_dir in "${RUN_DIRS[@]}"; do
    base="$(basename "$run_dir")"
    out_dir="$ARTIFACT_DIR_ABS/collect/$base"
    mkdir -p "$out_dir"
    PYTHONDONTWRITEBYTECODE=1 python scripts/collect_candidate_tracks.py \
      --run-dir "$run_dir" \
      --output-dir "$out_dir"
  done

  BUILD_ARGS=()
  for run_dir in "${RUN_DIRS[@]}"; do
    base="$(basename "$run_dir")"
    BUILD_ARGS+=(--input-dir "$ARTIFACT_DIR_ABS/collect/$base")
  done

  PYTHONDONTWRITEBYTECODE=1 python scripts/build_candidate_dataset.py \
    "${BUILD_ARGS[@]}" \
    --output-jsonl "$DATASET_JSONL" \
    --output-meta "$DATASET_META" \
    --drop-ambiguous
fi

TRAIN_LOG="$ARTIFACT_DIR_ABS/train.log"
EVAL_LOG="$ARTIFACT_DIR_ABS/eval.log"
CKPT_PATH="$ARTIFACT_DIR_ABS/candidate_mlp.pt"
TRAIN_REPORT="$ARTIFACT_DIR_ABS/train_report.json"
EVAL_REPORT="$ARTIFACT_DIR_ABS/eval_report_${DATASET_SPLIT}.json"
DATASET_JSONL_CONTAINER="$(to_container_path "$DATASET_JSONL")"
CKPT_PATH_CONTAINER="$(to_container_path "$CKPT_PATH")"
TRAIN_REPORT_CONTAINER="$(to_container_path "$TRAIN_REPORT")"
EVAL_REPORT_CONTAINER="$(to_container_path "$EVAL_REPORT")"
MIN_OBSERVATIONS_FOR_ACCEPT="${MIN_OBSERVATIONS_FOR_ACCEPT:-1}"
TARGET_RECALL="${TARGET_RECALL:-0.97}"
MAX_FALSE_ADMISSION_RATE="${MAX_FALSE_ADMISSION_RATE:-}"
MAX_FALSE_REJECT_RATE="${MAX_FALSE_REJECT_RATE-0.02}"
REQUIRE_REJECT_THRESHOLD="${REQUIRE_REJECT_THRESHOLD:-1}"
ALLOW_BELOW_TARGET_RECALL="${ALLOW_BELOW_TARGET_RECALL:-0}"
TARGET_MODE="${TARGET_MODE:-binary}"
TRISTATE_LABEL_MODE="${TRISTATE_LABEL_MODE:-oracle}"
TRISTATE_CLASS_BALANCE="${TRISTATE_CLASS_BALANCE:-none}"
TRISTATE_CLASS_WEIGHTS="${TRISTATE_CLASS_WEIGHTS:-}"
TRISTATE_FIRST_DEFER_WEIGHT="${TRISTATE_FIRST_DEFER_WEIGHT:-1.0}"
TRISTATE_REJECT_SAMPLE_WEIGHT="${TRISTATE_REJECT_SAMPLE_WEIGHT:-1.0}"
TRISTATE_FOCAL_GAMMA="${TRISTATE_FOCAL_GAMMA:-0.0}"
TEMPORAL_WINDOW_SIZE="${TEMPORAL_WINDOW_SIZE:-0}"
EPOCHS="${EPOCHS:-80}"
BATCH_SIZE="${BATCH_SIZE:-256}"
LR="${LR:-1e-3}"
SEED="${SEED:-100}"
CALIBRATE_TRISTATE_THRESHOLDS="${CALIBRATE_TRISTATE_THRESHOLDS:-0}"
TRISTATE_THRESHOLD_TARGET_RECALL="${TRISTATE_THRESHOLD_TARGET_RECALL:-0.97}"
THRESHOLDED_EVAL_REPORT="$ARTIFACT_DIR_ABS/eval_report_${DATASET_SPLIT}_thresholded.json"
THRESHOLDED_EVAL_REPORT_CONTAINER="$(to_container_path "$THRESHOLDED_EVAL_REPORT")"
PATCHED_CKPT_PATH="$ARTIFACT_DIR_ABS/candidate_mlp_thresholded.pt"
PATCHED_CKPT_PATH_CONTAINER="$(to_container_path "$PATCHED_CKPT_PATH")"

TRAIN_CMD=(
  python scripts/train_candidate_verifier.py
  --dataset-jsonl "$DATASET_JSONL_CONTAINER"
  --output-ckpt "$CKPT_PATH_CONTAINER"
  --output-report "$TRAIN_REPORT_CONTAINER"
  --target-mode "$TARGET_MODE"
  --tristate-label-mode "$TRISTATE_LABEL_MODE"
  --tristate-class-balance "$TRISTATE_CLASS_BALANCE"
  --tristate-class-weights "$TRISTATE_CLASS_WEIGHTS"
  --tristate-first-defer-weight "$TRISTATE_FIRST_DEFER_WEIGHT"
  --tristate-reject-sample-weight "$TRISTATE_REJECT_SAMPLE_WEIGHT"
  --tristate-focal-gamma "$TRISTATE_FOCAL_GAMMA"
  --temporal-window-size "$TEMPORAL_WINDOW_SIZE"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --lr "$LR"
  --seed "$SEED"
  --min-observations-for-accept "$MIN_OBSERVATIONS_FOR_ACCEPT"
  --target-recall "$TARGET_RECALL"
)

if [[ -n "$MAX_FALSE_ADMISSION_RATE" ]]; then
  TRAIN_CMD+=(--max-false-admission-rate "$MAX_FALSE_ADMISSION_RATE")
fi

if [[ -n "$MAX_FALSE_REJECT_RATE" ]]; then
  TRAIN_CMD+=(--max-false-reject-rate "$MAX_FALSE_REJECT_RATE")
fi

if [[ "$REQUIRE_REJECT_THRESHOLD" == "1" ]]; then
  TRAIN_CMD+=(--require-reject-threshold)
fi

if [[ "$ALLOW_BELOW_TARGET_RECALL" == "1" ]]; then
  TRAIN_CMD+=(--allow-below-target-recall)
fi

docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
  -e VLFM_WORKDIR="$CONTAINER_ROOT" \
  -e PYTHONPATH="$CONTAINER_ROOT" \
  -e CUDA_VISIBLE_DEVICES="$TRAIN_GPU" \
  -e NUMBA_DISABLE_JIT=1 \
  vlfm -lc "
cd '$CONTAINER_ROOT' && \
$(printf '%q ' "${TRAIN_CMD[@]}")
" > "$TRAIN_LOG" 2>&1

docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
  -e VLFM_WORKDIR="$CONTAINER_ROOT" \
  -e PYTHONPATH="$CONTAINER_ROOT" \
  -e CUDA_VISIBLE_DEVICES="$TRAIN_GPU" \
  -e NUMBA_DISABLE_JIT=1 \
  vlfm -lc "
cd '$CONTAINER_ROOT' && \
python scripts/eval_candidate_verifier.py \
  --dataset-jsonl '$DATASET_JSONL_CONTAINER' \
  --checkpoint '$CKPT_PATH_CONTAINER' \
  --output-json '$EVAL_REPORT_CONTAINER' \
  --min-observations-for-accept '$MIN_OBSERVATIONS_FOR_ACCEPT' \
  --split '$DATASET_SPLIT'
" > "$EVAL_LOG" 2>&1

if [[ "$CALIBRATE_TRISTATE_THRESHOLDS" == "1" && "$TARGET_MODE" == "tristate" ]]; then
  THRESH_LOG="$ARTIFACT_DIR_ABS/eval_thresholded.log"
  docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
    -e VLFM_WORKDIR="$CONTAINER_ROOT" \
    -e PYTHONPATH="$CONTAINER_ROOT" \
    -e CUDA_VISIBLE_DEVICES="$TRAIN_GPU" \
    -e NUMBA_DISABLE_JIT=1 \
    vlfm -lc "
cd '$CONTAINER_ROOT' && \
python scripts/eval_candidate_verifier.py \
  --dataset-jsonl '$DATASET_JSONL_CONTAINER' \
  --checkpoint '$CKPT_PATH_CONTAINER' \
  --output-json '$THRESHOLDED_EVAL_REPORT_CONTAINER' \
  --min-observations-for-accept '$MIN_OBSERVATIONS_FOR_ACCEPT' \
  --split '$DATASET_SPLIT' \
  --calibrate-tristate-thresholds \
  --target-recall '$TRISTATE_THRESHOLD_TARGET_RECALL' \
  --allow-below-target-recall
" > "$THRESH_LOG" 2>&1

  PATCH_LOG="$ARTIFACT_DIR_ABS/patch_thresholded.log"
  docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
    -e VLFM_WORKDIR="$CONTAINER_ROOT" \
    -e PYTHONPATH="$CONTAINER_ROOT" \
    -e CUDA_VISIBLE_DEVICES="$TRAIN_GPU" \
    -e NUMBA_DISABLE_JIT=1 \
    vlfm -lc "
cd '$CONTAINER_ROOT' && \
python scripts/patch_candidate_checkpoint_thresholds.py \
  --input-ckpt '$CKPT_PATH_CONTAINER' \
  --threshold-report-json '$THRESHOLDED_EVAL_REPORT_CONTAINER' \
  --output-ckpt '$PATCHED_CKPT_PATH_CONTAINER'
" > "$PATCH_LOG" 2>&1
fi

echo "$ARTIFACT_DIR_ABS"
