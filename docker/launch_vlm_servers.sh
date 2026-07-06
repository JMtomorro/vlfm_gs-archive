#!/usr/bin/env bash
# Docker-friendly VLM launcher (no tmux). Starts 4 Flask servers in background.
# Pin each model to a separate GPU by default (0-3).
set -euo pipefail

VLFM_WORKDIR="${VLFM_WORKDIR:-/workspace/vlfm}"
cd "${VLFM_WORKDIR}"

export VLFM_PYTHON=${VLFM_PYTHON:-/opt/conda/envs/vlfm/bin/python}
export MOBILE_SAM_CHECKPOINT=${MOBILE_SAM_CHECKPOINT:-data/mobile_sam.pt}
export GROUNDING_DINO_CONFIG=${GROUNDING_DINO_CONFIG:-}
export GROUNDING_DINO_WEIGHTS=${GROUNDING_DINO_WEIGHTS:-data/groundingdino_swint_ogc.pth}
export CLASSES_PATH=${CLASSES_PATH:-vlfm/vlm/classes.txt}
export GROUNDING_DINO_PORT=${GROUNDING_DINO_PORT:-12181}
export BLIP2ITM_PORT=${BLIP2ITM_PORT:-12182}
export SAM_PORT=${SAM_PORT:-12183}
export YOLOV7_PORT=${YOLOV7_PORT:-12184}

# One model per GPU (override via docker/.env)
VLM_GPU_GDINO=${VLM_GPU_GDINO:-0}
VLM_GPU_ITM=${VLM_GPU_ITM:-1}
VLM_GPU_SAM=${VLM_GPU_SAM:-2}
VLM_GPU_YOLO=${VLM_GPU_YOLO:-3}

PIDS=()

cleanup() {
    echo "Stopping VLM servers..."
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT INT TERM

echo "Starting GroundingDINO on :${GROUNDING_DINO_PORT} (GPU ${VLM_GPU_GDINO})"
CUDA_VISIBLE_DEVICES="${VLM_GPU_GDINO}" "${VLFM_PYTHON}" -m vlfm.vlm.grounding_dino --port "${GROUNDING_DINO_PORT}" &
PIDS+=($!)

echo "Starting BLIP2-ITM on :${BLIP2ITM_PORT} (GPU ${VLM_GPU_ITM})"
CUDA_VISIBLE_DEVICES="${VLM_GPU_ITM}" "${VLFM_PYTHON}" -m vlfm.vlm.blip2itm --port "${BLIP2ITM_PORT}" &
PIDS+=($!)

echo "Starting MobileSAM on :${SAM_PORT} (GPU ${VLM_GPU_SAM})"
CUDA_VISIBLE_DEVICES="${VLM_GPU_SAM}" "${VLFM_PYTHON}" -m vlfm.vlm.sam --port "${SAM_PORT}" &
PIDS+=($!)

echo "Starting YOLOv7 on :${YOLOV7_PORT} (GPU ${VLM_GPU_YOLO})"
CUDA_VISIBLE_DEVICES="${VLM_GPU_YOLO}" "${VLFM_PYTHON}" -m vlfm.vlm.yolov7 --port "${YOLOV7_PORT}" &
PIDS+=($!)

echo "Waiting up to ~90s for models to load. Press Ctrl+C to stop all servers."
wait
