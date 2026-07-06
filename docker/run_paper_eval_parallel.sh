#!/usr/bin/env bash
# Run paper val eval on 4 GPUs in parallel (split 20 scenes -> 4 workers x 5 scenes).
# Prerequisite: bash docker/run_vlm_servers_host.sh (VLM on GPUs 0-3).
#
# Usage:
#   bash docker/run_paper_eval_parallel.sh
# Logs: eval_logs/worker_0.log ... worker_3.log
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

NUM_WORKERS="${VLFM_EVAL_WORKERS:-4}"
LOG_DIR="${ROOT}/eval_logs"
mkdir -p "$LOG_DIR"
rm -f "${LOG_DIR}"/worker_*.progress "${LOG_DIR}"/worker_*.log

build_scene_json() {
  python3 -c 'import json,sys; print(json.dumps(sys.argv[1:]))' "$@"
}

# v1 episode shards use scene suffix only (e.g. TEEsavR23oF.json.gz), NOT 00800-TEEsavR23oF
if [[ -f docker/.env ]]; then
  OBJECTNAV_V1_DATA="$(grep -E '^OBJECTNAV_V1_DATA=' docker/.env | cut -d= -f2- | tr -d '"' || true)"
fi
OBJECTNAV_V1_DATA="${OBJECTNAV_V1_DATA:-/home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v1}"
V1_CONTENT_DIR="${OBJECTNAV_V1_DATA}/val/content"
if [[ ! -d "$V1_CONTENT_DIR" ]]; then
  echo "Missing v1 episode shards: ${V1_CONTENT_DIR}"
  exit 1
fi
mapfile -t ALL_SCENES < <(find "$V1_CONTENT_DIR" -maxdepth 1 -name '*.json.gz' -printf '%f\n' | sed 's/\.json\.gz$//' | sort)
if [[ "${#ALL_SCENES[@]}" -lt "$NUM_WORKERS" ]]; then
  echo "Need at least ${NUM_WORKERS} scenes in ${V1_CONTENT_DIR}, found ${#ALL_SCENES[@]}"
  exit 1
fi
PER_GROUP=$(( (${#ALL_SCENES[@]} + NUM_WORKERS - 1) / NUM_WORKERS ))
SCENE_GROUPS=()
for ((i=0; i<NUM_WORKERS; i++)); do
  start=$((i * PER_GROUP))
  slice=("${ALL_SCENES[@]:start:PER_GROUP}")
  SCENE_GROUPS+=("$(build_scene_json "${slice[@]}")")
done
echo "Discovered ${#ALL_SCENES[@]} v1 val scenes from ${V1_CONTENT_DIR}"

MONITOR_PID=""
WORKER_PIDS=()

cleanup_eval() {
  echo ""
  echo "[vlfm] Stopping eval workers and monitor (Ctrl+C)..."
  if [[ -n "${MONITOR_PID:-}" ]]; then
    kill "${MONITOR_PID}" 2>/dev/null || true
    wait "${MONITOR_PID}" 2>/dev/null || true
  fi
  for pid in "${WORKER_PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
  bash "$ROOT/docker/stop_eval.sh" || bash "$ROOT/docker/stop_eval.sh" --sudo || true
}

trap cleanup_eval INT TERM

if ! bash docker/check_vlm_servers.sh; then
  exit 1
fi

echo "Starting ${NUM_WORKERS} parallel eval workers (habitat sim on GPU 0-3)."
echo "Expected wall time: ~8-12h (vs ~30-40h single-GPU). VLM shared across workers."
echo "Logs: ${LOG_DIR}/worker_*.log"

CONTAINER_WORKDIR="${VLFM_CONTAINER_WORKDIR:-/workspace/project/vlfm_gs}"
PIDS=()
for ((i=0; i<NUM_WORKERS; i++)); do
  scenes="${SCENE_GROUPS[$i]}"
  log="${LOG_DIR}/worker_${i}.log"
  progress="${LOG_DIR}/worker_${i}.progress"
  gpu="${i}"
  echo "  worker ${i}: GPU ${gpu}, scenes ${scenes}"
  docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm \
    -e CUDA_VISIBLE_DEVICES="${gpu}" \
    -e VLFM_EVAL_PROGRESS_FILE="${CONTAINER_WORKDIR}/eval_logs/worker_${i}.progress" \
    vlfm bash -lc "
cd \"\${VLFM_WORKDIR:-${CONTAINER_WORKDIR}}\" && python -m vlfm.run \
  habitat_baselines.evaluate=True \
  habitat_baselines.eval.split=val \
  habitat_baselines.test_episode_count=-1 \
  habitat_baselines.num_environments=1 \
  habitat_baselines.load_resume_state_config=False \
  habitat_baselines.torch_gpu_id=0 \
  habitat.simulator.habitat_sim_v0.gpu_device_id=0 \
  'habitat.dataset.content_scenes=${scenes}'
" >"$log" 2>&1 &
  WORKER_PIDS+=($!)
done

echo "Workers started. Tail logs: tail -f ${LOG_DIR}/worker_0.log"
echo "Stop eval only: bash docker/stop_eval.sh   (keeps VLM running)"
echo "Aggregate progress (Ctrl+C stops all workers):"
python3 docker/monitor_eval_progress.py --dir "$LOG_DIR" --wait-pids "${WORKER_PIDS[@]}" &
MONITOR_PID=$!

echo "Waiting for all workers (Ctrl+C to stop)..."

FAIL=0
for ((i=0; i<${#WORKER_PIDS[@]}; i++)); do
  if wait "${WORKER_PIDS[$i]}"; then
    echo "worker ${i}: done"
  else
    echo "worker ${i}: FAILED (see ${LOG_DIR}/worker_${i}.log)"
    FAIL=1
  fi
done

trap - INT TERM
wait "$MONITOR_PID" 2>/dev/null || FAIL=1

if [[ "$FAIL" -ne 0 ]]; then
  echo "--- Last errors from worker logs ---"
  grep -h "Error\|Traceback\|ReadonlyConfig" "${LOG_DIR}"/worker_*.log 2>/dev/null | tail -20 || true
fi

echo "--- Summary (grep success/spl from logs) ---"
grep -h "Average episode success\|Average episode spl" "${LOG_DIR}"/worker_*.log 2>/dev/null || true

if [[ "$FAIL" -ne 0 ]]; then
  exit 1
fi
