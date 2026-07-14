#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: bash scripts/run_diagnosis_eval.sh <config-name> <manifest-json> <label> <gpu> [seed]"
  exit 1
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=lib_require_sjm.sh
source "$ROOT/scripts/lib_require_sjm.sh"

# Compose relies on these host paths for cache and datasets. On this machine they are
# usually injected by an interactive shell; for unattended queue runs we provide
# stable fallbacks so replayed experiments do not fail at compose-resolution time.
export VLFM_CACHE="${VLFM_CACHE:-/home/sjm/.cache/vlfm-docker}"
export HM3D_SCENES="${HM3D_SCENES:-/home/sjm/Habitat/habitat-lab/data/scene_datasets/hm3d_v0.2}"
export HM3D_RAW="${HM3D_RAW:-/home/sjm/Habitat/dataset/HM3D}"
export OBJECTNAV_DATA="${OBJECTNAV_DATA:-/home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v2}"
export OBJECTNAV_V1_DATA="${OBJECTNAV_V1_DATA:-/home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v1}"

CONFIG_NAME="$1"
MANIFEST_PATH="$2"
LABEL="$3"
GPU="$4"
SEED="${5:-100}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
START_TIME="$(date --iso-8601=seconds)"
MANIFEST_NAME="$(basename "$MANIFEST_PATH" .json)"
RUN_ID="${LABEL}__${MANIFEST_NAME}__seed${SEED}__${TIMESTAMP}"
DIAG_ROOT="eval_logs/diagnosis_20260710"
RUN_DIR="${DIAG_ROOT}/${LABEL}/${RUN_ID}"
RAW_JSON_DIR="${RUN_DIR}/raw_json"
ACTION_DIR="${RUN_DIR}/actions"
REGISTRY="${DIAG_ROOT}/registry.csv"

mkdir -p "$RUN_DIR" "$RAW_JSON_DIR" "$ACTION_DIR" "$(dirname "$REGISTRY")"

python - <<'PY' "$MANIFEST_PATH" "$RUN_DIR/manifest.json" "$RUN_DIR/manifest.sha256"
import hashlib
import json
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1]).resolve()
dst = Path(sys.argv[2]).resolve()
sha_dst = Path(sys.argv[3]).resolve()
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy2(src, dst)
digest = hashlib.sha256(src.read_bytes()).hexdigest()
sha_dst.write_text(f"{digest}  {dst.name}\n", encoding="utf-8")
PY

python - <<'PY' "$MANIFEST_PATH" > "${RUN_DIR}/manifest_meta.json"
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(json.dumps({
    "dataset_subset_path": manifest["dataset_subset_path"],
    "dataset_subset_sha256": manifest["dataset_subset_sha256"],
    "num_episodes": manifest["num_episodes"],
}, indent=2))
PY

DATASET_PATH="$(python - <<'PY' "$MANIFEST_PATH"
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(manifest["dataset_subset_path"])
PY
)"
NUM_EPISODES="$(python - <<'PY' "$MANIFEST_PATH"
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(manifest["num_episodes"])
PY
)"

cat > "${RUN_DIR}/command.txt" <<EOF
bash scripts/run_diagnosis_eval.sh ${CONFIG_NAME} ${MANIFEST_PATH} ${LABEL} ${GPU} ${SEED}
EOF

{
  echo "commit: $(git rev-parse HEAD)"
  echo "describe: $(git describe --tags --always || true)"
  echo "status:"
  git status --short
  echo
  echo "diffstat:"
  git diff --stat
} > "${RUN_DIR}/git_info.txt"

if [[ -n "$(git status --porcelain)" ]]; then
  git diff > "${RUN_DIR}/git_worktree.diff"
fi

{
  echo "timestamp: $(date --iso-8601=seconds)"
  echo "hostname: $(hostname)"
  echo "user: $(whoami)"
  echo "gpu: ${GPU}"
  echo "seed: ${SEED}"
  echo
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
} > "${RUN_DIR}/environment.txt"

CONTAINER_RAW_JSON_DIR="/workspace/project/vlfm_gs/${RAW_JSON_DIR}"
CONTAINER_ACTION_DIR="/workspace/project/vlfm_gs/${ACTION_DIR}"
CONTAINER_HYDRA_RUN_DIR="/workspace/project/vlfm_gs/${RUN_DIR}/hydra"
COMMON_OVERRIDES=(
  "habitat.dataset.data_path=${DATASET_PATH}"
  "habitat.environment.iterator_options.cycle=False"
  "habitat.environment.iterator_options.shuffle=False"
  "habitat.environment.iterator_options.group_by_scene=False"
  "habitat.seed=${SEED}"
  "habitat_baselines.evaluate=True"
  "habitat_baselines.eval.split=val"
  "habitat_baselines.test_episode_count=${NUM_EPISODES}"
  "habitat_baselines.num_environments=1"
  "habitat_baselines.load_resume_state_config=False"
  "habitat_baselines.torch_gpu_id=${GPU}"
  "habitat.simulator.habitat_sim_v0.gpu_device_id=${GPU}"
  "habitat_baselines.eval.video_option=[]"
  "hydra.run.dir=${CONTAINER_HYDRA_RUN_DIR}"
  "hydra.sweep.dir=${CONTAINER_HYDRA_RUN_DIR}"
)
if [[ -n "${EXTRA_HYDRA_OVERRIDES:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_HYDRA_OVERRIDES})
  COMMON_OVERRIDES+=("${EXTRA_ARR[@]}")
fi

set +e
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
  -e ZSOS_LOG_DIR="${CONTAINER_RAW_JSON_DIR}" \
  -e PHASE0_LOG_DIR="${CONTAINER_RAW_JSON_DIR}" \
  -e VLFM_WORKDIR=/workspace/project/vlfm_gs \
  -e VLFM_LOCKFILES_DIR=/tmp/vlfm_lockfiles \
  -e PYTHONPATH=/workspace/project/vlfm_gs \
  -e VLFM_RECORD_ACTIONS_DIR="${CONTAINER_ACTION_DIR}" \
  -e NUMBA_DISABLE_JIT=1 \
  vlfm -lc "cd /workspace/project/vlfm_gs && python -m vlfm.run --config-name=experiments/${CONFIG_NAME} --cfg all --resolve ${COMMON_OVERRIDES[*]}" \
  > "${RUN_DIR}/resolved_config.yaml" 2> "${RUN_DIR}/resolved_config.stderr"
CFG_STATUS=$?
set -e

if [[ ${CFG_STATUS} -ne 0 ]]; then
  touch "${RUN_DIR}/FAILED"
  echo "Failed to resolve config for ${RUN_ID}" >> "${RUN_DIR}/notes.txt"
  exit ${CFG_STATUS}
fi

set +e
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
  -e ZSOS_LOG_DIR="${CONTAINER_RAW_JSON_DIR}" \
  -e PHASE0_LOG_DIR="${CONTAINER_RAW_JSON_DIR}" \
  -e VLFM_WORKDIR=/workspace/project/vlfm_gs \
  -e VLFM_LOCKFILES_DIR=/tmp/vlfm_lockfiles \
  -e PYTHONPATH=/workspace/project/vlfm_gs \
  -e VLFM_RECORD_ACTIONS_DIR="${CONTAINER_ACTION_DIR}" \
  -e NUMBA_DISABLE_JIT=1 \
  vlfm -lc "cd /workspace/project/vlfm_gs && python -m vlfm.run --config-name=experiments/${CONFIG_NAME} ${COMMON_OVERRIDES[*]}" \
  2>&1 | tee "${RUN_DIR}/run.log"
RUN_STATUS=${PIPESTATUS[0]}
set -e

python scripts/postprocess_diagnosis_run.py \
  --run-dir "${RUN_DIR}" \
  --manifest "${MANIFEST_PATH}" \
  --raw-json-dir "${RAW_JSON_DIR}"

python - <<'PY' "$REGISTRY" "$RUN_ID" "$LABEL" "$CONFIG_NAME" "$MANIFEST_PATH" "$SEED" "$GPU" "$RUN_STATUS" "$RUN_DIR"
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

registry = Path(sys.argv[1])
run_id, label, config_name, manifest_path, seed, gpu, run_status, run_dir = sys.argv[2:]
summary = json.loads((Path(run_dir) / "summary.json").read_text(encoding="utf-8"))
manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
dirty = "true" if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip() else "false"
start_time = (Path(run_dir) / "environment.txt").read_text(encoding="utf-8").splitlines()[0].split("timestamp: ", 1)[-1]

fieldnames = [
    "run_id",
    "method",
    "direct_control",
    "commit",
    "dirty",
    "config",
    "manifest_sha256",
    "seed",
    "gpu",
    "start_time",
    "end_time",
    "status",
    "num_expected",
    "num_completed",
    "sr",
    "spl",
    "log_dir",
    "notes",
]
write_header = not registry.exists()
with registry.open("a", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()
    writer.writerow(
        {
            "run_id": run_id,
            "method": label,
            "direct_control": label,
            "commit": commit,
            "dirty": dirty,
            "config": config_name,
            "manifest_sha256": Path(manifest_path).with_suffix(".json.sha256").read_text(encoding="utf-8").split()[0],
            "seed": seed,
            "gpu": gpu,
            "start_time": start_time,
            "end_time": datetime.now().isoformat(),
            "status": "ok" if run_status == "0" and summary["num_completed"] == summary["num_expected"] else "failed",
            "num_expected": manifest["num_episodes"],
            "num_completed": summary["num_completed"],
            "sr": summary["sr"],
            "spl": summary["spl"],
            "log_dir": run_dir,
            "notes": "",
        }
    )
PY

if [[ "${RUN_STATUS}" -eq 0 ]]; then
  touch "${RUN_DIR}/DONE"
else
  touch "${RUN_DIR}/FAILED"
  exit "${RUN_STATUS}"
fi
