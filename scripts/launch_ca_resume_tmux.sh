#!/usr/bin/env bash
# Launch VLM + residual CA main100 resumes under a dedicated tmux server.
# Survives SSH / Cursor disconnects.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=lib_require_sjm.sh
source "$ROOT/scripts/lib_require_sjm.sh"

TMUX_SOCKET="${TMUX_SOCKET:-ca0712}"
PLAN="${ROOT}/eval_manifests/resume/resume_plan_20260712.json"
LOG_DIR="${ROOT}/eval_logs/diagnosis_20260710/ca_resume_queue"
mkdir -p "$LOG_DIR"

export VLFM_CACHE="${VLFM_CACHE:-/home/sjm/.cache/vlfm-docker}"
export HM3D_SCENES="${HM3D_SCENES:-/home/sjm/Habitat/habitat-lab/data/scene_datasets/hm3d_v0.2}"
export HM3D_RAW="${HM3D_RAW:-/home/sjm/Habitat/dataset/HM3D}"
export OBJECTNAV_DATA="${OBJECTNAV_DATA:-/home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v2}"
export OBJECTNAV_V1_DATA="${OBJECTNAV_V1_DATA:-/home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v1}"

tmux_cmd() {
  tmux -L "$TMUX_SOCKET" "$@"
}

ensure_vlm() {
  local occupied
  occupied="$(python3 - <<'PY'
import socket
ports = [12181, 12182, 12183, 12184]
bad = []
for p in ports:
    s = socket.socket(); s.settimeout(0.2)
    try:
        if s.connect_ex(("127.0.0.1", p)) != 0:
            bad.append(str(p))
    finally:
        s.close()
print(",".join(bad))
PY
)"
  if [[ -z "$occupied" ]]; then
    echo "[resume] VLM ports already up"
    return 0
  fi
  echo "[resume] missing VLM ports: $occupied ; starting vlm_servers session"
  if tmux_cmd has-session -t vlm_servers 2>/dev/null; then
    echo "[resume] vlm_servers session exists, waiting for ports"
  else
    # Offline HF/transformers: bert-base-uncased already in VLFM_CACHE; avoid SSL hangs.
    tmux_cmd new-session -d -s vlm_servers \
      "cd '$ROOT' && docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm --entrypoint bash \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 \
        vlfm -lc 'bash docker/launch_vlm_servers.sh' 2>&1 | tee '$LOG_DIR/vlm_servers.log'"
  fi
  for i in $(seq 1 90); do
    occupied="$(python3 - <<'PY'
import socket
ports = [12181, 12182, 12183, 12184]
ok = 0
for p in ports:
    s = socket.socket(); s.settimeout(0.2)
    try:
        if s.connect_ex(("127.0.0.1", p)) == 0:
            ok += 1
    finally:
        s.close()
print(ok)
PY
)"
    echo "[resume] VLM ready ${occupied}/4 (wait ${i}/90)"
    if [[ "$occupied" == "4" ]]; then
      return 0
    fi
    sleep 5
  done
  echo "[resume] ERROR: VLM servers not ready" >&2
  return 1
}

ensure_vlm

python3 - <<'PY' "$PLAN" "$ROOT" "$TMUX_SOCKET" "$LOG_DIR"
import json
import subprocess
import sys
from pathlib import Path

plan_path, root, socket, log_dir = sys.argv[1:]
plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
root = Path(root)
log_dir = Path(log_dir)

def tmux(*args: str) -> None:
    subprocess.check_call(["tmux", "-L", socket, *args])

def has_session(name: str) -> bool:
    return subprocess.call(["tmux", "-L", socket, "has-session", "-t", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0

for job in plan:
    sess = job["tmux"]
    label = job["label"]
    mode = job["mode"]
    gpu = job["gpu"]
    manifest = job["manifest"]
    status = log_dir / f"{sess}.status"
    log = log_dir / f"{sess}.log"
    if has_session(sess):
        print(f"[resume] skip existing session {sess}")
        continue
    # Map mode to run_candidate_admission_eval
    cmd = (
        f"cd {root} && "
        f"echo running > {status} && "
        f"bash scripts/run_candidate_admission_eval.sh {mode} {manifest} {label} {gpu} 100 "
        f"2>&1 | tee {log}; "
        f"ec=${{PIPESTATUS[0]}}; "
        f"if [ $ec -eq 0 ]; then echo ok > {status}; else echo failed:$ec > {status}; fi; "
        f"echo '[resume] {sess} finished ec='$ec"
    )
    tmux("new-session", "-d", "-s", sess, cmd)
    print(f"[resume] started {sess} mode={mode} gpu={gpu} n={job['num_episodes']} manifest={manifest}")

print("[resume] attach with: tmux -L", socket, "attach -t <session>")
print("[resume] list with:   tmux -L", socket, "ls")
PY

echo "[resume] all sessions launched on tmux -L ${TMUX_SOCKET}"
tmux_cmd ls
