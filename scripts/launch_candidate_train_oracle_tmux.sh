#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck source=lib_require_sjm.sh
source "$ROOT/scripts/lib_require_sjm.sh"

TMUX_SOCKET="${TMUX_SOCKET:-ca_candidate_train}"
SESSION_PREFIX="${SESSION_PREFIX:-ca_train_oracle}"
MANIFEST_DIR="${MANIFEST_DIR:-$ROOT/eval_manifests/candidate_train_val}"
MODE="${MODE:-oracle_track}"
SEED="${SEED:-100}"
GPU_LIST="${GPU_LIST:-0,1,2,3}"
GPU_UTIL_MAX="${GPU_UTIL_MAX:-40}"
IMMEDIATE="${IMMEDIATE:-0}"
POLL_SECONDS="${POLL_SECONDS:-600}"
LABEL_PREFIX="${LABEL_PREFIX:-ca_oracle_track_train_val}"

MANIFEST_PATTERN="${MANIFEST_PATTERN:-scene[0-9][0-9].*\\.json$}"

mapfile -t MANIFESTS < <(find "$MANIFEST_DIR" -maxdepth 1 -type f -name '*.json' | sort | rg "$MANIFEST_PATTERN")
IFS=',' read -r -a GPUS <<< "$GPU_LIST"

if [[ ${#MANIFESTS[@]} -eq 0 ]]; then
  echo "No scene shard manifests found in $MANIFEST_DIR" >&2
  exit 1
fi

if [[ ${#GPUS[@]} -eq 0 ]]; then
  echo "GPU_LIST must not be empty" >&2
  exit 1
fi

tmux -L "$TMUX_SOCKET" start-server

for idx in "${!MANIFESTS[@]}"; do
  manifest="${MANIFESTS[$idx]}"
  gpu="${GPUS[$((idx % ${#GPUS[@]}))]}"
  session="${SESSION_PREFIX}_gpu${gpu}_$(printf '%02d' "$idx")"
  label="${LABEL_PREFIX}_$(basename "$manifest" .json)"
  log_file="/tmp/${session}.log"

  tmux -L "$TMUX_SOCKET" has-session -t "$session" 2>/dev/null && {
    echo "[skip] session exists: $session"
    continue
  }

  tmux -L "$TMUX_SOCKET" new-session -d -s "$session" bash -lc "
set -euo pipefail
cd '$ROOT'
source '$ROOT/scripts/lib_require_sjm.sh'
echo '[job] manifest=$manifest gpu=$gpu immediate=$IMMEDIATE util_max=$GPU_UTIL_MAX' | tee '$log_file'
launch_eval() {
  ts=\$(date --iso-8601=seconds)
  echo \"[\$ts] launch mode=$MODE manifest=$manifest label=$label gpu=$gpu\" | tee -a '$log_file'
  export PYTHONDONTWRITEBYTECODE=1
  export CUDA_VISIBLE_DEVICES='$gpu'
  bash scripts/run_candidate_admission_eval.sh '$MODE' '$manifest' '$label' '$gpu' '$SEED' >> '$log_file' 2>&1
  status=\$?
  echo \"[\$(date --iso-8601=seconds)] exit status=\$status\" | tee -a '$log_file'
  exit \$status
}
if [[ '$IMMEDIATE' == '1' ]]; then
  launch_eval
fi
echo '[wait] poll=${POLL_SECONDS}s until gpu util <= $GPU_UTIL_MAX' | tee -a '$log_file'
while true; do
  util=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i '$gpu' | tr -d ' ')
  ts=\$(date --iso-8601=seconds)
  echo \"[\$ts] gpu=$gpu util=\${util}%\" >> '$log_file'
  if [[ \"\${util:-100}\" -le '$GPU_UTIL_MAX' ]]; then
    launch_eval
  fi
  sleep '$POLL_SECONDS'
done
"
  echo "[started] $session gpu=$gpu manifest=$(basename "$manifest")"
done

tmux -L "$TMUX_SOCKET" ls
