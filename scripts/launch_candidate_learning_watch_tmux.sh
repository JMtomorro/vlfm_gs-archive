#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMUX_SOCKET="${TMUX_SOCKET:-ca_candidate_train}"
SESSION_NAME="${SESSION_NAME:-ca_train_learn_watch}"
POLL_SECONDS="${POLL_SECONDS:-600}"
TRAIN_GPU="${TRAIN_GPU:-3}"
GPU_UTIL_MAX="${GPU_UTIL_MAX:-40}"
ARTIFACT_DIR="${ARTIFACT_DIR:-$ROOT/eval_logs/candidate_learning_round1}"
DATASET_SPLIT="${DATASET_SPLIT:-val}"

LABEL_DIRS=(
  "$ROOT/eval_logs/diagnosis_20260710/ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene00_qyAac8rV8Zk"
  "$ROOT/eval_logs/diagnosis_20260710/ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene01_XB4GS9ShBRE"
  "$ROOT/eval_logs/diagnosis_20260710/ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene02_Nfvxx8J5NCo"
  "$ROOT/eval_logs/diagnosis_20260710/ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene03_mL8ThkuaVTM"
)

tmux -L "$TMUX_SOCKET" has-session -t "$SESSION_NAME" 2>/dev/null && {
  echo "[skip] session exists: $SESSION_NAME"
  exit 0
}

tmux -L "$TMUX_SOCKET" new-session -d -s "$SESSION_NAME" bash -lc "
set -euo pipefail
cd '$ROOT'
log_file='/tmp/${SESSION_NAME}.log'
echo '[wait] candidate learning watcher started' | tee \"\$log_file\"

resolve_run_dirs() {
  python - <<'PY'
from pathlib import Path
label_dirs = [
    Path('$ROOT/eval_logs/diagnosis_20260710/ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene00_qyAac8rV8Zk'),
    Path('$ROOT/eval_logs/diagnosis_20260710/ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene01_XB4GS9ShBRE'),
    Path('$ROOT/eval_logs/diagnosis_20260710/ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene02_Nfvxx8J5NCo'),
    Path('$ROOT/eval_logs/diagnosis_20260710/ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene03_mL8ThkuaVTM'),
]
rows = []
for label_dir in label_dirs:
    if not label_dir.exists():
        print('MISSING', label_dir)
        continue
    subdirs = sorted([p for p in label_dir.iterdir() if p.is_dir()])
    if not subdirs:
        print('EMPTY', label_dir)
        continue
    run_dir = subdirs[-1]
    status = 'RUNNING'
    if (run_dir / 'DONE').exists():
      status = 'DONE'
    elif (run_dir / 'FAILED').exists():
      status = 'FAILED'
    print(status, run_dir)
PY
}

while true; do
  ts=\$(date --iso-8601=seconds)
  mapfile -t rows < <(resolve_run_dirs)
  printf '[%s] %s\n' \"\$ts\" \"\${rows[*]}\" >> \"\$log_file\"
  done_count=0
  failed_count=0
  running_count=0
  run_dirs=()
  for row in \"\${rows[@]}\"; do
    status=\${row%% *}
    path=\${row#* }
    case \"\$status\" in
      DONE)
        done_count=\$((done_count + 1))
        run_dirs+=(\"\$path\")
        ;;
      FAILED)
        failed_count=\$((failed_count + 1))
        run_dirs+=(\"\$path\")
        ;;
      *)
        running_count=\$((running_count + 1))
        ;;
    esac
  done
  if [[ \$failed_count -gt 0 ]]; then
    echo \"[\$ts] abort: detected failed shard run\" | tee -a \"\$log_file\"
    exit 1
  fi
  if [[ \$done_count -eq 4 ]]; then
    break
  fi
  sleep '$POLL_SECONDS'
done

while true; do
  util=\$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i '$TRAIN_GPU' | tr -d ' ')
  ts=\$(date --iso-8601=seconds)
  echo \"[\$ts] train_gpu=$TRAIN_GPU util=\${util}%\" >> \"\$log_file\"
  if [[ \"\${util:-100}\" -le '$GPU_UTIL_MAX' ]]; then
    break
  fi
  sleep '$POLL_SECONDS'
done

bash scripts/run_candidate_learning_round.sh \
  'eval_logs/diagnosis_20260710/ca_oracle_track_train_val_*/*' \
  '$ARTIFACT_DIR' \
  '$TRAIN_GPU' \
  '$DATASET_SPLIT' >> \"\$log_file\" 2>&1
"

tmux -L "$TMUX_SOCKET" ls
