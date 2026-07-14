#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMUX_SOCKET="${TMUX_SOCKET:-ca_candidate_train}"
LEARNING_DIR="${LEARNING_DIR:-$ROOT/eval_logs/candidate_learning_round1}"

labels=(
  "ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene00_qyAac8rV8Zk"
  "ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene01_XB4GS9ShBRE"
  "ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene02_Nfvxx8J5NCo"
  "ca_oracle_track_train_val_hm3d_val_ca_s4_e25_scene03_mL8ThkuaVTM"
)

echo "[tmux]"
tmux -L "$TMUX_SOCKET" ls 2>/dev/null || echo "tmux socket $TMUX_SOCKET not found"

echo
echo "[gpu]"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits

echo
echo "[oracle-shards]"
for idx in "${!labels[@]}"; do
  label="${labels[$idx]}"
  dir="$ROOT/eval_logs/diagnosis_20260710/$label"
  latest="missing"
  status="missing"
  progress="-"
  if [[ -d "$dir" ]]; then
    subdir="$(find "$dir" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1 || true)"
    if [[ -n "$subdir" ]]; then
      latest="$(basename "$subdir")"
      if [[ -f "$subdir/DONE" ]]; then
        status="DONE"
      elif [[ -f "$subdir/FAILED" ]]; then
        status="FAILED"
      else
        status="RUNNING"
      fi
      if [[ -f "$subdir/summary.json" ]]; then
        progress="$(python - <<'PY' "$subdir/summary.json"
import json, sys
data=json.load(open(sys.argv[1], 'r', encoding='utf-8'))
print(f"{data.get('num_completed','?')}/{data.get('num_expected','?')}")
PY
)"
      fi
    fi
  fi
  printf "%-68s  %-8s  %-12s  %s\n" "$label" "$status" "$progress" "$latest"
done

echo
echo "[learning]"
if [[ -d "$LEARNING_DIR" ]]; then
  find "$LEARNING_DIR" -maxdepth 1 -type f | sort
else
  echo "learning dir missing: $LEARNING_DIR"
fi

echo
echo "[watch-logs]"
for f in \
  /tmp/ca_train_oracle_gpu0_00.log \
  /tmp/ca_train_oracle_gpu1_01.log \
  /tmp/ca_train_oracle_gpu2_02.log \
  /tmp/ca_train_oracle_gpu3_03.log \
  /tmp/ca_train_learn_watch.log
do
  if [[ -f "$f" ]]; then
    echo "=== $f ==="
    tail -n 5 "$f"
  else
    echo "=== $f missing ==="
  fi
done
