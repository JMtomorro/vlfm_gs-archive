#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TMUX_SOCKET="${TMUX_SOCKET:-ca_candidate_round2_val}"
POST_SOCKET="${POST_SOCKET:-ca_candidate_round2_post}"
LABEL_PREFIX="${LABEL_PREFIX:-ca_oracle_track_train_round2_val}"
ARTIFACT_DIR="${ARTIFACT_DIR:-$ROOT/eval_logs/candidate_learning_round2_val}"

echo "[gpu]"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits

echo
echo "[tmux:$TMUX_SOCKET]"
tmux -L "$TMUX_SOCKET" ls 2>/dev/null || echo "socket down"

echo
echo "[tmux:$POST_SOCKET]"
tmux -L "$POST_SOCKET" ls 2>/dev/null || echo "socket down"

echo
echo "[oracle-shards]"
find "$ROOT/eval_logs/diagnosis_20260710" -maxdepth 1 -type d -name "${LABEL_PREFIX}_*" | sort | while read -r label_dir; do
  label="$(basename "$label_dir")"
  run_dir="$(find "$label_dir" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
  if [[ -z "${run_dir:-}" ]]; then
    printf "%-90s  %-8s  %s\n" "$label" "EMPTY" "-"
    continue
  fi

  status="RUNNING"
  [[ -f "$run_dir/DONE" ]] && status="DONE"
  [[ -f "$run_dir/FAILED" ]] && status="FAILED"

  progress="-"
  sr="-"
  if [[ -f "$run_dir/run.log" ]]; then
    bar="$(tr '\r' '\n' < "$run_dir/run.log" | rg -o 'Eval episodes:.*' | tail -n 1 || true)"
    if [[ -n "$bar" ]]; then
      progress="$(echo "$bar" | rg -o '[0-9]+/[0-9]+' | head -n 1 || echo '-')"
      sr="$(echo "$bar" | rg -o 'SR=[0-9.]+%' | head -n 1 | cut -d= -f2 || echo '-')"
    fi
  fi
  if [[ "$progress" == "-" && -f "$run_dir/summary.json" ]]; then
    progress="$(python3 - <<'PY' "$run_dir/summary.json"
import json, sys
d = json.load(open(sys.argv[1], "r", encoding="utf-8"))
print(f"{d.get('num_completed', '?')}/{d.get('num_expected', '?')}")
PY
)"
    sr="$(python3 - <<'PY' "$run_dir/summary.json"
import json, sys
d = json.load(open(sys.argv[1], "r", encoding="utf-8"))
print(f"{float(d.get('sr', 0))*100:.1f}%")
PY
)"
  fi

  printf "%-90s  %-8s  %-8s  %-8s  %s\n" \
    "$label" "$status" "$progress" "$sr" "$(basename "$run_dir")"
done

echo
echo "[learning-artifacts]"
if [[ -d "$ARTIFACT_DIR" ]]; then
  find "$ARTIFACT_DIR" -maxdepth 1 -type f | sort
else
  echo "missing: $ARTIFACT_DIR"
fi

echo
echo "[watcher-tails]"
for f in \
  /tmp/ca_r2_learn_watch.log \
  /tmp/ca_r2_main100_watch.log
do
  echo "=== $f ==="
  if [[ -f "$f" ]]; then
    tail -n 10 "$f"
  else
    echo "missing"
  fi
done
