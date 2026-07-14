#!/usr/bin/env bash
# 4 路 learned main100 实时看板（风格同 watch_train_progress.sh）
# Usage:
#   bash scripts/watch_learned_main100_progress.sh
#   bash scripts/watch_learned_main100_progress.sh 2
#   bash scripts/watch_learned_main100_progress.sh --once
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMUX_SOCKET="${TMUX_SOCKET:-ca_learned_main100}"
INTERVAL=5
ONCE=0

if [[ "${1:-}" == "--once" ]]; then
  ONCE=1
elif [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  INTERVAL="$1"
fi
[[ "${2:-}" == "--once" ]] && ONCE=1

JOBS=(
  "ca_learned_main100_gpu0_00|0|scene00|ep00-24|ca_learned_main100_hm3d_val_learned_main100_scene00"
  "ca_learned_main100_gpu1_01|1|scene01|ep25-49|ca_learned_main100_hm3d_val_learned_main100_scene01"
  "ca_learned_main100_gpu2_02|2|scene02|ep50-74|ca_learned_main100_hm3d_val_learned_main100_scene02"
  "ca_learned_main100_gpu3_03|3|scene03|ep75-99|ca_learned_main100_hm3d_val_learned_main100_scene03"
)

gpu_util() {
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' ' || echo "?"
}

parse_eval_bar() {
  local run_dir="$1"
  local log="$run_dir/run.log"
  [[ -f "$log" ]] || return
  tr '\r' '\n' <"$log" | rg -o 'Eval episodes:.*' | tail -1
}

shard_status() {
  local label="$1"
  local dir="$ROOT/eval_logs/diagnosis_20260710/$label"
  [[ -d "$dir" ]] || { echo "missing|-|-|-"; return; }
  local subdir="" best_active="" best_done="" best_failed="" d mtime
  while IFS= read -r d; do
    [[ -n "$d" ]] || continue
    if [[ -f "$d/DONE" ]]; then best_done="$d"; continue; fi
    if [[ -f "$d/FAILED" ]]; then best_failed="$d"; continue; fi
    if [[ -f "$d/run.log" ]]; then
      mtime=$(stat -c %Y "$d/run.log" 2>/dev/null || echo 0)
      if [[ -n "$best_active" ]]; then
        local old_mtime
        old_mtime=$(stat -c %Y "$best_active/run.log" 2>/dev/null || echo 0)
        [[ "$mtime" -gt "$old_mtime" ]] && best_active="$d"
      else
        best_active="$d"
      fi
    fi
  done < <(find "$dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | sort)

  if [[ -n "$best_active" ]]; then subdir="$best_active"
  elif [[ -n "$best_done" ]]; then subdir="$best_done"
  elif [[ -n "$best_failed" ]]; then subdir="$best_failed"
  else echo "empty|-|-|-"; return; fi

  local st="running"
  [[ -f "$subdir/DONE" ]] && st="DONE"
  [[ -f "$subdir/FAILED" && "$subdir" != "$best_active" ]] && st="FAILED"
  local prog="-" sr="-"
  local bar
  bar="$(parse_eval_bar "$subdir")"
  if [[ -n "$bar" ]]; then
    prog="$(echo "$bar" | rg -o '[0-9]+/[0-9]+' | head -1 || echo '-')"
    sr="$(echo "$bar" | rg -o 'SR=[0-9.]+%' | head -1 | cut -d= -f2 || echo '-')"
  elif [[ -f "$subdir/summary.json" ]]; then
    prog="$(python3 - <<PY "$subdir/summary.json"
import json,sys
d=json.load(open(sys.argv[1]))
print(f"{d.get('num_completed','?')}/{d.get('num_expected','?')}")
PY
)"
    sr="$(python3 - <<PY "$subdir/summary.json"
import json,sys
d=json.load(open(sys.argv[1]))
print(f"{float(d.get('sr',0))*100:.1f}%")
PY
)"
  fi
  echo "$st|$prog|$sr|$subdir"
}

merged_status() {
  local done=0 total=0 sr_sum=0 sr_n=0
  local row label phase prog sr
  for row in "${JOBS[@]}"; do
    IFS='|' read -r _ _ _ _ label <<<"$row"
    IFS='|' read -r phase prog sr _ <<<"$(shard_status "$label")"
    [[ "$phase" == "DONE" ]] && done=$((done + 1))
    if [[ "$prog" =~ ^([0-9]+)/([0-9]+)$ ]]; then
      total=$((total + BASH_REMATCH[1]))
    elif [[ -f "$ROOT/eval_logs/diagnosis_20260710/$label"/*/summary.json ]]; then
      :
    fi
    if [[ "$sr" =~ ^[0-9.]+%$ ]]; then
      sr_sum=$(python3 - <<PY "$sr_sum" "$sr"
import sys
a=float(sys.argv[1]); b=float(sys.argv[2].rstrip('%'))
print(a+b)
PY
)
      sr_n=$((sr_n + 1))
    fi
  done
  # recount from logs for running aggregate
  local cum_done=0 cum_total=100
  for row in "${JOBS[@]}"; do
    IFS='|' read -r _ _ _ _ label <<<"$row"
    IFS='|' read -r phase prog sr run_dir <<<"$(shard_status "$label")"
    if [[ "$prog" =~ ^([0-9]+)/([0-9]+)$ ]]; then
      cum_done=$((cum_done + BASH_REMATCH[1]))
    elif [[ "$phase" == "DONE" && -f "${run_dir}/summary.json" ]]; then
      n=$(python3 -c "import json; print(json.load(open('${run_dir}/summary.json')).get('num_completed',0))")
      cum_done=$((cum_done + n))
    fi
  done
  local merge_sr="-"
  if [[ $sr_n -gt 0 ]]; then
    merge_sr="$(python3 - <<PY "$sr_sum" "$sr_n"
import sys
print(f"{float(sys.argv[1])/float(sys.argv[2]):.1f}%")
PY
)"
  fi
  if [[ $done -eq 4 ]]; then
    echo "DONE|${cum_done}/${cum_total}|${merge_sr}|4/4 shard完成，待 merge"
  else
    echo "running|${cum_done}/${cum_total}|${merge_sr}|${done}/4 shard DONE"
  fi
}

print_board() {
  clear 2>/dev/null || true
  local now
  now="$(date '+%Y-%m-%d %H:%M:%S')"
  echo "Learned main100  |  $now  |  refresh ${INTERVAL}s  |  Ctrl-C 只停监控"
  echo "队列：4×learned main100（各25ep，合计100ep）  |  mode=candidate_admission_learned"
  echo "──────────────────────────────────────────────────────────────────────────────────────"
  printf "%-8s %-8s %-8s %5s %5s %10s %8s %s\n" \
    "shard" "ep-range" "phase" "GPU" "util" "progress" "SR" "note"
  echo "──────────────────────────────────────────────────────────────────────────────────────"

  local row sess gpu scene ep_range label util phase prog sr note run_dir
  for row in "${JOBS[@]}"; do
    IFS='|' read -r sess gpu scene ep_range label <<<"$row"
    util="$(gpu_util "$gpu")"
    IFS='|' read -r phase prog sr run_dir <<<"$(shard_status "$label")"
    note=""
    case "$phase" in
      missing|empty) phase="boot"; note="启动中" ;;
      running) note="$(basename "$run_dir" 2>/dev/null | cut -c1-24)" ;;
      DONE) note="ok" ;;
      FAILED) note="失败" ;;
    esac
    printf "%-8s %-8s %-8s %5s %4s%% %10s %8s %s\n" \
      "$scene" "$ep_range" "$phase" "GPU$gpu" "$util" "${prog:--}" "${sr:--}" "$note"
  done

  echo "──────────────────────────────────────────────────────────────────────────────────────"
  IFS='|' read -r mphase mprog msr mnote <<<"$(merged_status)"
  printf "%-8s %-8s %-8s %5s %5s %10s %8s %s\n" \
    "TOTAL" "ep0-99" "$mphase" "all" "-" "${mprog:--}" "${msr:--}" "$mnote"

  echo "──────────────────────────────────────────────────────────────────────────────────────"
  echo -n "tmux -L $TMUX_SOCKET: "
  tmux -L "$TMUX_SOCKET" ls 2>/dev/null | awk -F: '{printf "%s ", $1}' || echo -n "(down)"
  echo
  echo "logs: tail -f /tmp/ca_learned_main100_gpu0_00.log"
}

if [[ "$ONCE" -eq 1 ]]; then
  print_board
  exit 0
fi

while true; do
  print_board
  sleep "$INTERVAL"
done
