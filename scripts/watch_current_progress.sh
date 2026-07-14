#!/usr/bin/env bash
# 精简训练进度看板 — 只显示当前活跃训练任务
# Usage:
#   bash scripts/watch_current_progress.sh       # 5s 刷新
#   bash scripts/watch_current_progress.sh 2     # 2s 刷新
#   bash scripts/watch_current_progress.sh --once
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INTERVAL=5
ONCE=0

if [[ "${1:-}" == "--once" ]]; then ONCE=1
elif [[ "${1:-}" =~ ^[0-9]+$ ]]; then INTERVAL="$1"; fi
[[ "${2:-}" == "--once" ]] && ONCE=1

JOBS=(
  "g10|1.0|candidate_learning_round2_sequence_tristate_focal_g10"
  "g15|1.5|candidate_learning_round2_sequence_tristate_focal_g15"
  "g20|2.0|candidate_learning_round2_sequence_tristate_focal_g20"
)

read_progress() {
  local pf="$1" total="${2:-80}"
  [[ -f "$pf" ]] || return 1
  local cur vl bar_w filled bar="" i
  IFS=$'\t' read -r cur total vl _ <"$pf" || return 1
  [[ "$cur" =~ ^[0-9]+$ && "$total" =~ ^[0-9]+$ ]] || return 1
  bar_w=20
  filled=$(( cur * bar_w / total ))
  for ((i=0; i<bar_w; i++)); do
    if (( i < filled )); then bar+="#"; else bar+="-"; fi
  done
  echo "${cur}/${total} [${bar}] val=${vl}"
}

job_row() {
  local tag="$1" gamma="$2" subdir="$3"
  local out="$ROOT/eval_logs/$subdir"
  local phase="—" elapsed="—" prog="—"

  if [[ -f "$out/candidate_sequence_gru.pt" ]]; then
    phase="DONE"
    prog="$(read_progress "$out/train.progress" 80 2>/dev/null || echo "ok")"
  else
    if [[ -f "$out/train.progress" ]]; then
      phase="train"
      prog="$(read_progress "$out/train.progress" 80 2>/dev/null || echo "?")"
      elapsed="$(stat -c %Y "$out/train.progress" 2>/dev/null | xargs -I{} date -d @{} '+%H:%M:%S' 2>/dev/null || echo "—")"
    else
      local pid
      pid="$(pgrep -af "tristate-focal-gamma ${gamma}" 2>/dev/null | rg 'train_candidate_sequence_verifier' | awk '{print $1}' | head -1 || true)"
      if [[ -n "$pid" ]] && ps -p "$pid" >/dev/null 2>&1; then
        phase="train"
        elapsed="$(ps -p "$pid" -o etime= 2>/dev/null | tr -d ' ')"
        prog="等 epoch…"
      elif tmux -L seq_focal_0713 has-session -t seq_focal_serial_0713 2>/dev/null; then
        phase="wait"
        prog="串行排队"
      elif [[ -f "$out/train.log" ]]; then
        phase="boot"
        prog="docker 启动"
      fi
    fi
  fi

  printf "%-6s %-6s %-9s %s\n" "focal_$tag" "$phase" "$elapsed" "$prog"
}

print_board() {
  clear 2>/dev/null || true
  local now gpu_line
  now="$(date '+%H:%M:%S')"
  gpu_line="$(nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' '{printf "G%s:%s%% ", $1, $2}' | sed 's/ $//' || echo "GPU ?")"

  echo "Train  $now  refresh ${INTERVAL}s  |  $gpu_line"
  echo "sequence GRU focal 串行  (tmux -L seq_focal_0713: seq_focal_serial_0713)"
  echo "────────────────────────────────────────────────────────────"
  printf "%-6s %-6s %-9s %s\n" "job" "status" "elapsed" "epoch progress"
  echo "────────────────────────────────────────────────────────────"

  local tag gamma subdir
  for row in "${JOBS[@]}"; do
    IFS='|' read -r tag gamma subdir <<<"$row"
    job_row "$tag" "$gamma" "$subdir"
  done

  echo "────────────────────────────────────────────────────────────"
}

if [[ "$ONCE" -eq 1 ]]; then print_board; exit 0; fi
while true; do print_board; sleep "$INTERVAL"; done
