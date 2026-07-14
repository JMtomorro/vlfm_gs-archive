#!/usr/bin/env bash
# Real-time RCAM resume progress board.
# Usage:
#   bash scripts/watch_ca_resume_progress.sh          # refresh every 5s
#   bash scripts/watch_ca_resume_progress.sh 2         # refresh every 2s
#   watch -n 5 -c bash scripts/watch_ca_resume_progress.sh --once
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QDIR="$ROOT/eval_logs/diagnosis_20260710/ca_resume_queue"
INTERVAL="${1:-5}"
ONCE=0
if [[ "${1:-}" == "--once" || "${2:-}" == "--once" ]]; then
  ONCE=1
  [[ "${1:-}" == "--once" ]] && INTERVAL=5
fi

# VLM ports (BLIP2 / GDINO / YOLO / SAM)
VLM_PORTS=(12181 12182 12183 12184)

# name|label|overnight_done|resume_total|gpu
JOBS=(
  "ca_oracle_frame_main100_resume_gpu3|oracle_frame|58|33|3"
  "ca_oracle_track_main100_resume_gpu1|oracle_track|46|54|1"
  "ca_rule_main100_resume_gpu0|rule|68|32|0"
)

vlm_status_line() {
  local up=0 p sess="tmux:down"
  for p in "${VLM_PORTS[@]}"; do
    if (echo >/dev/tcp/127.0.0.1/"$p") >/dev/null 2>&1; then
      up=$((up + 1))
    fi
  done
  if tmux -L ca0712 has-session -t vlm_servers 2>/dev/null; then
    sess="tmux:ok"
  fi
  local st="down"
  if [[ "$up" -eq "${#VLM_PORTS[@]}" ]]; then
    st="up"
  elif [[ "$up" -gt 0 ]]; then
    st="partial"
  fi
  printf "%-14s %-8s %6s %10s %8s %8s %s\n" \
    "vlm_servers" "$st" "svc" \
    "${up}/${#VLM_PORTS[@]} ports" \
    "-" "-" \
    "${sess}  支撑服务(无 episode)"
}

parse_bar() {
  local log="$1"
  [[ -f "$log" ]] || { echo ""; return; }
  # tqdm overwrites with \r; take last Eval episodes line
  local line
  line="$(tr '\r' '\n' <"$log" | rg -o 'Eval episodes:.*' | tail -1 || true)"
  echo "$line"
}

extract() {
  # $1=line $2=regex group via sed
  local line="$1" pat="$2"
  echo "$line" | rg -o "$pat" | head -1 || true
}

print_board() {
  clear 2>/dev/null || true
  local now
  now="$(date '+%Y-%m-%d %H:%M:%S')"
  echo "RCAM resume monitor  |  $now  |  refresh ${INTERVAL}s  |  Ctrl-C 只停监控"
  echo "共 4 路：3 评测 + 1 VLM 服务（VLM 无 SR/episode，只看端口是否活）"
  echo "──────────────────────────────────────────────────────────────────────────────"
  printf "%-14s %-8s %6s %10s %8s %8s %s\n" "job" "status" "GPU" "resume" "SR" "succ" "ETA / note"
  echo "──────────────────────────────────────────────────────────────────────────────"
  vlm_status_line

  local row name label overnight resume_total gpu status log bar done total pct sr succ eta note total_done
  for row in "${JOBS[@]}"; do
    IFS='|' read -r name label overnight resume_total gpu <<<"$row"
    status="missing"
    [[ -f "$QDIR/${name}.status" ]] && status="$(tr -d '\n' <"$QDIR/${name}.status")"
    log="$QDIR/${name}.log"
    bar="$(parse_bar "$log")"
    done="-"
    total="$resume_total"
    pct="-"
    sr="-"
    succ="-"
    eta="-"
    note=""

    if [[ -n "$bar" ]]; then
      # e.g. Eval episodes:  72%|...| 23/32 [23:53<04:08, 27.60s/ep, SR=63.6%, succ=14
      done="$(echo "$bar" | rg -o '[0-9]+/[0-9]+' | head -1 | cut -d/ -f1 || true)"
      total="$(echo "$bar" | rg -o '[0-9]+/[0-9]+' | head -1 | cut -d/ -f2 || echo "$resume_total")"
      pct="$(echo "$bar" | rg -o '[0-9]+%' | head -1 || true)"
      sr="$(echo "$bar" | rg -o 'SR=[0-9.]+%' | head -1 | cut -d= -f2 || true)"
      succ="$(echo "$bar" | rg -o 'succ=[0-9]+' | head -1 | cut -d= -f2 || true)"
      eta="$(echo "$bar" | rg -o '<[0-9:]+' | head -1 | tr -d '<' || true)"
      [[ -z "$eta" ]] && eta="$(echo "$bar" | rg -o '\[[0-9:<.]+' | head -1 || true)"
    elif [[ "$status" == "running" ]]; then
      note="loading…"
    fi

    # frame relaunch: overnight 58 + first resume 9 already on disk; current log is residual 33
    if [[ "$label" == "oracle_frame" && -n "$done" && "$done" != "-" ]]; then
      total_done=$((overnight + 9 + done))
      note="total ${total_done}/100 (prefix58+r9+now)"
    elif [[ -n "$done" && "$done" != "-" ]]; then
      total_done=$((overnight + done))
      note="total ${total_done}/100"
    else
      note="${note:-prefix ${overnight}/100}"
    fi

    printf "%-14s %-8s %6s %10s %8s %8s %s\n" \
      "$label" "$status" "GPU$gpu" \
      "${done:-?}/${total} ${pct}" \
      "${sr:--}" "${succ:--}" \
      "ETA ${eta:--}  ${note}"
  done

  echo "──────────────────────────────────────────────────────────────────────────────"
  if command -v tmux >/dev/null 2>&1; then
    echo -n "tmux -L ca0712: "
    tmux -L ca0712 ls 2>/dev/null | awk -F: '{printf "%s ", $1}' || echo -n "(down)"
    echo
  fi
  echo "safe view:  bash scripts/watch_ca_resume_progress.sh"
  echo "attach job: tmux -L ca0712 attach -t <name>   then Ctrl-b d  (勿 Ctrl-C)"
}

if [[ "$ONCE" -eq 1 ]]; then
  print_board
  exit 0
fi

while true; do
  print_board
  sleep "$INTERVAL"
done
