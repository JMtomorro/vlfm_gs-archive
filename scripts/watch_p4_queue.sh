#!/usr/bin/env bash
# Monitor P4 diagnosis queue: fastslow_run1 / routea_run1 vs baseline B1.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DIAG_ROOT="${DIAG_ROOT:-eval_logs/diagnosis_20260710}"
BASELINE_SR="${BASELINE_SR:-0.57}"
BASELINE_SPL="${BASELINE_SPL:-0.30}"

_run_status() {
  local d="$1"
  local base manifest n sr spl prog
  base=$(basename "$d")
  if [[ -f "$d/DONE" ]]; then
    st="done"
  elif [[ -f "$d/FAILED" ]]; then
    st="FAIL"
  else
    st="run "
  fi

  if [[ "$base" == *smoke6* ]]; then manifest="smoke6/6"
  elif [[ "$base" == *debug20* ]]; then manifest="debug20/20"
  elif [[ "$base" == *main100* ]]; then manifest="main100/100"
  else manifest="?"
  fi

  n=$(find "$d/raw_json" -maxdepth 1 -name '*.json' 2>/dev/null | wc -l | tr -d ' ')
  sr="-"
  spl="-"
  if [[ -f "$d/summary.json" ]]; then
    sr=$(python3 -c "import json; d=json.load(open('$d/summary.json')); print(f\"{d.get('sr', 0)*100:.1f}%\")")
    spl=$(python3 -c "import json; d=json.load(open('$d/summary.json')); print(f\"{d.get('spl', 0):.3f}\")")
  elif [[ -f "$d/run.log" ]]; then
    sr=$(rg -o 'Average episode success: [0-9.]+' "$d/run.log" 2>/dev/null | tail -1 | awk '{print $4*100 "%"}' || echo "-")
    spl=$(rg -o 'Average episode spl: [0-9.]+' "$d/run.log" 2>/dev/null | tail -1 | awk '{print $4}' || echo "-")
  fi

  prog=$(rg -o 'Eval episodes:.*' "$d/run.log" 2>/dev/null | tail -1 | tr -d '\r' || true)
  if [[ -z "$prog" && "$st" == "done" ]]; then
    prog="finished ($n json)"
  elif [[ -z "$prog" ]]; then
    prog="starting... json=$n"
  fi

  printf "[%s] %-55s %8s  SR=%-8s SPL=%-6s  %s\n" "$st" "$base" "$manifest" "$sr" "$spl" "$prog"
}

_find_active_run_log() {
  local label d
  for label in fastslow_run1 routea_run1; do
    [[ -d "$DIAG_ROOT/$label" ]] || continue
    while IFS= read -r d; do
      [[ -f "$d/run.log" ]] || continue
      [[ -f "$d/DONE" || -f "$d/FAILED" ]] && continue
      echo "$d/run.log"
      return 0
    done < <(find "$DIAG_ROOT/$label" -maxdepth 1 -type d -name '*__*' -printf '%T@ %p\n' 2>/dev/null | sort -rn | cut -d' ' -f2-)
  done
  return 1
}

cmd_status() {
  echo "=== P4 queue @ $(date '+%F %T') ==="
  echo "baseline B1 main100: SR=${BASELINE_SR} SPL=${BASELINE_SPL}"
  echo
  for label in fastslow_run1 routea_run1; do
    echo "--- $label ---"
    if [[ ! -d "$DIAG_ROOT/$label" ]]; then
      echo "(not started)"
      echo
      continue
    fi
    found=0
    while IFS= read -r d; do
      found=1
      _run_status "$d"
    done < <(find "$DIAG_ROOT/$label" -maxdepth 1 -type d -name '*__*' | sort)
    [[ "$found" -eq 1 ]] || echo "(no runs yet)"
    echo
  done

  if ps aux 2>/dev/null | rg -q 'run_p4_frozen_sequence|run_diagnosis_eval'; then
    echo "queue process: RUNNING"
  else
    echo "queue process: not found (finished or crashed?)"
  fi
}

cmd_tail() {
  local log
  if ! log="$(_find_active_run_log)"; then
    echo "No active run.log (all done or queue not started)." >&2
    cmd_status
    exit 1
  fi
  echo "Following: $log"
  echo "(Ctrl-C to stop)"
  tail -f "$log" | rg --line-buffered 'Eval episodes:|failed due to|Average episode success|Average episode spl|\[p4-frozen\]|\[p4-queue\]'
}

usage() {
  cat <<EOF
Usage: bash scripts/watch_p4_queue.sh [status|tail|watch]

  status   one-shot summary (default)
  tail     follow current active run.log
  watch    refresh status every 120s

Examples:
  bash scripts/watch_p4_queue.sh
  bash scripts/watch_p4_queue.sh tail
  watch -n 120 bash scripts/watch_p4_queue.sh status
EOF
}

main() {
  local cmd="${1:-status}"
  case "$cmd" in
    status) cmd_status ;;
    tail) cmd_tail ;;
    watch) watch -n 120 bash "$0" status ;;
    -h|--help) usage ;;
    *) echo "Unknown command: $cmd" >&2; usage; exit 1 ;;
  esac
}

main "$@"
