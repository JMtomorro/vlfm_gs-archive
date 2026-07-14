#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMUX_SOCKET="${TMUX_SOCKET:-seq_focal_0713}"
SESSION="${SESSION:-seq_focal_serial_0713}"
FORCE="${FORCE:-0}"

if [[ "$FORCE" == "1" ]]; then
  echo "[kill] old seq_focal..."
  tmux -L "$TMUX_SOCKET" kill-server 2>/dev/null || true
  pkill -9 -f 'train_candidate_sequence_verifier.*sequence_tristate_focal' -u "$(whoami)" 2>/dev/null || true
  docker ps --filter name=docker-vlfm-run --format '{{.ID}}' | xargs -r docker stop 2>/dev/null || true
  sleep 2
fi

tmux -L "$TMUX_SOCKET" has-session -t "$SESSION" 2>/dev/null && [[ "$FORCE" != "1" ]] && {
  echo "[skip] already running: tmux -L $TMUX_SOCKET attach -t $SESSION"
  exit 0
}

tmux -L "$TMUX_SOCKET" new-session -d -s "$SESSION" \
  "bash '$ROOT/scripts/run_sequence_focal_serial.sh' > /tmp/seq_focal_serial.log 2>&1; exec bash"

echo "[ok] tmux -L $TMUX_SOCKET attach -t $SESSION"
echo "log: tail -f /tmp/seq_focal_serial.log"
tmux -L "$TMUX_SOCKET" ls
