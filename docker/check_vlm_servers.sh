#!/usr/bin/env bash
# Quick check that VLM Flask servers are reachable (run on host or inside container).
set -euo pipefail

HOST="${VLM_SERVER_HOST:-localhost}"
FAIL=0

check_port() {
  local name="$1" port="$2"
  if python3 -c "import socket; s=socket.socket(); s.settimeout(2); s.connect(('${HOST}', ${port})); s.close()" 2>/dev/null; then
    echo "OK  ${name} :${port}"
  else
    echo "FAIL ${name} :${port} (not listening on ${HOST})"
    FAIL=1
  fi
}

check_port "GroundingDINO" 12181
check_port "BLIP2-ITM" 12182
check_port "MobileSAM" 12183
check_port "YOLOv7" 12184

if [[ "$FAIL" -ne 0 ]]; then
  echo ""
  echo "Start VLM first (keep that terminal open):"
  echo "  bash docker/run_vlm_servers_host.sh"
  exit 1
fi
