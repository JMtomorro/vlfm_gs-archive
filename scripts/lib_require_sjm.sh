#!/usr/bin/env bash
# Source from eval/train launchers so every Docker job runs as host user sjm.
# Usage: source "$(dirname "$0")/lib_require_sjm.sh"   # from scripts/
#    or: source "$ROOT/scripts/lib_require_sjm.sh"

if [[ "$(id -un)" != "sjm" ]]; then
  echo "[vlfm] ERROR: 训练/评测必须用账户 sjm 启动，当前是 $(id -un) (uid=$(id -u))" >&2
  exit 1
fi

# Pin compose `user:` even if docker/.env is stale/missing these keys.
export HOST_UID="${HOST_UID:-$(id -u)}"
export HOST_GID="${HOST_GID:-$(id -g)}"

if [[ "$HOST_UID" != "$(id -u)" || "$HOST_GID" != "$(id -g)" ]]; then
  echo "[vlfm] WARN: HOST_UID/GID ($HOST_UID:$HOST_GID) != 当前 sjm ($(id -u):$(id -g))，已改回当前用户" >&2
  export HOST_UID="$(id -u)"
  export HOST_GID="$(id -g)"
fi
