#!/usr/bin/env bash
# 训练进度监控入口 → 当前主线看板
# Usage:
#   bash scripts/watch_train_progress.sh
#   bash scripts/watch_train_progress.sh 2
#   bash scripts/watch_train_progress.sh --once
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT/scripts/watch_current_progress.sh" "$@"
