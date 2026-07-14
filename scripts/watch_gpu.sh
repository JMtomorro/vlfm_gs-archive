#!/usr/bin/env bash
# GPU 监控 — 启动 nvitop
# Usage: bash scripts/watch_gpu.sh
# 退出: nvitop 内按 q，或 Ctrl-C
set -euo pipefail

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "错误: 未找到 nvidia-smi，请先安装 NVIDIA 驱动。" >&2
  exit 1
fi

if ! command -v nvitop >/dev/null 2>&1; then
  echo "错误: 未找到 nvitop。请先运行: pip install -U nvitop" >&2
  exit 1
fi

exec nvitop
