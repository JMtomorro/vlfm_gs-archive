#!/usr/bin/env bash
# Fastest paper val eval: 4 GPUs in parallel (~3-4x faster than single-process).
# Prerequisite: bash docker/run_vlm_servers_host.sh
#
# Usage:
#   bash docker/run_paper_eval_fast.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec bash "$ROOT/docker/run_paper_eval_parallel.sh"
