#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CONFIG=""
MANIFEST=""
GPU=""
SEED="100"
OUTPUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --manifest)
      MANIFEST="$2"
      shift 2
      ;;
    --gpu)
      GPU="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --output)
      OUTPUT="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$CONFIG" || -z "$MANIFEST" || -z "$GPU" || -z "$OUTPUT" ]]; then
  echo "Usage: bash scripts/run_diagnosis.sh --config <config/experiments/*.yaml|name> --manifest <manifest.json> --gpu <id> --seed <n> --output <eval_logs/diagnosis_20260710/label>" >&2
  exit 1
fi

CONFIG_NAME="$(basename "$CONFIG")"
CONFIG_NAME="${CONFIG_NAME%.yaml}"
LABEL="$(basename "$OUTPUT")"

python scripts/validate_run_inputs.py \
  --config "config/experiments/${CONFIG_NAME}.yaml" \
  --manifest "$MANIFEST"

exec bash scripts/run_diagnosis_eval.sh "$CONFIG_NAME" "$MANIFEST" "$LABEL" "$GPU" "$SEED"
