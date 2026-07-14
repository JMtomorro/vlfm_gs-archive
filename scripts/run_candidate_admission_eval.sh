#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: bash scripts/run_candidate_admission_eval.sh <mode> <manifest-json> <label> <gpu> [seed]"
  exit 1
fi

MODE="$1"
MANIFEST="$2"
LABEL="$3"
GPU="$4"
SEED="${5:-100}"

case "$MODE" in
  disabled)
    CONFIG="candidate_admission_disabled"
    ;;
  passthrough)
    CONFIG="candidate_admission_passthrough"
    ;;
  oracle_frame)
    CONFIG="candidate_admission_oracle_frame"
    ;;
  oracle_track)
    CONFIG="candidate_admission_oracle_track"
    ;;
  rule)
    CONFIG="candidate_admission_rule"
    ;;
  learned)
    CONFIG="candidate_admission_learned"
    MODEL_CKPT="${MODEL_CKPT:-/workspace/project/vlfm_gs/eval_logs/candidate_learning_round1/candidate_mlp.pt}"
    export EXTRA_HYDRA_OVERRIDES="${EXTRA_HYDRA_OVERRIDES:-candidate_admission.verifier.model_path=${MODEL_CKPT}}"
    ;;
  learned_revoke)
    CONFIG="candidate_admission_learned_revoke"
    MODEL_CKPT="${MODEL_CKPT:-/workspace/project/vlfm_gs/eval_logs/candidate_learning_round1/candidate_mlp.pt}"
    export EXTRA_HYDRA_OVERRIDES="${EXTRA_HYDRA_OVERRIDES:-candidate_admission.verifier.model_path=${MODEL_CKPT}}"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    exit 1
    ;;
esac

exec bash scripts/run_diagnosis_eval.sh "$CONFIG" "$MANIFEST" "$LABEL" "$GPU" "$SEED"
