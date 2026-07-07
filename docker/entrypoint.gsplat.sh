#!/usr/bin/env bash
set -euo pipefail

VLFM_WORKDIR="${VLFM_WORKDIR:-/workspace/project/vlfm_gs}"
cd "${VLFM_WORKDIR}"
export PYTHONPATH="${VLFM_WORKDIR}:${PYTHONPATH:-}"
export NUMBA_DISABLE_JIT=1

SITE="$("${VLFM_PYTHON}" -c 'import site; print(site.getsitepackages()[0])')"
install -m 644 "${VLFM_WORKDIR}/docker/sitecustomize.py" "${SITE}/sitecustomize.py"

if [[ ! -d data ]]; then
    mkdir -p data
fi

mkdir -p data/scene_datasets data/datasets/objectnav/hm3d

if [[ ! -f data/dummy_policy.pth ]]; then
    echo "[vlfm-gsplat] Generating data/dummy_policy.pth ..."
    if ! "${VLFM_PYTHON}" -m vlfm.utils.generate_dummy_policy; then
        echo "[vlfm-gsplat] Warning: full config generation failed; writing minimal placeholder."
        "${VLFM_PYTHON}" -c 'import torch; torch.save({"config": {}, "extra_state": {"step": 0}, "state_dict": {}}, "data/dummy_policy.pth")'
    fi
fi

exec "$@"
