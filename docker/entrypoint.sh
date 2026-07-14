#!/usr/bin/env bash
set -euo pipefail

VLFM_WORKDIR="${VLFM_WORKDIR:-/workspace/vlfm}"
cd "${VLFM_WORKDIR}"
export PYTHONPATH="${VLFM_WORKDIR}:${PYTHONPATH:-}"
export NUMBA_DISABLE_JIT=1

# Non-root: keep caches / home on the mounted volume (not under /root).
export HOME="${HOME:-/workspace/cache/home}"
export HF_HOME="${HF_HOME:-/workspace/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/workspace/cache/torch}"
mkdir -p "${HOME}" "${HF_HOME}" "${TORCH_HOME}"

# Pin numba/numpy and patch frontier_exploration for all Python workers (see vlfm issue #81)
SITE="$("${VLFM_PYTHON}" -c 'import site; print(site.getsitepackages()[0])')"
if [[ -w "${SITE}" ]]; then
    install -m 644 "${VLFM_WORKDIR}/docker/sitecustomize.py" "${SITE}/sitecustomize.py"
    # Force pin: unpinned numba (e.g. 0.60) breaks frontier_exploration @njit kernels.
    "${VLFM_PYTHON}" -m pip install -q --no-cache-dir --force-reinstall \
        "numpy==1.26.4" "numba==0.58.1" "llvmlite==0.41.1"
else
    # Host-UID containers cannot write /opt/conda; use user site instead.
    USER_SITE="$("${VLFM_PYTHON}" -c 'import site; print(site.getusersitepackages())')"
    mkdir -p "${USER_SITE}"
    install -m 644 "${VLFM_WORKDIR}/docker/sitecustomize.py" "${USER_SITE}/sitecustomize.py"
    echo "[vlfm-docker] Non-root mode: sitecustomize → ${USER_SITE} (skip system pip reinstall)"
fi

if [[ ! -d data ]]; then
    mkdir -p data
fi

mkdir -p data/scene_datasets data/datasets/objectnav/hm3d

if [[ ! -f data/dummy_policy.pth ]]; then
    echo "[vlfm-docker] Generating data/dummy_policy.pth ..."
    if ! "${VLFM_PYTHON}" -m vlfm.utils.generate_dummy_policy; then
        echo "[vlfm-docker] Warning: full config generation failed; writing minimal placeholder."
        "${VLFM_PYTHON}" -c 'import torch; torch.save({"config": {}, "extra_state": {"step": 0}, "state_dict": {}}, "data/dummy_policy.pth")'
    fi
fi

exec "$@"
