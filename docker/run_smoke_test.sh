#!/usr/bin/env bash
# Minimal ObjectNav smoke test inside the container (needs VLM servers in another shell).
set -euo pipefail

VLFM_WORKDIR="${VLFM_WORKDIR:-/workspace/vlfm}"
cd "${VLFM_WORKDIR}"

SMOKE_EP=data/smoke_episodes/hm3d/minival_smoke.json.gz
SCENE=data/scene_datasets/hm3d_v0.2/val/00808-y9hTuugGdiq/y9hTuugGdiq.basis.glb

if [[ ! -f "${SMOKE_EP}" ]]; then
    echo "Missing ${SMOKE_EP}"
    echo "Generate on the host:"
    echo "  python3 docker/generate_smoke_episodes.py"
    exit 1
fi

if [[ ! -r "${SCENE}" ]]; then
    echo "Scene not readable: ${SCENE}"
    echo "HM3D minival dirs are often absolute symlinks into the host HM3D tree."
    echo "Set HM3D_RAW in docker/.env and recreate the container, e.g.:"
    echo "  HM3D_RAW=/home/sjm/Habitat/dataset/HM3D"
    exit 1
fi

python -m vlfm.run --config-name=experiments/vlfm_objectnav_hm3d_v2_smoke
