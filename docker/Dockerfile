# VLFM + Habitat 0.2.4 simulation stack (matches README / pyproject [habitat] extra)
# Build context must be the vlfm repo root:
#   docker compose -f docker/docker-compose.yml build

FROM nvidia/cuda:11.7.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8
ENV CONDA_DIR=/opt/conda
ENV PATH=/opt/conda/envs/vlfm/bin:/opt/conda/bin:$PATH
ENV VLFM_PYTHON=/opt/conda/envs/vlfm/bin/python
ENV PYTHONPATH=/workspace/vlfm

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl wget ca-certificates git \
        build-essential \
        libgl1-mesa-dev libjpeg-dev libglm-dev libgl1-mesa-glx \
        libegl1-mesa-dev mesa-utils xorg-dev freeglut3-dev \
        tmux procps \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p ${CONDA_DIR} \
    && rm /tmp/miniconda.sh \
    && ${CONDA_DIR}/bin/conda clean -afy

# Newer Miniconda requires non-interactive ToS acceptance in Docker builds
RUN ${CONDA_DIR}/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && ${CONDA_DIR}/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
    && ${CONDA_DIR}/bin/conda create -n vlfm python=3.9 -y

SHELL ["conda", "run", "--no-capture-output", "-n", "vlfm", "/bin/bash", "-c"]

# Match README: torch 1.12 + cu113
RUN pip install --no-cache-dir \
        torch==1.12.1+cu113 \
        torchvision==0.13.1+cu113 \
        --extra-index-url https://download.pytorch.org/whl/cu113

# Pre-built habitat-sim (much faster than compiling from git)
RUN conda install -y -c aihabitat -c conda-forge \
        habitat-sim=0.2.4 withbullet headless \
    && conda clean -afy

# Keep habitat-sim / LAVIS / GroundingDINO on compatible pins (numpy<2, transformers 4.26)
RUN printf '%s\n' \
        'numpy==1.26.4' \
        'scipy==1.11.4' \
        'numba==0.58.1' \
        'llvmlite==0.41.1' \
        'transformers==4.26.0' \
        'timm==0.4.12' \
        'opencv-python==4.5.5.64' \
        'spacy==3.7.5' \
        > /tmp/vlfm-constraints.txt
ENV PIP_CONSTRAINT=/tmp/vlfm-constraints.txt

# habitat-sim via conda can pull numpy/scipy; re-pin before pip deps
RUN conda install -y -c conda-forge numpy=1.26.4 scipy=1.11.4 \
    && conda clean -afy

RUN pip install --no-cache-dir \
        numpy==1.26.4 \
        scipy==1.11.4 \
        numba==0.58.1 \
        llvmlite==0.41.1 \
        transformers==4.26.0 \
        timm==0.4.12 \
        opencv-python==4.5.5.64 \
        supervision==0.6.0 \
        addict pycocotools yapf

# GroundingDINO setup.py imports torch; --no-deps avoids numpy 2.x / transformers upgrades
RUN pip install --no-cache-dir --no-build-isolation --no-deps \
        git+https://github.com/IDEA-Research/GroundingDINO.git@eeba084341aaa454ce13cb32fa7fd9282fc73a67

# spacy 3.8+ requires Python 3.10; pre-install 3.7.5 before LAVIS
RUN pip install --no-cache-dir spacy==3.7.5 \
    && pip install --no-cache-dir salesforce-lavis==1.0.2

RUN pip install --no-cache-dir \
        numpy==1.26.4 \
        scipy==1.11.4 \
        numba==0.58.1 \
        llvmlite==0.41.1 \
        transformers==4.26.0 \
        timm==0.4.12 \
        opencv-python==4.5.5.64

WORKDIR /workspace/vlfm

COPY pyproject.toml README.md LICENSE ./
COPY vlfm vlfm/
COPY config config/

RUN pip install --no-cache-dir \
        habitat-lab==0.2.420230405 \
        habitat-baselines==0.2.420230405 \
    && pip install --no-cache-dir -e . \
    && pip install --no-cache-dir --force-reinstall \
        numpy==1.26.4 \
        scipy==1.11.4 \
        numba==0.58.1 \
        llvmlite==0.41.1 \
        transformers==4.26.0 \
        timm==0.4.12 \
        opencv-python==4.5.5.64

RUN git clone --depth 1 https://github.com/WongKinYiu/yolov7.git yolov7

COPY docker/entrypoint.sh /usr/local/bin/vlfm-entrypoint.sh
RUN chmod +x /usr/local/bin/vlfm-entrypoint.sh

WORKDIR /workspace/vlfm
ENTRYPOINT ["/usr/local/bin/vlfm-entrypoint.sh"]
CMD ["bash"]
