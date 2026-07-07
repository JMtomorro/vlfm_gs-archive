# VLFM Docker 环境

在 **独立容器** 里跑 VLFM 官方栈（Python 3.9 + Habitat 0.2.4 + torch 1.12），与本机 `habitat` 0.3.3 conda 环境 **互不干扰**。宿主机只需保留 HM3D 场景和 ObjectNav episode，通过 volume 挂进容器。

## 前置条件

1. **Docker**（已安装）
2. **NVIDIA 驱动 + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)**（VLM 与仿真需要 GPU）

   Ubuntu 安装示例：

   ```bash
   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
   curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
     sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
     sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```
3. 宿主机已有数据（可复用 `habitat-lab/data/`）：
   - HM3D v0.2 场景
   - ObjectNav HM3D **v2** episodes（含 `val_mini`）
4. `project/vlfm/data/` 下权重（`vlfm_gs/data` 是指向它的软链）：

```bash
cd /home/sjm/Habitat/project/vlfm/data

wget -O mobile_sam.pt \
  https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt

# 注意：不要用 raw/main/weights/...（404），官方在 GitHub Releases
wget -O groundingdino_swint_ogc.pth \
  https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth

wget -O yolov7-e6e.pt \
  https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-e6e.pt
```

`pointnav_weights.pth` 已在仓库 `data/` 中。

验证 GPU：

```bash
docker run --rm --gpus all nvidia/cuda:11.7.1-base-ubuntu22.04 nvidia-smi
```

## 1. 配置路径

```bash
cd /home/sjm/Habitat/project/vlfm_gs
cp docker/.env.example docker/.env
# 按需修改 HM3D_SCENES / OBJECTNAV_DATA
```

## 2. VLFM 基线镜像

```bash
# 已有 vlfm:habitat0.2.4 时不要重建；直接复用原 VLFM Docker 环境。
docker image ls vlfm:habitat0.2.4
```

镜像内容：`habitat-sim 0.2.4`（conda 预编译包）、`habitat-lab/baselines 0.2.4`、`pip install -e vlfm`、`yolov7` clone。
这套环境继续用 `torch 1.12.1+cu113` 跑 VLFM/Habitat；不要为了 gsplat 升级它。

## 2B. 双容器 gsplat 服务

真实 gsplat 光栅化放到独立服务容器，避免 `torch 2.8.0` 破坏 VLFM 旧依赖链。服务镜像只装 CUDA 12.8、torch 2.8、gsplat 和 Flask，不装 Habitat/LAVIS/GroundingDINO。

```bash
cd /home/sjm/Habitat/project/vlfm_gs
docker compose -f docker/docker-compose.gsplat-service.yml build
bash docker/run_gsplat_service_host.sh
```

该脚本会后台启动 `gsplat-service` 并等待 `http://127.0.0.1:18080/health` 通过。
查看服务日志：

```bash
docker compose -f docker/docker-compose.gsplat-service.yml logs -f gsplat-service
```

服务启动后检查：

```bash
curl http://127.0.0.1:18080/health
```

期望至少看到：

```text
"cuda_available": true
"torch_version": "2.8.0+cu128"
```

VLFM 侧用原 `vlfm:habitat0.2.4` 镜像运行 `vlfm_gs` 代码，并通过 `backend=rpc` 连接该服务。

## 3. 进入容器

**GPU（跑 VLM / 仿真，需 nvidia-container-toolkit）：**

```bash
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm vlfm bash
```

**仅检查 Python 导入（无 GPU 也可）：**

```bash
docker compose -f docker/docker-compose.yml run --rm vlfm bash
```

如果使用双容器 gsplat，不要在 VLFM 容器里检查/安装 gsplat；检查服务：

```bash
curl http://127.0.0.1:18080/health
```

首次进入会自动生成 `data/dummy_policy.pth`（若不存在）。

## 4. 启动 VLM 服务

**终端 A**（容器内或 `docker compose run`）：

```bash
bash docker/launch_vlm_servers.sh
# 等待 ~90s 模型加载
```

原版 `scripts/launch_vlm_servers.sh` 依赖 tmux；Docker 内推荐用 `docker/launch_vlm_servers.sh`（后台进程，Ctrl+C 统一退出）。

## 5. Smoke test（终端 B）

另开一个 shell 进同一容器，或再 `docker compose run`：

```bash
bash docker/check_vlm_servers.sh   # 先确认 12181-12184 可连
bash docker/run_smoke_test.sh
```

## 5B. GS RPC 主动感知 smoke

**终端 A** — gsplat 服务：

```bash
cd /home/sjm/Habitat/project/vlfm_gs
bash docker/run_gsplat_service_host.sh
```

**终端 B** — VLM 服务（原 VLFM Docker）：

```bash
cd /home/sjm/Habitat/project/vlfm_gs
bash docker/run_vlm_servers_host.sh
```

**终端 C** — eval，仍用 `vlfm:habitat0.2.4` 跑 VLFM，只把 GS backend 指到 RPC：

```bash
cd /home/sjm/Habitat/project/vlfm_gs
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm vlfm bash -lc \
'python -m vlfm.run --config-name=experiments/vlfm_gs_active_perception \
  gs_active_perception.enabled=true \
  gs_active_perception.backend=rpc \
  gs_active_perception.remote_backend=gsplat \
  gs_active_perception.remote_url=http://127.0.0.1:18080 \
  habitat_baselines.test_episode_count=1 \
  habitat_baselines.eval.video_option="[disk]"'
```

## 6. 论文 val 评估（v1 / 2000 episodes）

**两个终端都必须用 compose（已配置 `network_mode: host`）**，这样终端 A 的 VLM 与终端 B 的 eval 共用宿主机 `localhost`。

**终端 A** — VLM（保持运行）：

```bash
bash docker/run_vlm_servers_host.sh
```

**终端 B** — 评估：

```bash
bash docker/check_vlm_servers.sh
bash docker/run_paper_eval_host.sh 2    # 先试 2 条
bash docker/run_paper_eval_host.sh        # 全量 2000 条
```

若报 `Connection refused` on `localhost:12182`：说明 VLM 未启动，或没用 `docker compose run`（宿主机上跑 eval 连不到容器内 VLM）。

## 7. 完整评估（v2 override，旧说明）

```bash
python -m vlfm.run \
  habitat.dataset.data_path=data/datasets/objectnav/hm3d/v2/{split}/{split}.json.gz \
  habitat.dataset.scenes_dir=data/scene_datasets/hm3d_v0.2 \
  habitat.dataset.content_scenes_path=data/scene_datasets/hm3d_v0.2/{scene}
```

`val` split 需要下载 HM3D val 全量场景。

## 目录与挂载

| 容器路径 | 来源 |
|----------|------|
| `/workspace/project` | 整个宿主机 `project/` 目录 |
| `/workspace/project/vlfm_gs` | 当前实验代码目录，作为 `VLFM_WORKDIR` |
| `/workspace/project/vlfm` | 原 VLFM 基线目录，提供 `data/` 与 `yolov7/` 软链目标 |
| `data/scene_datasets/hm3d_v0.2` | 宿主机 HM3D 场景 |
| `${HM3D_RAW}`（同宿主机绝对路径） | minival 绝对 symlink 的目标目录 |
| `data/datasets/objectnav/hm3d/v2` | 宿主机 ObjectNav v2 |
| `data/datasets/objectnav/hm3d/v1` | 宿主机 ObjectNav v1（论文 2000 val） |
| `data/scene_datasets/hm3d/val` | `${HM3D_RAW}/val`（v1 episode 路径 `hm3d/val/...`） |
| `data/scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json` | `${HM3D_RAW}` 下全局场景配置 |
| `/root/.cache` | 宿主机 `${VLFM_CACHE}`（HuggingFace / torch hub / LAVIS 模型缓存） |

## 常见问题

| 问题 | 处理 |
|------|------|
| `unknown or invalid runtime name: nvidia` | 不要用旧 `runtime: nvidia`；用 `-f docker/docker-compose.gpu.yml`（`gpus: all`） |
| `could not select device driver "" with capabilities: [[gpu]]` | 安装 nvidia-container-toolkit 并 `sudo systemctl restart docker` |
| `TypeError` in `scipy/interpolate/_fitpack_impl.py` | numpy 2.x 与旧 scipy 冲突；`docker compose ... build` 重建镜像（已 pin numpy 1.26.4 + scipy 1.11.4） |
| `No module named habitat` | 用本 compose 镜像，勿混用裸 ubuntu 镜像 |
| VLM HTTP 超时 | 先起 `launch_vlm_servers.sh`，等模型加载完 |
| 缺 VLM 权重 | 下载到宿主机 `data/`，compose 会通过 repo bind 带进容器 |
| 新容器 VLM 重新下载 ~2GB | 确认 `docker/.env` 中 `VLFM_CACHE` 已设置；首次下载会写入该目录，之后重建容器可复用 |
| `can't unbox array from PyObject`（frontier_detection） | 已默认 `NUMBA_DISABLE_JIT=1`（compose + entrypoint + sitecustomize）；重建 eval 容器即可。若仍报错：`pip install --force-reinstall numba==0.58.1 numpy==1.26.4` |
| `Missing ... scene ... invalid scene name` / scene `.glb` not found | `hm3d_v0.2/minival/*` 多为指向 `HM3D_RAW` 的**绝对 symlink**；在 `docker/.env` 设置 `HM3D_RAW` 并**重建容器**（`docker compose run` 会带上该挂载） |
| 与 conda `habitat` 0.3.3 冲突 | 无冲突；Docker 是独立 0.2.4 栈 |

## 与本机 0.3.3 的关系

- **Docker**：严格复现 VLFM 论文环境（推荐跑 VLFM）
- **conda `habitat` 0.3.3**：官方 ObjectNav v2 / baseline / 自研策略

数据 symlink 在宿主机配一次，两个环境共用同一份 HM3D 文件。
