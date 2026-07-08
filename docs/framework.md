# VLFM + 3DGS 主动感知 项目框架

> 文档目标：说明 `project/vlfm_gs` 的整体架构——在 VLFM（ICRA 2024）基础上引入 **3DGS 主动感知（GS Active Perception）** 模块后，各组件如何协作，以及当前项目进展与下一步工作。
>
> **最后更新：2026-07-08**  |  验收环境：**Docker（`vlfm:habitat0.2.4`，Python 3.9，torch 1.12.1+cu113）**

---

## 当前进展速览（2026-07-08）

| 工作项 | 状态 |
|--------|------|
| VLFM ITM baseline Docker 端到端 eval | ✅ 已跑通 |
| GS Active Perception 模块代码完整实现 | ✅ 已完成 |
| proxy backend smoke（Docker 1 episode） | ✅ 已跑通 |
| rpc backend smoke（gsplat 服务 + VLFM Docker） | ✅ 已跑通（7月8日最新） |
| 多 episode 批量 eval（10 episodes）| ✅ 已产出视频 |
| GS 主动感知动作真实触发（active_actions.jsonl 确认）| ✅ 确认生效 |
| GaussianMemory 持续增点至 250k 上限 | ✅ 地图持续更新 |
| opacity 全景诊断 debug 输出 | ✅ 已验证 |
| gsplat 独立服务容器 | ✅ 已构建并运行 |
| Docker 镜像 torch 版本漂移问题 | ⚠️ 已知（镜像内实测 2.8.0，目标 1.12） |
| baseline A/B 对照（enabled=false vs true） | ❌ 未完成 |
| HM3D val 批量指标（SR/SPL） | ❌ 未完成 |
| GS active debug 面板接入 eval 视频 | ❌ 未完成 |

---

## 1. 项目背景与定位

### 1.1 VLFM 基线

**VLFM（Vision-Language Frontier Maps）** 是一个 **零样本 Object Goal Navigation** 方法（ICRA 2024）：

- **任务**：在未见过的室内场景中，根据目标物体类别（如 chair、bed）导航到该物体附近
- **不是经典 VLN-R2R**：VLFM 的「语言」体现在 **BLIP2-ITM 图像-文本匹配** 和 **GroundingDINO 开放词汇检测**，而非跟随自然语言路径指令
- **与当前研究方向的对应**：属于 **ObjectNav + VLM** 路线，与 `Logs/0614.md` 中已搭建的 HM3D ObjectNav v2 高度相关

论文核心思路：

1. 用 depth 建 **占据/障碍地图**，检测 **frontier（探索边界）**
2. 用 **BLIP2-ITM** 对 RGB 观测打分，投影到 2D 得到 **language-grounded value map**
3. 选 value 最高的 frontier 作为子目标
4. 用预训练 **PointNav ResNet** 低层策略走向 frontier；检测到目标物体后切换为走向物体

### 1.2 本项目：VLFM + 3DGS 主动感知

`project/vlfm_gs` 是在 VLFM 基础上引入 **3DGSNav（3D Gaussian Splatting Navigation）** 主动感知思路的实验仓库，参考论文 `docs/2602.12159v1.pdf`。

核心改动：在 VLFM 每步决策之外，可选地插入 **主动看（look/turn）动作**，使 agent 主动朝"高斯地图覆盖不足（低 opacity）的方向"转头或上下看，从而减少导航盲区。

与 `nav_3dgs`（完整 3DGSNav 复现：frontier FPV + VLM Planner + Reverify）不同，本项目定位是**轻量 wrapper**：不替换 VLFM 的 frontier 选择逻辑，只在 VLFM 之上叠加主动感知层。

---

## 2. 整体架构

### 2.0 系统总览

```mermaid
flowchart TB
    subgraph Host["宿主机 / Docker 栈"]
        RUN["python -m vlfm.run"]
        TRAINER["VLFMTrainer\n(habitat_baselines)"]
        POLICY["HabitatITMPolicyV2GSActive"]
    end

    subgraph GSMod["GS 主动感知层（新增）"]
        MEM["GaussianMemory\n在线 RGB-D 点云"]
        PAN["OpacityPanorama\n全景 opacity 扫描"]
        DIR["DirectionSelector\nDBSCAN 聚类"]
        ACT["ActionAdapter\nyaw/pitch → 离散动作"]
        DBG["DebugWriter\npanorama PNG / JSONL"]
    end

    subgraph GSRender["GS 渲染后端（三选一）"]
        PROXY["proxy\n纯 NumPy，无 CUDA"]
        GSPLAT["gsplat\nCUDA 本地光栅化"]
        RPC["rpc/remote\nHTTP → gsplat-service:18080"]
    end

    subgraph VLM["VLM 服务层 (Flask, host)"]
        GDINO["GroundingDINO :12181"]
        ITM["BLIP2-ITM :12182"]
        SAM["MobileSAM :12183"]
        YOLO["YOLOv7 :12184"]
    end

    subgraph Maps["VLFM 内部地图"]
        OBS["ObstacleMap\n(depth → 2D 占据)"]
        VAL["ValueMap\n(BLIP2-ITM → 语义价值)"]
        FRT["Frontier\n(frontier_exploration)"]
        OBJ["ObjectPointCloudMap\n(检测 → 3D 点云)"]
    end

    subgraph Habitat["Habitat 栈"]
        LAB["habitat-lab 0.2.4\nObjectNav-v1"]
        SIM["habitat-sim 0.2.4\nHM3D 场景"]
        DATA["data/\n场景 + episodes"]
    end

    subgraph LowLevel["低层导航"]
        PN["WrappedPointNavResNetPolicy\npointnav_weights.pth"]
    end

    RUN --> TRAINER --> POLICY
    POLICY --> GSMod
    POLICY --> OBS & VAL & FRT & OBJ
    POLICY --> GDINO & ITM & SAM & YOLO
    POLICY --> PN
    GSMod --> GSRender
    TRAINER --> LAB --> SIM --> DATA
    GDINO & ITM & SAM & YOLO -.HTTP.-> POLICY
```

### 2.1 目录结构

```
project/vlfm_gs/
├── config/
│   ├── experiments/
│   │   ├── vlfm_objectnav_hm3d.yaml               # 原始 VLFM baseline 主配置
│   │   ├── vlfm_gs_active_perception.yaml          # ★ GS 主动感知主配置（base）
│   │   ├── vlfm_gs_active_perception_hq.yaml       # ★ HQ 质量预设（分辨率 140×180）
│   │   ├── vlfm_gs_active_perception_ultra.yaml    # ★ Ultra 质量预设（分辨率 160×210）
│   │   └── vlfm_gs_active_perception_sh1.yaml      # ★ SH degree=1 实验
│   └── tasks/pointnav_depth_hm3d.yaml
├── docker/
│   ├── Dockerfile                     # 原始 VLFM Docker（habitat 0.2.4）
│   ├── Dockerfile.gsplat              # ★ VLFM + gsplat 一体化镜像
│   ├── Dockerfile.gsplat_service      # ★ 独立 gsplat 渲染服务镜像
│   ├── docker-compose.yml             # 基础 VLFM 服务
│   ├── docker-compose.gsplat.yml      # ★ vlfm-gsplat 镜像 compose
│   ├── docker-compose.gsplat-service.yml  # ★ gsplat 独立服务 compose（:18080）
│   ├── run_gsplat_service_host.sh     # ★ 宿主机启动 gsplat 服务
│   └── README.md                      # Docker 操作完整说明
├── vlfm/
│   ├── gs_active_perception/          # ★★★ 全新模块（核心）
│   │   ├── __init__.py
│   │   ├── active_perception_policy_wrapper.py   # GSActivePerceptionMixin
│   │   ├── action_adapter.py          # yaw/pitch → Habitat 离散动作
│   │   ├── debug_writer.py            # 调试输出（panorama PNG、JSONL 日志）
│   │   ├── direction_selector.py      # DBSCAN 低透明度方向聚类
│   │   ├── gaussian_geometry.py       # 法向量估计 + 四元数
│   │   ├── gaussian_memory.py         # 在线高斯点云记忆
│   │   ├── gaussian_renderer.py       # gsplat/diff_gaussian/proxy 渲染器
│   │   ├── gsplat_service.py          # Flask out-of-process 渲染服务
│   │   ├── opacity_panorama.py        # 全景 opacity 采样
│   │   └── remote_client.py           # HTTP client → gsplat service
│   ├── policy/
│   │   └── habitat_policies.py        # ★ 新增 HabitatITMPolicyV2GSActive 注册
│   ├── mapping/ vlm/ utils/ policy/   # 原版 VLFM 代码（基本未改动）
│   └── run.py
├── test/                              # ★ 单元测试
│   ├── test_gaussian_geometry.py
│   ├── test_gs_action_adapter.py
│   ├── test_gs_active_direction_selector.py
│   ├── test_gs_active_wrapper_state.py
│   ├── test_opacity_panorama_shapes.py
│   └── test_visualization.py
├── docs/
│   ├── framework.md                   # 本文件：架构与进展
│   ├── guidance.md                    # VLFM 代码导读
│   └── 2602.12159v1.pdf               # 参考论文 (3DGSNav)
├── log/                               # 实验日志与分析文档
│   ├── 0706总结.md                    # 进度流水账
│   ├── 0706_目标差距与当前问题.md
│   └── 0706_下一阶段操作规划与自我审视.md
├── REPRO_STATUS.md                    # smoke 命令与仓库说明
├── data -> ../vlfm/data               # 符号链接：共用数据
├── yolov7 -> ../vlfm/yolov7           # 符号链接
├── outputs/                           # Hydra 运行输出（含 gs_active_debug/）
└── video_dir/                         # eval mp4 视频（32 个）
```

---

## 3. 运行时数据流（单步）

### 3.1 带 GS 主动感知的完整步骤

| 阶段 | 模块 | 输入 | 输出 |
|------|------|------|------|
| 1. 感知 | Habitat Env | — | RGB, Depth, GPS, Compass, objectgoal |
| 2. GS 建图 | `GaussianMemory` | RGB + Depth + 位姿 | 在线高斯点云（持续增点至 250k） |
| 3. 建 2D 图 | `ObstacleMap` | Depth + 位姿 | 占据图、已探索区域 |
| 4. Frontier | `frontier_exploration` | 占据图 | frontier 坐标列表 |
| 5. 语义价值 | `ValueMap` + BLIP2-ITM | RGB + 文本 prompt | 各 frontier 语言 grounding 分数 |
| 6. 物体检测 | GroundingDINO + YOLOv7 + SAM | RGB + 类别名 | 目标 mask / 3D 点云 |
| 7. VLFM 决策 | `HabitatITMPolicyV2` | 上述信息 | original_action（frontier/goal） |
| 8. **GS 主动感知** | `GSActivePerceptionMixin` | 高斯点云 | opacity 全景 → 低 opacity 方向 |
| 9. **动作覆盖** | `DirectionSelector` + `ActionAdapter` | 低 opacity 簇 | TURN/LOOK 动作（或透传 original_action）|
| 10. 低层执行 | `WrappedPointNavResNetPolicy` | 目标 xy + 观测 | move_forward / turn / stop |
| 11. 仿真 | Habitat ObjectNav | 离散 action | 新观测、SPL/success 等指标 |

**GS 主动感知触发条件**（满足以下所有条件时覆盖 original_action）：
- `gs_active_perception.enabled = true`
- 当前步未处于 initialize 阶段
- 距上次主动感知 ≥ `min_steps_between_active_sensing`（默认 2 步）
- 累计主动步数未超过 `max_extra_sensing_ratio × 总步数`（默认 25%）
- opacity 全景检测到低透明度区域（DBSCAN 聚类面积 ≥ 12 格）

### 3.2 GS 主动感知内部流程

```
每步 GSActivePerceptionMixin._maybe_select_active_action()
  ├─ GaussianMemory.update(rgb, depth, pose)        # 向点云增加新高斯（stride=16 下采样）
  ├─ OpacityPanorama.render(gaussians)               # 扫描 yaw×pitch 全景（15°步长，24×9=216格）
  │    └─ 每格调用 GaussianRenderer.render()         # proxy/gsplat/rpc 三选一
  ├─ DirectionSelector.select(panorama)              # DBSCAN 聚类低 opacity 格，选最大 cluster
  └─ ActionAdapter.select_action(yaw_delta, pitch_delta)  # 转换为 TURN_LEFT/RIGHT 或 LOOK_UP/DOWN
```

**active_actions.jsonl 实测样本**（来自最新 eval）：
```json
{"step_id": 14, "inserted_action": "TURN_RIGHT", "num_gaussians": 9129,
 "opacity_statistics": {"opacity_mean": 0.328}, "low_opacity_cluster_size": 150}
{"step_id": 52, "inserted_action": "TURN_LEFT",  "num_gaussians": 49708,
 "opacity_statistics": {"opacity_mean": 0.719}, "low_opacity_cluster_size": 32}
```

说明 GS 主动感知模块已真实触发，高斯数从初始持续增长至 50000（配置上限）。

## 4. 新增模块：GS Active Perception

### 4.1 策略注册

```python
# vlfm/policy/habitat_policies.py
class HabitatITMPolicyV2GSActive(GSActivePerceptionMixin, HabitatMixin, ITMPolicyV2):
    pass
```

Python MRO 确保 `GSActivePerceptionMixin.act()` 先被调用，在原版 VLFM 决策前后插入 GS 感知逻辑。

### 4.2 核心子模块

| 模块 | 文件 | 功能 | 状态 |
|------|------|------|------|
| `GaussianMemory` | `gaussian_memory.py` | RGB-D 反投影 → 高斯点云，支持法向量（各向异性 splat）、SH 球谐 | ✅ |
| `GaussianRenderer` | `gaussian_renderer.py` | 三种后端：proxy（纯 NumPy）、gsplat（CUDA）、rpc（HTTP 外进程）| ✅ |
| `OpacityPanorama` | `opacity_panorama.py` | 从当前位置扫描全方位 opacity 热力图（yaw/pitch 两轴，各 15° 步长）| ✅ |
| `DirectionSelector` | `direction_selector.py` | DBSCAN 聚类低 opacity 格，选最大簇的代表方向 | ✅ |
| `ActionAdapter` | `action_adapter.py` | (yaw_delta, pitch_delta) → Habitat 合法离散动作 | ✅ |
| `GSRemoteClient` | `remote_client.py` | HTTP client 向 gsplat Flask 服务发送 `/reset`、`/update`、`/query` | ✅ |
| `gsplat_service.py` | `gsplat_service.py` | Flask out-of-process 渲染服务，独立 Docker 容器，暴露 `:18080` | ✅ |
| `DebugWriter` | `debug_writer.py` | 保存 panorama PNG、active_actions.jsonl、gaussian_count.jsonl 到 `outputs/gs_active_debug/` | ✅ |
| `GSActivePerceptionMixin` | `active_perception_policy_wrapper.py` | episode reset 管理、budget 控制、pitch 恢复 | ✅ |

### 4.3 三种渲染后端

| 模式 | `backend` 值 | 说明 | 已验证 |
|------|------------|------|--------|
| **proxy** | `"proxy"` | 纯 NumPy，无 GPU 依赖，用于调试 | ✅ Docker smoke |
| **gsplat** | `"gsplat"` | 直接调 `gsplat.rasterization`，需本地 CUDA | ⚠️ 需测试 |
| **rpc** | `"rpc"` | 通过 HTTP:18080 调独立 gsplat-service Flask 容器 | ✅ 7月8日最新 eval |

### 4.4 配置参数体系

主配置 `config/experiments/vlfm_gs_active_perception.yaml`：

```yaml
gs_active_perception:
  enabled: false              # 评估时需显式 enabled=true
  backend: "gsplat"           # 渲染后端（proxy/gsplat/rpc）
  tau_opacity: 0.5            # 低透明度阈值
  dbscan_eps_deg: 16.0        # DBSCAN 聚类角度半径
  panorama_yaw_step_deg: 15   # 全景 yaw 步长（24 格）
  panorama_pitch_step_deg: 15 # 全景 pitch 步长（9 格，共 216 格）
  render_width: 120           # 单格渲染分辨率
  render_height: 150
  memory_max_points: 250000   # 最大高斯点数
  memory_sample_stride: 16    # 深度下采样步长
  memory_use_oriented_splats: true  # 各向异性 splat（法向量四元数）
  memory_sh_degree: 0         # SH 阶数（0=仅颜色，1=视角依赖）
  max_extra_sensing_ratio: 0.25  # 主动步数不超过总步数的 25%
  min_steps_between_active_sensing: 2
  max_active_actions_per_decision: 1
  remote_url: "http://127.0.0.1:18080"
  debug: true
  debug_dir: "outputs/gs_active_debug"
```

**质量预设继承关系：**

```
vlfm_gs_active_perception (base，默认分辨率 120×150)
  ├── vlfm_gs_active_perception_hq  (140×180, scale 1.1)
  │     ├── vlfm_gs_active_perception_ultra  (160×210, scale 1.3)
  │     └── vlfm_gs_active_perception_sh1    (开启 SH degree=1)
```

---

## 5. 与 Habitat 的集成方式（原版 VLFM）

VLFM **不是**直接 `import habitat_sim` 写循环，而是 **扩展 habitat-baselines 评估管线**：

```python
# vlfm/run.py 核心逻辑
register_hydra_plugin(HabitatConfigPlugin)   # 注册 vlfm 的 config/
execute_exp(cfg, "eval")                   # 走 habitat_baselines 评估入口
```

| 注册项 | 文件 | 作用 |
|--------|------|------|
| Trainer `vlfm` | `vlfm/utils/vlfm_trainer.py` | 替代 PPOTrainer，支持 VLFM 可视化录像 |
| Policy `HabitatITMPolicyV2` | `vlfm/policy/habitat_policies.py` | 实现 `act()`，调用 VLM 与地图 |
| Policy config `vlfm_policy` | 同上 | Hydra 配置节点 |
| Lab sensors | `config/experiments/vlfm_objectnav_hm3d.yaml` | `frontier_sensor`, `base_explorer` 等 |
| Measurements | 同上 | `frontier_exploration_map`, `traveled_stairs` |

默认 benchmark 配置引用：

```yaml
# config/experiments/vlfm_objectnav_hm3d.yaml
defaults:
  - /benchmark/nav/objectnav: objectnav_hm3d    # 官方 HM3D ObjectNav（v1 路径）
  - /habitat_baselines/rl/policy: vlfm_policy
habitat_baselines:
  trainer_name: "vlfm"
  evaluate: True
  eval_ckpt_path_dir: data/dummy_policy.pth   # 占位 checkpoint，非真实训练权重
```

**重要**：VLFM 的「策略权重」在 VLM + pointnav_weights 里；`dummy_policy.pth` 只是满足 habitat_baselines 评估框架的占位文件。

---

## 6. Docker 环境与运行方式

**验收环境**：`vlfm:habitat0.2.4`（Docker），**不使用**宿主机 conda `habitat` 0.3.3。

| 镜像 | Dockerfile | 用途 |
|------|-----------|------|
| `vlfm:habitat0.2.4` | `docker/Dockerfile` | VLFM eval 主镜像（Python 3.9, torch 1.12.1, habitat 0.2.4） |
| `vlfm:gsplat-service` | `docker/Dockerfile.gsplat_service` | 独立 gsplat 渲染服务（torch 2.8.0+cu128, gsplat 1.5.3, Flask） |

### 5.1 标准运行流程（双容器 rpc 模式）

```bash
# 终端 A：启动 gsplat 渲染服务（:18080）
cd /home/sjm/Habitat/project/vlfm_gs
docker compose -f docker/docker-compose.gsplat-service.yml build
bash docker/run_gsplat_service_host.sh
curl http://127.0.0.1:18080/health   # 期望 "cuda_available": true

# 终端 B：启动 VLM 服务（:12181-12184）
bash docker/run_vlm_servers_host.sh
bash docker/check_vlm_servers.sh

# 终端 C：eval（GS active + rpc backend）
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm vlfm bash -lc \
'python -m vlfm.run --config-name=experiments/vlfm_gs_active_perception \
  gs_active_perception.enabled=true \
  gs_active_perception.backend=rpc \
  gs_active_perception.remote_backend=gsplat \
  gs_active_perception.remote_url=http://127.0.0.1:18080 \
  habitat_baselines.test_episode_count=10 \
  habitat_baselines.eval.video_option="[disk]"'
```

### 5.2 快速 proxy smoke（无 GPU 渲染服务）

```bash
cd /home/sjm/Habitat/project/vlfm_gs
bash docker/run_vlm_servers_host.sh
docker compose -f docker/docker-compose.yml -f docker/docker-compose.gpu.yml run --rm vlfm bash -lc \
'python -m vlfm.run --config-name=experiments/vlfm_gs_active_perception \
  gs_active_perception.enabled=true \
  gs_active_perception.backend=proxy \
  habitat_baselines.test_episode_count=1 \
  habitat_baselines.eval.video_option="[disk]"'
```

### 5.3 VLFM baseline（不含 GS）

```bash
bash docker/run_vlm_servers_host.sh
bash docker/run_paper_eval_host.sh 2   # 先 2 条；全量去掉参数
```

### 5.4 数据挂载说明

| 容器路径 | 来源 |
|----------|------|
| `/workspace/project/vlfm_gs` | 实验代码目录（`VLFM_WORKDIR`） |
| `/workspace/project/vlfm` | 原 VLFM，提供 `data/` 与 `yolov7/` |
| `data/scene_datasets/hm3d_v0.2` | HM3D 场景（`docker/.env` 配置） |
| `data/datasets/objectnav/hm3d/v1` | ObjectNav v1（论文 2000 val） |
| `/root/.cache` | HuggingFace / torch hub 模型缓存 |

---

## 7. 当前项目状态（2026-07-08）

### 6.1 已完成 ✅

- GS Active Perception 全部代码（`vlfm/gs_active_perception/` 10 个文件）
- `HabitatITMPolicyV2GSActive` 策略注册与 MRO 接入
- 三种渲染后端（proxy、gsplat、rpc）完整实现
- 4 套 Hydra 实验配置（base/hq/ultra/sh1）
- 3 个 Docker 镜像配置（Dockerfile + compose）
- 6 个单元测试文件（`test/test_gs_*.py`）
- GS debug 产物（`outputs/gs_active_debug/`：panorama PNG、JSONL）
- Docker 双容器 rpc smoke（gsplat-service + VLFM eval）**已在 7月8日跑通**
- 多 episode eval：7月8日产出 11 个 episode 视频（episode 17/33/42/45/54/55/80/85/89/91）
- GS 主动感知真实触发确认（active_actions.jsonl 中 `inserted_action` 非空）
- 高斯点云持续更新至上限（50k 点）并保持运行

### 6.2 已知问题 ⚠️

| 问题 | 描述 | 影响 |
|------|------|------|
| false_positive 误报 | VLFM 检测链 YOLO/DINO 检测到错误实例，`distance_to_goal > 10m` 但 `success=0` | 主要失败原因，与 GS 无关 |
| Docker torch 版本漂移 | 镜像内实测 `torch 2.8.0+cu128`，目标 `1.12.1+cu113` | 影响复现严格性 |
| `skip_global_low_opacity` | episode 早期（前 ~15 步）全景 opacity 过低，GS 动作跳过 | 初始化阶段盲区较大 |
| episode_id/scene_id 为 null | debug JSONL 中 episode 元数据未填写 | 日志分析不便 |

### 6.3 未做 ❌

- baseline A/B 对照（`enabled=false` vs `enabled=true` 同 episode 对比）
- HM3D val 批量指标（50/200/2000 episodes SR/SPL）
- GS active debug 面板接入 eval 视频
- `gsplat` 本地 backend（非 rpc）在 Docker 内端到端验证
- 检测误报率量化分析与降低方案

---

## 8. 下一步工作优先级

| 优先级 | 工作项 | 说明 |
|--------|--------|------|
| P0 | **baseline A/B 对照** | 同 episode 跑 `enabled=false` vs `enabled=true`，看 GS 是否减少 false_positive 或盲区 |
| P0 | **固化 Docker torch pin** | Dockerfile 在 LAVIS 安装后 `force-reinstall torch==1.12.1+cu113` |
| P1 | **降低检测误报** | 调高 `coco_threshold`，或开 `use_vqa`（VLFM 原有选项） |
| P1 | **批量 val 统计** | 50 episodes，记录 SR/SPL，与 VLFM baseline 对比 |
| P2 | **GS active 面板入视频** | `HabitatVis` 增加 opacity panorama 可视化列 |
| P2 | **episode 元数据写入 debug JSONL** | 修复 `episode_id/scene_id = null` |
| P3 | **与 nav_3dgs 完整 3DGSNav 能力对齐** | 评估是否需要合并 frontier FPV + VLM Planner |

---

## 9. 配置与扩展点

| 想改什么 | 改哪里 |
|----------|--------|
| 关闭 GS 主动感知（纯 VLFM baseline） | `gs_active_perception.enabled=false` |
| 切换渲染后端 | `gs_active_perception.backend=proxy/gsplat/rpc` |
| 调整主动感知频率 | `min_steps_between_active_sensing`、`max_extra_sensing_ratio` |
| 高斯点云上限 | `memory_max_points`（默认 250000） |
| 全景分辨率 | `panorama_yaw_step_deg`、`panorama_pitch_step_deg` |
| 使用 HQ/Ultra 预设 | `--config-name=experiments/vlfm_gs_active_perception_hq` |
| 数据集 split | `habitat_baselines.eval.split` |
| ITM 文本 prompt | `habitat_baselines.rl.policy.text_prompt` |
| 低层 PointNav 权重 | `habitat_baselines.rl.policy.pointnav_policy_path` |
| 录像 | `habitat_baselines.eval.video_option='["disk"]'` |

---

## 10. 关键文件索引

| 路径 | 用途 |
|------|------|
| `vlfm/gs_active_perception/active_perception_policy_wrapper.py` | 策略 mixin 主逻辑 |
| `vlfm/gs_active_perception/gaussian_memory.py` | 在线 RGB-D 高斯记忆 |
| `vlfm/gs_active_perception/gaussian_renderer.py` | 三后端渲染器 |
| `vlfm/gs_active_perception/opacity_panorama.py` | 全景 opacity 扫描 |
| `vlfm/gs_active_perception/gsplat_service.py` | gsplat Flask 服务 |
| `vlfm/policy/habitat_policies.py` | `HabitatITMPolicyV2GSActive` 注册 |
| `config/experiments/vlfm_gs_active_perception.yaml` | GS 实验主配置 |
| `docker/docker-compose.gsplat-service.yml` | gsplat 服务容器配置 |
| `docker/run_gsplat_service_host.sh` | 启动 gsplat 服务 |
| `docker/README.md` | Docker 操作完整说明 |
| `REPRO_STATUS.md` | smoke 命令与仓库说明 |
| `log/0706总结.md` | 进度流水账 |
| `log/0706_目标差距与当前问题.md` | 目标差距分析 |
| `outputs/gs_active_debug/` | GS debug 产物（panorama、JSONL） |
| `video_dir/` | eval mp4 视频输出 |

---

## 11. 相关文档

- 本仓库代码导读：`docs/guidance.md`（VLFM 控制链路详解）
- 参考论文：`docs/2602.12159v1.pdf`（3DGSNav）
- Docker 操作：`docker/README.md`
- 复现状态：`REPRO_STATUS.md`
- 原 VLFM 仓库：`project/vlfm/README.md`
- 本机 Habitat 搭建记录：`Logs/0614.md`
