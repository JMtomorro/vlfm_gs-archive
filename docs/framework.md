# VLFM 项目框架分析与跑通指南

> 文档目标：说明 VLFM 如何在 Habitat 上运行、各模块如何协作，以及如何**最大化利用本机已有 Habitat 0.3.3 环境与 HM3D 数据**跑通 `project/vlfm`。

---

## 1. VLFM 是什么

**VLFM（Vision-Language Frontier Maps）** 是一个 **零样本 Object Goal Navigation** 方法（ICRA 2024）：

- **任务**：在未见过的室内场景中，根据目标物体类别（如 chair、bed）导航到该物体附近
- **不是经典 VLN-R2R**：VLFM 的「语言」体现在 **BLIP2-ITM 图像-文本匹配** 和 **GroundingDINO 开放词汇检测**，而非跟随自然语言路径指令
- **与当前研究方向的对应**：属于 **ObjectNav + VLM** 路线，与 `Logs/0614.md` 中已搭建的 HM3D ObjectNav v2 高度相关

论文核心思路：

1. 用 depth 建 **占据/障碍地图**，检测 **frontier（探索边界）**
2. 用 **BLIP2-ITM** 对 RGB 观测打分，投影到 2D 得到 **language-grounded value map**
3. 选 value 最高的 frontier 作为子目标
4. 用预训练 **PointNav ResNet** 低层策略走向 frontier；检测到目标物体后切换为走向物体

---

## 2. 整体架构

```mermaid
flowchart TB
    subgraph Host["宿主机 / conda env"]
        RUN["python -m vlfm.run"]
        TRAINER["VLFMTrainer\n(habitat_baselines)"]
        POLICY["HabitatITMPolicyV2"]
    end

    subgraph VLM["VLM 服务层 (Flask, tmux)"]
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
        LAB["habitat-lab\nObjectNav-v1"]
        SIM["habitat-sim\nHM3D 场景"]
        DATA["data/\n场景 + episodes"]
    end

    subgraph LowLevel["低层导航"]
        PN["WrappedPointNavResNetPolicy\npointnav_weights.pth"]
    end

    RUN --> TRAINER --> POLICY
    POLICY --> OBS & VAL & FRT & OBJ
    POLICY --> GDINO & ITM & SAM & YOLO
    POLICY --> PN
    TRAINER --> LAB --> SIM --> DATA
    GDINO & ITM & SAM & YOLO -.HTTP.-> POLICY
```

### 2.1 目录结构

```
project/vlfm/
├── config/
│   ├── experiments/vlfm_objectnav_hm3d.yaml   # 主实验 Hydra 配置
│   └── tasks/pointnav_depth_hm3d.yaml
├── data/                                       # ⚠️ 运行 cwd 必须能访问此目录
│   ├── pointnav_weights.pth                    # ✅ 已有
│   ├── dummy_policy.pth                        # ❌ 需生成
│   ├── mobile_sam.pt                           # ❌ 需下载
│   ├── groundingdino_swint_ogc.pth              # ❌ 需下载
│   └── yolov7-e6e.pt                             # ❌ 需下载
├── scripts/
│   ├── launch_vlm_servers.sh                   # 启动 4 个 VLM Flask 服务
│   └── eval_itm_policy.sh                      # 评估示例
├── vlfm/
│   ├── run.py                                  # 入口：Hydra + habitat_baselines.execute_exp
│   ├── policy/
│   │   ├── habitat_policies.py                 # Habitat 适配层 + ITM 策略注册
│   │   ├── base_objectnav_policy.py            # 核心决策逻辑
│   │   └── itm_policy.py                       # ValueMap + frontier 选择
│   ├── mapping/                                # 障碍图、价值图、frontier
│   ├── vlm/                                    # VLM 客户端 + Flask 服务端
│   └── utils/vlfm_trainer.py                   # 自定义评估 Trainer（录像/visualization）
├── yolov7/                                     # ❌ 需 git clone（README 要求）
└── pyproject.toml                              # 依赖与 habitat 版本 pin
```

---

## 3. 运行时数据流（单步）

| 阶段 | 模块 | 输入 | 输出 |
|------|------|------|------|
| 1. 感知 | Habitat Env | — | RGB, Depth, GPS, Compass, objectgoal |
| 2. 建图 | `ObstacleMap` | Depth + 位姿 | 2D 占据图、已探索区域 |
| 3. Frontier | `frontier_exploration` | 占据图 | frontier 坐标列表 |
| 4. 语义价值 | `ValueMap` + BLIP2-ITM | RGB + 文本 prompt | 各 frontier 的语言 grounding 分数 |
| 5. 物体检测 | GroundingDINO + YOLOv7 + SAM | RGB + 类别名 | 目标 mask / 3D 点云 |
| 6. 决策 | `HabitatITMPolicyV2` | 上述信息 | 选 frontier 或目标点 |
| 7. 低层执行 | `WrappedPointNavResNetPolicy` | 目标 xy + 观测 | move_forward / turn / stop |
| 8. 仿真 | Habitat ObjectNav | 离散 action | 新观测、SPL/success 等指标 |

**Episode 初始化**：policy 会先 **连转 11 次**（约 360°）收集全景，再进入 explore → navigate 两阶段。

---

## 4. 与 Habitat 的集成方式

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

## 5. 本机现有环境 vs VLFM 官方要求

### 5.1 版本冲突（最大风险）

| 组件 | 本机 `habitat` 环境 | VLFM `pyproject.toml` 要求 |
|------|---------------------|----------------------------|
| Python | 3.10 | **3.9**（README） |
| habitat-lab | **0.3.3** editable | **0.2.420230405** |
| habitat-sim | **0.3.3** | **v0.2.4** (git) |
| habitat-baselines | **0.3.3** editable | **0.2.420230405** |
| PyTorch | **2.12.0+cu130** | **1.12.1+cu113** |
| transformers | 较新 | **4.26.0**（与 LAVIS/BLIP2 绑定） |

**结论**：VLFM 官方环境与本机 Habitat 0.3.3 **不直接兼容**。有两条路：

| 策略 | 做法 | 适用 |
|------|------|------|
| **A. 独立 `vlfm` 环境（推荐复现）** | 按 README 新建 conda env，装 habitat 0.2.4 + torch 1.12 | 严格复现论文数字 |
| **B. 共用 `habitat` 0.3.3 环境（推荐开发）** | `pip install -e project/vlfm` 但不装 `[habitat]` extra 里的旧版 pin；手动装 frontier_exploration 等；改 config 适配 v2 | 与现有 HM3D v2 数据统一，需自行 debug |

### 5.2 数据资源对照

| 资源 | 本机状态 | VLFM 默认期望 | 对接方式 |
|------|----------|---------------|----------|
| HM3D minival 场景 v0.2 | ✅ `/home/sjm/Habitat/dataset/HM3D` | `data/scene_datasets/hm3d/...` | symlink 到 `vlfm/data/` |
| ObjectNav episode | ✅ v2 @ `habitat-lab/data/.../v2` | **v1** @ `data/datasets/objectnav/hm3d/v1` | symlink 或改 config 用 v2 |
| HM3D train/val 全量 | ❌ | eval split=`val` 需要 | 后续按 Matterport API 下载 |
| `pointnav_weights.pth` | ✅ `vlfm/data/` | 同 | 已就绪 |
| VLM 权重 | ❌ | `data/*.pt/pth` | 按 README 下载 |
| `yolov7/`  repo | ❌ | 项目根目录 | `git clone` |
| `dummy_policy.pth` | ❌ | `data/dummy_policy.pth` | 运行 generate 脚本 |

### 5.3 数据路径约定差异

| 项目 | 数据根目录 | 运行 cwd |
|------|------------|----------|
| habitat-lab baseline | `habitat-lab/data/` | `habitat-lab/` |
| **VLFM** | **`project/vlfm/data/`** | **`project/vlfm/`** |

`vlfm/run.py` 启动时检查：

```python
assert os.path.isdir("data"), "Missing 'data/' directory!"
```

因此必须在 **`project/vlfm/`** 下执行，且 `data/` 需自洽（不能仅依赖 `habitat-lab/data/`）。

---

## 6. 推荐跑通路径（充分利用现有资源）

### 阶段 0：统一数据到 `vlfm/data/`（一次性）

```bash
cd /home/sjm/Habitat/project/vlfm
mkdir -p data/scene_datasets data/datasets/objectnav/hm3d

# 场景：复用已有 HM3D v0.2（与 ObjectNav v2 episode 一致）
ln -sfn /home/sjm/Habitat/habitat-lab/data/scene_datasets/hm3d_v0.2 \
  data/scene_datasets/hm3d_v0.2

# Episode：复用已下载的 v2
ln -sfn /home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v2 \
  data/datasets/objectnav/hm3d/v2
```

若坚持 VLFM 默认 v1 config，需额外下载 `objectnav_hm3d_v1.zip` 并放到 `data/datasets/objectnav/hm3d/v1/`（与当前 v0.2 场景语义版本不完全一致，**不推荐**）。

### 阶段 1：准备 VLFM 专用环境

**方案 A — 严格复现（独立 env）**

```bash
conda create -n vlfm python=3.9 -y
conda activate vlfm
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip install git+https://github.com/IDEA-Research/GroundingDINO.git@eeba084341aaa454ce13cb32fa7fd9282fc73a67 salesforce-lavis==1.0.2
cd /home/sjm/Habitat/project/vlfm
pip install -e ".[habitat]"    # 会装 habitat 0.2.4，与本机 habitat env 隔离
git clone https://github.com/WongKinYiu/yolov7.git
```

**方案 B — 共用本机 habitat 0.3.3（需验证）**

```bash
conda activate habitat
cd /home/sjm/Habitat/project/vlfm
pip install -e .               # 不装 [habitat] extra，避免覆盖 0.3.3
pip install git+https://github.com/naokiyokoyama/frontier_exploration.git
pip install git+https://github.com/ChaoningZhang/MobileSAM.git
pip install git+https://github.com/naokiyokoyama/depth_camera_filtering
pip install salesforce-lavis==1.0.2 transformers==4.26.0
git clone https://github.com/WongKinYiu/yolov7.git
```

同时需把 `habitat-lab` 里已有的 **`objectnav_hm3d_v2.yaml`** 等 config 对接到 VLFM（或复制/override），因 frontier_exploration 在 0.3.3 下的 API 可能与 0.2.4 不同，**需跑测试验证**。

### 阶段 2：下载缺失权重

放入 `project/vlfm/data/`：

| 文件 | 来源 |
|------|------|
| `mobile_sam.pt` | [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) |
| `groundingdino_swint_ogc.pth` | [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) |
| `yolov7-e6e.pt` | [YOLOv7 releases](https://github.com/WongKinYiu/yolov7) |

生成占位 checkpoint：

```bash
cd /home/sjm/Habitat/project/vlfm
conda activate vlfm   # 或 habitat
python -m vlfm.utils.generate_dummy_policy
# → data/dummy_policy.pth
```

### 阶段 3：启动 VLM 服务（评估前必须）

```bash
cd /home/sjm/Habitat/project/vlfm
chmod +x scripts/launch_vlm_servers.sh
./scripts/launch_vlm_servers.sh
# 等待 ~90s，tmux attach 查看 4 个服务是否就绪
```

4 个进程：GroundingDINO (12181)、BLIP2-ITM (12182)、MobileSAM (12183)、YOLOv7 (12184)。  
Policy 通过 HTTP 调用，**GPU 显存主要耗在这里**；评估时需保持 tmux session 存活。

### 阶段 4：Smoke test（minival，利用现有 v2 数据）

在 **habitat 0.3.3 + v2 配置** 下，建议 override：

```bash
cd /home/sjm/Habitat/project/vlfm
conda activate habitat   # 或 vlfm

python -m vlfm.run \
  habitat_baselines.evaluate=True \
  habitat_baselines.eval.split=val_mini \
  habitat_baselines.test_episode_count=2 \
  habitat_baselines.load_resume_state_config=False \
  habitat_baselines.num_environments=1 \
  habitat.dataset.data_path=data/datasets/objectnav/hm3d/v2/{split}/{split}.json.gz \
  habitat_baselines.eval.video_option='["disk"]' \
  habitat_baselines.video_dir=video_dir
```

若 config 中仍引用 `objectnav_hm3d`（v1），需改为 `objectnav_hm3d_v2` 或增加 Hydra search path 指向 `habitat-lab` 的 config。

### 阶段 5：完整 HM3D val 评估（论文设置）

```bash
# 需先下载 hm3d_val_v0.2 + objectnav v2 val episodes（已有 v2 episode）
python -m vlfm.run \
  habitat_baselines.eval.split=val \
  habitat_baselines.test_episode_count=-1
```

---

## 7. 标准使用流程（Checklist）

```
[ ] 1. conda activate（vlfm 或 habitat，二选一，全程一致）
[ ] 2. cd /home/sjm/Habitat/project/vlfm
[ ] 3. 确认 data/ 下：场景 symlink、episode、pointnav_weights、VLM 权重、dummy_policy
[ ] 4. 确认 yolov7/ 已 clone
[ ] 5. ./scripts/launch_vlm_servers.sh  →  等待模型加载
[ ] 6. python -m vlfm.run  (+ split / test_episode_count 等 override)
[ ] 7. 查看 video_dir/ 或终端 SPL/success 指标
[ ] 8. 评估结束：tmux kill-session 释放 GPU
```

**激活环境 vs import**：

- **Shell 层**：必须 `conda activate`，保证 `python`、`torch`、`habitat` 路径正确
- **代码层**：VLFM 通过 `import habitat`、`import habitat_baselines`、`import frontier_exploration` 工作，**不需要**手动 `sys.path` 若已 `pip install -e .`
- **工作目录**：必须是 `project/vlfm/`（`data/` 相对路径 + Hydra `config_path=../config`）

---

## 8. 配置与扩展点

| 想改什么 | 改哪里 |
|----------|--------|
| 数据集 split | `habitat_baselines.eval.split` 或 yaml |
| 使用 HM3D v2 | override `habitat.dataset.data_path` 或 defaults 改为 `objectnav_hm3d_v2` |
| ITM 文本 prompt | `habitat_baselines.rl.policy.text_prompt` |
| 策略变体 | `HabitatITMPolicy` / `V2` / `V3`（config 里 `rl.policy.name`） |
| 录像 | `habitat_baselines.eval.video_option='["disk"]'` |
| 低层 PointNav 权重 | `habitat_baselines.rl.policy.pointnav_policy_path` |
| 关闭 VQA | `use_vqa: False`（默认） |

---

## 9. 与「跑别人 VLM/VLN 模型」的关系

| 类型 | 与 VLFM 关系 |
|------|--------------|
| **VLFM 本身** | 即 `project/vlfm`，零样本 ObjectNav，上面流程即为复现路径 |
| **经典 VLN-R2R**（如 HAMT、ETPNav） | **不同 codebase**，多用 MP3D + 语言指令，不是 VLFM 这套 |
| **其他 ObjectNav + VLM** | 可能 fork habitat-lab 或自写 Env loop；集成模式类似 §7 |

接第三方仓库的通用步骤：

1. 读 README 的 habitat / sim **版本 pin** → 决定用 `vlfm` 独立 env 还是 `habitat` env  
2. 对齐 `data/` 目录结构  
3. 先跑通对方 eval，再替换为本机 symlink 的数据路径  
4. VLFM 特供：必须先起 VLM server，否则 policy 的 HTTP 调用会超时失败  

---

## 10. 当前项目缺口汇总

| 类别 | 状态 |
|------|------|
| VLFM 源码 clone | ✅ `project/vlfm` |
| `pointnav_weights.pth` | ✅ |
| VLM 权重 (SAM/DINO/YOLO) | ❌ |
| `dummy_policy.pth` | ❌ |
| `yolov7/` | ❌ |
| `data/` 与 habitat-lab 数据 symlink | ❌ 待做 |
| VLM tmux 服务 | ❌ 未启动 |
| VLFM 独立 conda env | ❌ 未建（可选） |
| habitat 0.2.4 vs 0.3.3 对齐 | ⚠️ 未验证 |
| HM3D val 全量场景 | ❌ |
| 完整 val 评估 | ❌ |

---

## 11. 建议执行顺序（最小可行 → 完整复现）

1. **数据 symlink** → `vlfm/data/` 指向现有 HM3D v0.2 + ObjectNav v2  
2. **下载 VLM 权重 + clone yolov7 + 生成 dummy_policy**  
3. **选环境**：优先试 `habitat` 0.3.3 + `pip install -e .`；若 frontier_exploration / API 报错，再建 `vlfm` 0.2.4 环境  
4. **启动 VLM servers** → smoke test `val_mini` 2 episodes  
5. **下载 hm3d_val_v0.2** → 完整 `val` 评估  
6. 对比论文 SPL，再考虑改 prompt / 策略变体  

---

## 12. 参考命令速查

```bash
# 环境
conda activate habitat    # 或 vlfm

# 数据链接（一次性）
cd /home/sjm/Habitat/project/vlfm
ln -sfn /home/sjm/Habitat/habitat-lab/data/scene_datasets/hm3d_v0.2 data/scene_datasets/hm3d_v0.2
ln -sfn /home/sjm/Habitat/habitat-lab/data/datasets/objectnav/hm3d/v2 data/datasets/objectnav/hm3d/v2

# 占位 policy
python -m vlfm.utils.generate_dummy_policy

# VLM 服务
./scripts/launch_vlm_servers.sh

# 评估（minival smoke test）
python -m vlfm.run \
  habitat_baselines.eval.split=val_mini \
  habitat_baselines.test_episode_count=2 \
  habitat_baselines.load_resume_state_config=False \
  habitat.dataset.data_path=data/datasets/objectnav/hm3d/v2/{split}/{split}.json.gz
```

---

## 13. 相关文档

- VLFM 官方说明：`project/vlfm/README.md`
- 本机 Habitat 搭建记录：`Logs/0614.md`
- ObjectNav v2 配置：`habitat-lab/habitat-lab/habitat/config/benchmark/nav/objectnav/objectnav_hm3d_v2.yaml`
