# VLFM 核心架构与执行逻辑（代码导读）

> 面向刚跑通 smoke test 的读者。VLFM 做的是 **Zero-Shot Object Goal Navigation（ZSON / ObjectNav）**，不是经典 VLN-R2R 的「跟随自然语言路径指令」。语言在这里体现为 **BLIP2-ITM 图像-文本匹配** 和 **GroundingDINO 开放词汇检测**，而非 MP3D 上的 turn-left-at-sofa 式指令。

---

## 建议阅读顺序（按控制链路）

```
1. vlfm/run.py                          # 评估入口
2. vlfm/utils/vlfm_trainer.py           # 主循环：env.step ↔ policy.act
3. vlfm/policy/habitat_policies.py      # Habitat 观测适配 + 策略注册
4. vlfm/policy/base_objectnav_policy.py # 三阶段状态机：init → explore → navigate
5. vlfm/policy/itm_policy.py            # Frontier 打分 + 选点
6. vlfm/mapping/obstacle_map.py         # 占据图 + Frontier 提取
7. vlfm/mapping/value_map.py            # 语义价值图（视频里的 inferno 热力图）
8. vlfm/policy/utils/pointnav_policy.py  # 低层导航（ResNet PointNav）
9. habitat-lab/.../tasks/nav/nav.py     # Success / SPL 官方定义
```

---

## 第一阶段：任务定义与输入输出观测

### 1.1 目标物体如何表征？如何传入系统？

**核心变量：** `BaseObjectNavPolicy._target_object: str`

| 环节 | 文件 | 关键符号 |
|------|------|----------|
| Episode reset 时赋值 | `vlfm/policy/base_objectnav_policy.py` | `_pre_step()` → `self._target_object = observations["objectgoal"]` |
| Habitat 整数 ID → 类别名 | `vlfm/policy/habitat_policies.py` | `HabitatMixin.act()` + `HM3D_ID_TO_NAME` / `MP3D_ID_TO_NAME` |
| 检测时按类别过滤 | `vlfm/policy/base_objectnav_policy.py` | `_get_object_detections()` → `detections.filter_by_class(target_classes)` |
| ITM 文本 prompt 替换 | `vlfm/policy/itm_policy.py` | `_update_value_map()` 中 `p.replace("target_object", self._target_object.replace("|", "/"))` |

**结论：目标是文本字符串，不是预计算的 CLIP Embedding。**

数据流如下：

1. Habitat `ObjectGoalSensor` 每步输出 **整数 category ID**（配置见 `config/experiments/vlfm_objectnav_hm3d.yaml` → `objectgoal_sensor`）。
2. `HabitatMixin.act()` 读取 `observations[ObjectGoalSensor.cls_uuid]`，查表转为字符串，例如 HM3D：`["chair", "bed", "potted plant", "toilet", "tv", "couch"]`。
3. MP3D 类别名可含 `|` 分隔的同义词（如 `"table|dining table|..."`），供 GroundingDINO caption 使用。
4. **运行时**才调用 VLM：
   - **GroundingDINO / YOLOv7**：用类别名做开放词汇检测（`GroundingDINOClient.predict(img, caption=...)`）。
   - **BLIP2-ITM**：用配置里的 `text_prompt`（默认 `"Seems like there is a target_object ahead."`）替换 `target_object` 后与当前 RGB 算 cosine 相似度（`BLIP2ITMClient.cosine()`）。

Embedding 在 BLIP2-ITM **服务端**内部计算（`vlfm/vlm/blip2itm.py` → `BLIP2ITM.cosine()`），Policy 侧只传 **原始 RGB + 文本字符串**，不缓存 embedding。

### 1.2 每一步的原始观测（Observation）包含什么？

**来源 A — Habitat 仿真器传感器**（`habitat.simulator.agents.main_agent.sim_sensors`）：

| Key | 类型 / 形状 | 含义 |
|-----|-------------|------|
| `rgb` | `(H, W, 3)` uint8 | 第一视角 RGB，默认 640×480 |
| `depth` | `(H, W, 1)` float32，归一化 [0,1] | 深度图；`min_depth=0.5`, `max_depth=5.0` 米 |

**来源 B — Task Lab Sensors**（`habitat.task.lab_sensors`，见 Hydra 合并后的 config）：

| Key | 类型 | 含义 |
|-----|------|------|
| `objectgoal` | int → 被 Policy 转为 str | 目标物体类别 ID / 名称 |
| `gps` | `(2,)` float | 机器人在 episode 坐标系下的 2D 位置（Habitat 中 y 轴向西为负，Policy 会 flip） |
| `compass` | scalar float | 相对初始朝向的 yaw（弧度） |
| `heading` | scalar float | 绝对 heading，用于可视化 |
| `frontier_sensor` | `(N, 2)` float | **备用** frontier 列表；默认策略在 Policy 内部自己算 frontier，不依赖此 sensor |
| `base_explorer` | action | 仅 Oracle baseline 使用（`OracleFBEPolicy`） |

**Policy 内部缓存**（`HabitatMixin._cache_observations()` 写入 `_observations_cache`）：

```python
{
    "frontier_sensor": frontiers,           # 来自 ObstacleMap.frontiers 或 habitat sensor
    "nav_depth": observations["depth"],     # 给 PointNav 用
    "robot_xy": np.array([x, -y]),          # episode 系 2D 位姿
    "robot_heading": camera_yaw,
    "object_map_rgbd": [(rgb, depth, tf, min_d, max_d, fx, fy)],
    "value_map_rgbd": [(rgb, depth, tf, min_d, max_d, fov)],
    "habitat_start_yaw": ...,
}
```

其中 `tf_camera_to_episodic` 由 `xyz_yaw_to_tf_matrix()`（`vlfm/utils/geometry_utils.py`）从 GPS + compass + 相机高度构建，是后续所有地图融合的位姿基准。

---

## 第二阶段：状态更新与地图构建

你在视频里看到的 **障碍/占据图** 和 **语义价值图（inferno 热力图）** 分别由两个独立模块维护；**目标物体** 还有第三个 3D 点云地图。

### 2.1 语义地图与占据栅格在哪里构建？

| 地图 | 核心类 | 文件 | 更新入口 |
|------|--------|------|----------|
| **障碍 / 占据 / 已探索 / Frontier** | `ObstacleMap` | `vlfm/mapping/obstacle_map.py` | `update_map()` |
| **语义价值图（Value Map）** | `ValueMap` | `vlfm/mapping/value_map.py` | `update_map()` |
| **目标物体 3D 点云** | `ObjectPointCloudMap` | `vlfm/mapping/object_point_cloud_map.py` | `update_map()` |
| 坐标系基类 | `BaseMap` | `vlfm/mapping/base_map.py` | `_xy_to_px()` / `_px_to_xy()` |

**调用时机（每步一次）：**

```
HabitatMixin._cache_observations()
  └─ ObstacleMap.update_map(depth, tf, ...)     # 占据 + 探索 + frontier

ITMPolicyV2.act() → _update_value_map()
  └─ BLIP2ITM.cosine(rgb, prompt) → ValueMap.update_map(values, depth, tf, ...)

BaseObjectNavPolicy.act() → _update_object_map()
  └─ GroundingDINO/YOLO + MobileSAM → ObjectPointCloudMap.update_map(...)
```

**视频渲染**（`vlfm/utils/habitat_visualizer.py` → `HabitatVis.collect_data()`）从 `policy_info` 读取：
- `obstacle_map` ← `ObstacleMap.visualize()`
- `value_map` ← `ValueMap.visualize()`（带 frontier 圆点标记）

### 2.2 RGB-D + 位姿如何融合进全局 2D 地图？

**统一投影管线：**

```
depth + mask
  → get_point_cloud()          # vlfm/utils/geometry_utils.py — 针孔相机反投影
  → transform_points(tf, ...)  # 相机系 → episode 全局系
  → _xy_to_px()                # vlfm/mapping/base_map.py — 世界坐标 → 栅格像素
  → 写入对应 _map / _value_map
```

**ObstacleMap（占据图）具体逻辑** — `ObstacleMap.update_map()`：

1. 深度反投影为 3D 点云（`get_point_cloud` + `transform_points`）。
2. 按高度带 `[min_height, max_height]` 过滤（`filter_points_by_height`）→ 障碍点投影到 2D 栅格 `_map`。
3. 对障碍做膨胀（`cv2.dilate` + `agent_radius` kernel）→ 得到 `_navigable_map`（可通行区域）。
4. 用 `frontier_exploration.utils.fog_of_war.reveal_fog_of_war()` 更新 `explored_area`（机器人视野内的「已探索」区域）。
5. 调用 `detect_frontier_waypoints()`（`frontier_exploration` 库）→ `_frontiers_px` → 世界坐标 `self.frontiers`。

**ValueMap（语义图）具体逻辑** — `ValueMap.update_map()`：

1. `_process_local_data()`：把当前帧 depth 压成一行，结合 FOV 生成 **可见扇形 mask**（带中心权重 confidence）。
2. `_localize_new_data()`：按相机 yaw 旋转 mask，`place_img_in_img()` 贴到以机器人为中心的全局栅格。
3. `_fuse_new_data()`：用 BLIP2-ITM 返回的 scalar value 与历史图做 **max-confidence 融合**（或加权平均，由 `use_max_confidence` 控制）。

**ObjectPointCloudMap（目标检测图）** — 检测 mask + depth → 3D 点云 → DBSCAN 聚类 → 累积到 `clouds[target_class]`，用于 navigate 阶段的最终目标点。

---

## 第三阶段：决策规划与控制链路（核心）

### 3.0 整条控制链路总览

```mermaid
flowchart TD
    A[Habitat Env 输出 obs] --> B[VLFMTrainer 主循环]
    B --> C[HabitatITMPolicyV2.act]
    C --> D[_pre_step: reset / 缓存观测 / 建图]
    D --> E[_update_object_map: 检测目标]
    D --> F[_update_value_map: ITM 打分]
    E --> G{阶段?}
    G -->|init 前 11 步| H[TURN_LEFT ×12 全景扫描]
    G -->|未检测到目标| I[_explore: 选最佳 frontier]
    G -->|已检测到目标| J[_pointnav: 走向目标点 + STOP]
    I --> K[WrappedPointNavResNetPolicy]
    J --> K
    K --> L[离散动作 0-3]
    L --> M[env.step → 新 obs]
    M --> B
```

**主循环位置：**

| 步骤 | 文件 | 函数/类 |
|------|------|---------|
| 入口 | `vlfm/run.py` | `main()` → `execute_exp(cfg, "eval")` |
| 评估循环 | `vlfm/utils/vlfm_trainer.py` | `VLFMTrainer._eval_checkpoint()` |
| 取动作 | 同上 | `self._agent.actor_critic.act(batch, ...)` |
| 执行动作 | 同上 | `self.envs.step(step_data)` |
| 策略决策 | `vlfm/policy/base_objectnav_policy.py` | `BaseObjectNavPolicy.act()` |
| Habitat 包装 | `vlfm/policy/habitat_policies.py` | `HabitatITMPolicyV2` |

**三阶段状态机**（`BaseObjectNavPolicy.act()`）：

| 阶段 | 条件 | 行为 | 关键函数 |
|------|------|------|----------|
| **initialize** | `not _done_initializing` | 原地左转 30° × 12 步（约 360°） | `HabitatMixin._initialize()` |
| **explore** | 目标未在 `ObjectPointCloudMap` 中 | 选 frontier → PointNav | `BaseITMPolicy._explore()` |
| **navigate** | `ObjectPointCloudMap.has_object()` | 走向检测到的目标 3D 点云最近点 → STOP | `_pointnav(goal, stop=True)` |

**离散动作空间**（`habitat_policies.py` → `TorchActionIDs`）：

| ID | 动作 |
|----|------|
| 0 | STOP |
| 1 | MOVE_FORWARD（0.25 m） |
| 2 | TURN_LEFT（30°） |
| 3 | TURN_RIGHT（30°） |

### 3.1 Frontier 提取：机器人怎么知道「还能去哪探索」？

**不在 Policy 里手写几何算法**，而是：

1. `ObstacleMap.update_map()` 维护 `_navigable_map`（可通行）和 `explored_area`（已探索）。
2. `ObstacleMap._get_frontiers()` 调用 **`frontier_exploration.frontier_detection.detect_frontier_waypoints()`**：
   - 输入：可通行图 + 膨胀后的已探索区域 + 面积阈值 `area_thresh`（默认 1.5 m²）。
   - 输出：frontier 路点像素坐标 → 经 `_px_to_xy()` 转为 episode 系 `(x, y)` 列表。
3. 结果存入 `ObstacleMap.frontiers`，经 `_cache_observations()` 放入 `_observations_cache["frontier_sensor"]`。
4. `_explore()` 若 frontier 为空则直接 `STOP`。

**核心文件：**
- `vlfm/mapping/obstacle_map.py` — `ObstacleMap._get_frontiers()`, `detect_frontier_waypoints`
- 外部依赖：`frontier_exploration`（配置里还有 `FrontierSensor` / `FrontierExplorationMap` measurement，主要用于 baseline 对比和 Habitat 可视化，**V2 策略默认自算 frontier**）

### 3.2 价值评估：多个 Frontier 如何打分、选哪个？

默认 smoke test / 主实验使用 **`HabitatITMPolicyV2`**（`config/experiments/vlfm_objectnav_hm3d.yaml` → `rl.policy.name: HabitatITMPolicyV2`）。

**打分流程（V2，论文主方法）：**

```
每步 RGB
  → BLIP2ITMClient.cosine(rgb, prompt)     # vlfm/vlm/blip2itm.py
  → ValueMap.update_map(scalar, depth, tf)  # 投影到 2D 全局语义图
  → ValueMap.sort_waypoints(frontiers, radius=0.5)
  → 按 value 降序排列 frontier
  → BaseITMPolicy._get_best_frontier()     # 防循环 + 粘性选点
```

| 组件 | 文件 | 作用 |
|------|------|------|
| ITM 推理 | `vlfm/vlm/blip2itm.py` | `BLIP2ITM.cosine()` — LAVIS BLIP2 match_head=`"itc"` |
| 价值图 | `vlfm/mapping/value_map.py` | `sort_waypoints()` — 取 frontier 周围 0.5m 半径内 max value |
| 选点逻辑 | `vlfm/policy/itm_policy.py` | `_get_best_frontier()` |
| 防死循环 | `vlfm/policy/utils/acyclic_enforcer.py` | `AcyclicEnforcer.check_cyclic()` — 抑制 (位置, frontier, top2 values) 重复 |

**`_get_best_frontier()` 决策规则摘要：**

1. 若上一个 frontier 仍在列表中且 value 未显著下降（+0.01 阈值）→ **粘性跟踪**（"Sticking to last point"）。
2. 否则从高到低遍历，跳过 `AcyclicEnforcer` 判为 cyclic 的 frontier。
3. 若全部 cyclic → 选离机器人最近的 frontier。

**策略变体对比：**

| Policy | Frontier 打分方式 | 文件 |
|--------|-------------------|------|
| `HabitatITMPolicy` (V1) | 每个 frontier **首次出现时**对当前 RGB 算一次 ITM，存于 `FrontierMap` | `vlfm/mapping/frontier_map.py` |
| `HabitatITMPolicyV2` (默认) | ITM value **投影融合到 2D ValueMap**，再对 frontier 邻域采样 | `vlfm/mapping/value_map.py` |
| `HabitatITMPolicyV3` | V2 + 双通道 prompt（target / exploration），`exploration_thresh` 切换 | `ITMPolicyV3._reduce_values()` |

你在视频里看到的 **inferno 彩色语义图** 就是 `ValueMap.visualize()`；**蓝色圆点** 是当前 frontier 候选，**黄色/绿色圆点** 是当前 PointNav 子目标。

### 3.3 导航执行：选定 Frontier 后怎么走过去？如何避障？

**不是 A* / Fast Marching Method。** VLFM 使用 **预训练的 PointNav ResNet 策略** 作为低层控制器。

**调用链：**

```
_pointnav(goal_xy, stop=False/True)          # base_objectnav_policy.py
  → rho_theta(robot_xy, heading, goal)       # 极坐标目标 (距离, 角度)
  → obs = { depth: 224×224, pointgoal_with_gps_compass: [rho, theta] }
  → WrappedPointNavResNetPolicy.act()        # pointnav_policy.py
  → PointNavResNetPolicy (habitat_baselines) # 权重: data/pointnav_weights.pth
  → 输出离散动作 0-3
```

| 项目 | 说明 |
|------|------|
| **策略类型** | `habitat_baselines.rl.ddppo.policy.PointNavResNetPolicy`（ResNet18 + LSTM） |
| **权重** | `data/pointnav_weights.pth`（配置项 `pointnav_policy_path`） |
| **输入** | 224×224 depth + `(rho, theta)` 相对目标 |
| **输出** | forward / turn_left / turn_right / stop |
| **避障** | **隐式**——PointNav 在仿真 depth 上训练，靠 depth 编码障碍；**没有**显式 global path planner |
| **到达判定** | `rho < pointnav_stop_radius`（默认 0.9m）且 `stop=True` 时发出 `STOP` |
| **目标切换** | 子目标变化 >0.1m 时 `pointnav_policy.reset()` 清空 RNN hidden state |

**navigate 阶段**与 explore 共用同一 PointNav，区别是 `goal` 来自 `ObjectPointCloudMap.get_best_object()` 而非 frontier，且 `stop=True` 以触发 Habitat 的成功判定（需 STOP + 距目标 < success_distance）。

**目标检测链路**（explore → navigate 切换条件）：

```
_get_object_detections(rgb)
  → YOLOv7 (COCO 类) 或 GroundingDINO (开放词汇)
  → MobileSAM.segment_bbox() 精修 mask
  → ObjectPointCloudMap.update_map() 累积 3D 点云
  → has_object() == True  →  进入 navigate
```

相关文件：`vlfm/vlm/grounding_dino.py`, `vlfm/vlm/yolov7.py`, `vlfm/vlm/sam.py`, `vlfm/mapping/object_point_cloud_map.py`。

---

## 第四阶段：实验验证与评价指标

### 4.1 评估主入口在哪？

| 层级 | 路径 | 说明 |
|------|------|------|
| **CLI 入口** | `vlfm/run.py` | `python -m vlfm.run`（Hydra，默认 config: `config/experiments/vlfm_objectnav_hm3d.yaml`） |
| **Habitat Baselines** | `habitat_baselines.run.execute_exp()` | 根据 `habitat_baselines.evaluate=True` 走 eval 分支 |
| **Trainer** | `vlfm/utils/vlfm_trainer.py` | `@baseline_registry.register_trainer(name="vlfm")` → `VLFMTrainer._eval_checkpoint()` |
| **Smoke test 配置** | `config/experiments/vlfm_objectnav_hm3d_v2_smoke.yaml` | 2 episodes + 录像 |
| **示例脚本** | `scripts/eval_itm_policy.sh` | val_50 评估 + 录像 |

**运行前依赖：** VLM Flask 服务（`scripts/launch_vlm_servers.sh` / `docker/launch_vlm_servers.sh`）必须在 Policy HTTP 调用前就绪。

### 4.2 SR 和 SPL 在哪里计算？如何证明方法有效？

**指标不由 VLFM 自己实现**，而是 Habitat 标准 Measurement，在仿真每步 `env.step()` 后自动更新。

| 指标 | 定义位置 | 核心逻辑 |
|------|----------|----------|
| **Success (SR)** | `habitat-lab/habitat-lab/habitat/tasks/nav/nav.py` | `Success.update_metric()` — 需 `task.is_stop_called` 且 `distance_to_goal < success_distance`（默认 0.1m） |
| **SPL** | 同上 | `SPL.update_metric()` — `success × (最短路径长度 / max(最短路径, 实际路径))` |
| **Soft SPL** | 同上 | `SoftSPL` — 软化版 success |

Episode 结束时 metrics 进入 `infos[i]`，键名分别为 `"success"`, `"spl"`, `"soft_spl"`。

**VLFM 侧的聚合与打印：**

| 位置 | 文件 | 做什么 |
|------|------|--------|
| 逐 episode 打印 SR | `vlfm/utils/vlfm_trainer.py` L263-266 | `num_successes / num_total` 实时打印 |
| 全量平均 | 同上 L338-343 | `aggregated_stats` — 对所有 episode 的 `success`, `spl` 等取 mean |
| TensorBoard | 同上 L351-353 | `eval_metrics/{k}` |
| 失败分析 | `vlfm/utils/episode_stats_logger.py` | `log_episode_stats()` |
| 离线 JSON 汇总 | `scripts/parse_jsons.py` | `calculate_avg_performance()` — 打印 Success / SPL / Soft SPL 百分比 |

**领域内的有效性论证方式：**

1. 在 HM3D ObjectNav **val split** 上跑完全部 episode（`habitat_baselines.test_episode_count=-1`）。
2. 报告 **SR**（成功率）和 **SPL**（路径效率）均值，与论文 / baseline 对比。
3. 可选：按目标类别分析失败率（`parse_jsons.py` → `calculate_avg_fail_per_category()`）。
4. 定性：开启 `habitat_baselines.eval.video_option='["disk"]'` 查看 obstacle_map + value_map + 检测标注（`habitat_visualizer.py`）。

**注意：** `eval_ckpt_path_dir: data/dummy_policy.pth` 只是满足 habitat_baselines 框架的占位 checkpoint；**真正的「策略能力」来自 VLM 服务 + pointnav_weights.pth**，不是 dummy_policy 里的权重。

---

## 附录：关键配置与模块对照

| 想理解什么 | 先看哪里 |
|------------|----------|
| 默认用哪个 Policy | `config/experiments/vlfm_objectnav_hm3d.yaml` → `habitat_baselines.rl.policy.name` |
| ITM prompt 怎么写 | 同上 → `habitat_baselines.rl.policy.text_prompt` |
| 传感器列表 | Hydra 合并 config 或 `outputs/*/.hydra/config.yaml` → `habitat.task.lab_sensors` |
| VLM HTTP 端口 | 环境变量 `GROUNDING_DINO_PORT=12181`, `BLIP2ITM_PORT=12182`, `SAM_PORT=12183`, `YOLOV7_PORT=12184` |
| 与 BeliefMapNav 的关系 | 本仓库 `project/vlfm` 是 VLFM 原版；`project/BeliefMapNav` 是在此基础上的扩展 fork |

---

## 附录：单步时序（对照调试）

```
env.step(action)
  ↓
observations = { rgb, depth, objectgoal, gps, compass, heading, ... }
  ↓
HabitatITMPolicyV2.act(observations)
  ├─ _pre_step: 若 mask=0 则 _reset; _target_object ← objectgoal
  ├─ _cache_observations: depth滤波 → ObstacleMap.update_map → frontiers
  ├─ _update_value_map: BLIP2ITM → ValueMap.update_map
  ├─ _update_object_map: DINO/YOLO+SAM → ObjectPointCloudMap
  ├─ 若 init: return TURN_LEFT
  ├─ 若 explore: _get_best_frontier → _pointnav(frontier)
  └─ 若 navigate: _pointnav(target_xy, stop=True)
  ↓
PolicyActionData(actions=0|1|2|3)
  ↓
env.step → Habitat 更新 Success / SPL / distance_to_goal
```

把上述顺序对着 `vlfm_trainer.py` 的 `_eval_checkpoint()` 打断点或加 print，即可逐步验证你在 smoke test 视频里看到的每个可视化层对应哪段代码。
