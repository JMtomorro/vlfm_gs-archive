# 2026-07-11 Target Candidate 调用链与 ACCEPT/DEFER/REJECT 改造分析

> **日期**：2026-07-11  
> **项目**：`project/vlfm_gs`  
> **默认策略**：`HabitatITMPolicyV2Aware`（诊断/Oracle 实验配置中 `route_a_enabled: false`）  
> **本文性质**：只读代码定位，**不修改代码**  

---

## 0. 总览

Target candidate 从「检测器输出」到「PointNav navigate/STOP」的主路径可以概括为：

```text
Habitat step
  → HabitatMixin.act()                     # objectgoal id → 类名
  → BaseObjectNavPolicy.act()              # 每步主循环
      → _pre_step() → _cache_observations() # RGB/depth/GPS/Oracle sensors
      → _update_object_map()               # 检测 → SAM → (OCV) → 写入 object map
      → _get_target_object_location()      # 读 object map（+ OCP/OLM Oracle）
      → mode: initialize | explore | navigate
      → _pointnav(goal, stop=?)            # PointNav RNN + STOP
```

**模式切换条件**（`base_objectnav_policy.py::act`，约 L171–179）：

| 条件 | mode | 动作来源 |
|------|------|----------|
| `not _done_initializing` | `initialize` | `_initialize()`（转圈） |
| `goal is None` | `explore` | `_explore()` → frontier PointNav |
| `goal is not None` | `navigate` | `_pointnav(goal[:2], stop=True)` |

其中 `goal is None` 等价于 `not _object_map.has_object(_target_object)`（在无 Oracle last_meter 提前给点时）。

---

## 1. 完整调用链（按时间顺序）

### 1.1 评测入口 → Policy

| 层级 | 文件 | 函数/类 | 作用 |
|------|------|---------|------|
| CLI | `vlfm/run.py` | Hydra main | 加载 `config/experiments/*.yaml` |
| Trainer | `vlfm/utils/vlfm_trainer.py` | `VLFMTrainer._eval_checkpoint` | Habitat vector env 逐步 `act` |
| Registry | `habitat_baselines` | `execute_exp` | 标准 eval 循环 |
| Policy 注册 | `vlfm/policy/habitat_policies.py` | `HabitatITMPolicyV2Aware` | 诊断/基线默认 policy |

**MRO（方法解析顺序，影响 hook 叠加）**：

```text
HabitatITMPolicyV2Aware
  → AwarePolicyMixin          # Route A / Phase0 候选日志（诊断基线中 RA 关闭）
  → HabitatMixin              # Habitat 观测缓存、objectgoal 转字符串
  → ITMPolicyV2               # ValueMap + frontier explore
  → BaseObjectNavPolicy       # 检测、object map、mode、PointNav
  → Phase0DiagnosisMixin      # act() 末尾 record_step（通过 Aware 继承链上的 super）
```

> 注：`Phase0DiagnosisMixin` 在 `AwarePolicyMixin` 的基类链上；`act()` 最外层由 `Phase0DiagnosisMixin` 包一层，在 step 结束后写 `target_detected` / `nav_mode` 等。

---

### 1.2 单步 `act()` 主循环

**文件**：`vlfm/policy/base_objectnav_policy.py`  
**函数**：`BaseObjectNavPolicy.act()`（L147–194）

```text
act()
├─ _pre_step(observations, masks)
│   ├─ episode reset 时 _reset() → ObjectPointCloudMap.reset()
│   └─ _cache_observations()          # HabitatMixin L201–280
│       ├─ rgb, depth, gps, compass → robot_xy, tf_camera_to_episodic
│       ├─ ObstacleMap.update_map()   # frontier 几何（与 candidate 并行）
│       ├─ object_map_rgbd = [(rgb, depth, tf, min_d, max_d, fx, fy)]
│       └─ oracle_* → _observations_cache（OCV/OCP/STOP 用）
│
├─ for each object_map_rgbd frame:
│   └─ _update_object_map(rgb, depth, tf, ...)   # 见 §1.3
│
├─ goal = _get_target_object_location(robot_xy)  # 见 §1.5
│
├─ if not _done_initializing:
│       mode=initialize;  action=_initialize()
│   elif goal is None:
│       mode=explore;      action=_explore()      # ITMPolicyV2 L64–74
│   else:
│       mode=navigate;    action=_pointnav(goal[:2], stop=True)
│
├─ _get_policy_info(); nav_mode / target_detected 写入 policy_info
└─ return pointnav_action
```

**Explore 分支**（`vlfm/policy/itm_policy.py::_explore`）：

```text
_explore()
├─ frontiers = obstacle_map.frontiers
├─ best_frontier = _get_best_frontier()   # ValueMap ITM 排序 + 防循环
└─ _pointnav(best_frontier, stop=False)   # 不向 Habitat 发 STOP
```

**Navigate 分支**（`base_objectnav_policy.py::_pointnav`，L539–579）：

```text
_pointnav(goal, stop=True)
├─ rho, theta = rho_theta(robot_xy, heading, goal)
├─ if rho < pointnav_stop_radius and stop:
│       return STOP（经 _maybe_apply_oracle_stop 可选拦截）
└─ else:
        return pointnav_policy.act(depth, pointgoal)  # 预训练 PointNav RNN
```

Route A 开启时，`AwarePolicyMixin._pointnav` 会额外门控 STOP（`allow_stop`）；**诊断基线/OCV 配置中 `route_a_enabled: false`**，走基类逻辑。

---

### 1.3 检测 → SAM → Object Map（核心候选管道）

**文件**：`vlfm/policy/base_objectnav_policy.py`  
**函数**：`_update_object_map()`（L582–673）

外层包装：**`vlfm/aware/aware_policy_mixin.py::_update_object_map`**（L96–158）在 `super()` 返回后，用**本帧 top detection** 写 Phase0 `target_candidate` 事件（与是否写入 map 无关，见 §4/Q6）。

```text
_update_object_map(rgb, depth, tf, min_depth, max_depth, fx, fy)
│
├─ [1] detections = _get_object_detections(rgb)          # L612
│       └─ _get_object_detections() L310–330
│           ├─ HM3D：YOLOv7Client.predict(img)           # COCO 类优先
│           ├─ 非 COCO / fallback：GroundingDINOClient
│           ├─ filter_by_class(target_classes)
│           └─ filter_by_conf(_coco_threshold | _non_coco_threshold)
│
├─ [2] self._object_masks = zeros(H,W)                   # 本帧可视化用
│
├─ [3] for idx in range(detections.num_detections):      # 逐框处理
│       │
│       ├─ bbox_denorm = detections.boxes[idx] * [w,h,w,h]
│       ├─ object_mask = MobileSAMClient.segment_bbox(rgb, bbox_denorm)   # L623
│       │
│       ├─ [可选] VQA（_use_vqa）：BLIP2 问句确认，否 → continue   # L639–648
│       │
│       ├─ [4] OCV hook:
│       │       if not _maybe_apply_oracle_candidate_validation(...):
│       │           continue    # ★ 不写 map
│       │
│       ├─ [5] self._object_masks[object_mask>0] = 1     # 仅通过者参与可视化
│       └─ [6] self._object_map.update_map(              # ★ 持久化入口
│               self._target_object, depth, object_mask, tf, ...)
│
└─ [7] self._object_map.update_explored(tf, max_depth, cone_fov)  # 见 §2
```

**ObjectPointCloudMap 内部**（`vlfm/mapping/object_point_cloud_map.py::update_map`，L32–75）：

```text
update_map(object_name, depth, mask, tf, ...)
├─ local_cloud = depth+mask → 点云 → DBSCAN 滤波
├─ 每检测赋予 range_id（最后一列）：
│     在范围内 → 1.0；过远/偏移 → random id（用于后续按批删除）
├─ global_cloud = transform_points(tf, local_cloud)
├─ if 最近点距相机 < 1.0m → return（太近不信任）
└─ clouds[object_name] = concat 或 新建     # ★ 假候选首次落盘
```

---

### 1.4 Mode 切换与 `has_object` 的关系

| 信号 | 定义位置 | 含义 |
|------|----------|------|
| `has_object(target)` | `ObjectPointCloudMap.has_object` L29–30 | `target in clouds and len>0` |
| `goal` | `_get_target_object_location` L241–260 | 有 object 则 `get_best_object` 或 Oracle 点 |
| `target_detected` | `_get_policy_info` L271 | 同 `has_object` |
| `navigate` mode | `act` L177–179 | **`goal is not None`**，非「本帧刚检测到」 |

**重要**：一旦任一历史帧把点写入 `clouds[target]`，`has_object` 即 True，直到 `reset()` 或 `update_explored` 删掉**特定 range_id 批次**（且仅对「原 out-of-range」批次有效）。

---

### 1.5 `_get_target_object_location` 与 Oracle 旁路

**文件**：`base_objectnav_policy.py` L241–260

```text
_get_target_object_location(position)
├─ [OLM] oracle.type==last_meter → _oracle_last_meter_point()
├─ if has_object(target):
│     ├─ [OCP] oracle.type==candidate_position → _oracle_candidate_point()
│     └─ else → _object_map.get_best_object(target, position)  # 2D 目标 + 滞后
└─ else → None  → explore
```

**Route A 开启时**（`aware_policy_mixin.py::_get_target_object_location`，L193–266）：

```text
legacy_goal = super()._get_target_object_location()   # 仍依赖 has_object
├─ if legacy_goal: on_detection() → TargetHypothesisMemory
├─ verify_and_arbitrate()（TCP / 语义）
└─ graded_goal = TargetCommitmentPolicy.get_nav_goal()
    ├─ None → 强制回到 explore（即使 object map 有点）
    └─ ndarray → navigate 目标
```

诊断基线 / OCV：**`route_a_enabled: false`** → 直接返回 `legacy_goal`，无 hypothesis 门控。

---

### 1.6 PointNav STOP 与 Habitat Success

```text
navigate 模式
  → _pointnav(goal, stop=True)
      → rho < pointnav_stop_radius (默认 0.9m)
          → _stop_action (STOP=0)
          → _called_stop = True
          → [Oracle STOP] _maybe_apply_oracle_stop 可能替换为 turn/move

Habitat Success 测量（外部）
  → is_stop_called AND distance_to_goal < success_distance (~0.1m)
```

---

## 2. 七个重点问题

### Q1. 假候选第一次被持久化的位置

**精确位置**：

```text
vlfm/mapping/object_point_cloud_map.py :: ObjectPointCloudMap.update_map()
  L72–75:  self.clouds[object_name] = concat(...) 或 首次赋值
```

**触发前提**（同一帧、同一检测框）：

1. `_get_object_detections` 未过滤掉该框；
2. MobileSAM 产出 `object_mask`；
3. （可选）VQA 通过；
4. **`_maybe_apply_oracle_candidate_validation` 返回 True**（未开 OCV 时恒 True）；
5. `update_map` 内未因「距相机 <1m」提前 return。

**更早的「非持久」状态**：

- `detections` / `object_mask` / `_object_masks` 仅本步有效；
- `AwarePolicyMixin` 写的 Phase0 `target_candidate` 事件进 `events.jsonl`，**不进 object map**。

**结论**：假阳性 SR 损失的第一落点是 **`clouds[_target_object]` 点云拼接**；之后 `has_object()==True` 即可触发 navigate，与「本帧是否又检测到」解耦。

---

### Q2. Object map 是否支持删除/降级候选

| 能力 | 是否支持 | 实现 |
|------|----------|------|
| 整类清空 | ✅ | `reset()` / episode 结束 |
| 按检测批次删除 | **部分** | `update_explored()` L102–132：仅删除「当初标记为 out-of-range（range_id≠1）」且「现在进入 FOV 近距」的批次 |
| 删除已接受的 in-range 假候选 | ❌ | 无 API |
| 降级/置信度 | ❌ | `clouds` 无状态字段，只有 XYZ + range_id |
| 按实例 ID 管理 | ❌ | 每 **target_class** 一条大点云 |

**Route A 侧**（与 object map **并行**，诊断基线默认关闭）：

- `TargetHypothesisMemory` 可将 hypothesis 标为 `REJECTED`、`PENDING` 降级等；
- 但 **不反向删除** `ObjectPointCloudMap.clouds` 中已写入的点。

**结论**：当前 object map 是 **append-only + 有限 prune**；无法对「已写入的真/假 in-range 候选」做显式撤销，这是 OCV 挡当前帧仍救不回历史 FP 的根因之一。

---

### Q3. 同一实例跨帧如何聚合

#### A. ObjectPointCloudMap（生产路径，始终启用）

```text
每帧每个通过门槛的检测框
  → 独立 range_id（最后一列）
  → concat 到 clouds[target_class]   # 不区分实例，只按类合并

读取目标点：
  get_target_cloud() → 若有 in-range 点则只保留 range_id==1
  get_best_object()  → 全 cloud 上取距 agent 最近簇代表点 + last_target_coord 滞后（Δ<0.1m 或 远距小抖动不更新）

跨帧「同一物体」：
  → 无显式 track id；几何上靠多次检测点云堆叠 + 取最近点
  → DBSCAN 每帧单次检测内聚类，帧间不关联
```

#### B. TargetHypothesisMemory（仅 `route_a_enabled: true`）

```text
observe_detection(centroid_xy, ...)
  → _match_existing(): 距已有 hypothesis centroid < match_distance_m (默认 1.0m)
  → 命中：detection_count++，centroid 0.7/0.3 EMA，temporal_consistency 上升
  → 未命中：新建 hypothesis_id
```

#### C. Phase0 / Oracle 日志（观测用）

- 每步 `target_candidate` 事件（detector_confidence、bbox、gt_semantic_overlap）；
- OCV `pass_true_candidate` / `block_false_candidate` 按**步+框**记录，无 track id。

---

### Q4. OCV hook 位于写入前还是写入后

**写入前（gate）**。

```text
base_objectnav_policy.py::_update_object_map  L650–656

if not _maybe_apply_oracle_candidate_validation(...):
    continue    # 跳过 update_map

_maybe_apply_oracle_candidate_validation  L404–467
  → 比对 SAM mask 与 oracle_target_mask 重叠率
  → overlap < threshold → return False → 不写入
  → overlap >= threshold → return True  → 允许写入
```

**不在写入后回滚**；`update_explored` 是独立的几何启发式 prune，与 OCV 无关。

**配置**：`config/experiments/oracle_candidate_validate.yaml` → `oracle.type: candidate_validate`。

---

### Q5. Candidate 被拦后是否仍通过其它旁路进入导航

分场景：

#### 5.1 本帧被 OCV 拦截（`continue`）

| 旁路 | 是否可进 navigate | 说明 |
|------|-------------------|------|
| 同帧其它检测框 | 可能 | 若另一框 overlap 够高仍会 `update_map` |
| 历史已写入 object map | **会** | `has_object` 仍为 True，`get_best_object` 仍返 goal |
| ValueMap / frontier | 否 | explore 分支，不触发 target navigate |
| `target_hypothesis` / Route A | 诊断基线关闭 | 若开启：`legacy_goal` 仍可能非 None，但 `get_nav_goal` 可返回 None 挡住 |
| Oracle candidate_position | 否（对 navigate 触发） | 仍要求 `has_object`；只替换 goal 坐标 |
| Phase0 `target_candidate` 日志 | 是（仅日志） | `AwarePolicyMixin` 对** top detection** 记事件，**不驱动导航** |

#### 5.2 基线（无 OCV）

- 检测框一旦 `update_map`，无第二道门；
- **唯一 navigate 入口**：`clouds[target]` 非空 → `goal != None`。

**结论**：OCV 是 **per-detection 写入前门**；**不能清除历史 FP 点云**。被拦仅阻止**本次** concat；若之前已有假点云，navigate 仍会启动。这也是 OCV main100 仍有 harmed 3 集的原因之一。

---

### Q6. 哪些现有字段可直接用于 candidate track

#### 6.1 检测/SAM 阶段（每框）

| 字段 | 位置 | 用途 |
|------|------|------|
| `detections.boxes[idx]` | `ObjectDetections` | 归一化 xyxy |
| `detections.logits[idx]` | 同上 | detector confidence |
| `detections.phrases[idx]` | 同上 | 类名/短语 |
| `object_mask` | `_update_object_map` 局部变量 | SAM mask，可算 area |
| `detector_confidence` / `detector_phrase` | 传入 OCV hook | Oracle 事件 |

#### 6.2 Object map 点云

| 字段 | 位置 | 用途 |
|------|------|------|
| `clouds[class]` | `ObjectPointCloudMap` | N×4：`[x,y,z, range_id]` |
| `range_id`（最后一列） | `update_map` L51–61 | **同一次检测批次**标识；`1.0`= in-range |
| `last_target_coord` | `get_best_object` | 导航目标滞后，非 track |
| `get_target_cloud()` | 过滤 `range_id==1` | 导航/几何特征 |

#### 6.3 Phase0 事件（`phase0_collector.py`）

`record_target_candidate`（L77–104）已有：

- `step`, `target_category`, `detector_confidence`, `bbox_xyxy`
- `gt_semantic_match`, `gt_semantic_overlap`（有 oracle mask 时）
- 预留空位：`mask_area`, `depth_valid_ratio`, `estimated_centroid`, `gt_instance_id`, `candidate_to_gt_distance`, `candidate_navigable`, `agent_to_candidate_geodesic`

Oracle 事件（`record_oracle_event`）：`oracle_event_type`, `gt_mask_overlap`, `detector_confidence`, `detector_phrase`。

#### 6.4 Route A hypothesis（`route_a_enabled: true` 时）

| 字段 | 位置 |
|------|------|
| `hypothesis_id` | `TargetHypothesis` |
| `state` | weak_hint / pending / soft_commit / verified / rejected |
| `centroid_xy`, `detection_count`, `last_seen_step` | 跨帧聚合 |
| `confidence`, `detector_confidence`, `geometry_confidence`, `temporal_consistency` | 打分 |
| `metadata.semantic_score` | TCP 语义 |

#### 6.5 Policy info / episodes

- `policy_info.target_detected`, `target_point_cloud`, `nav_goal`, `rho_theta`, `stop_called`, `nav_mode`
- `events.jsonl` / `episodes.jsonl` 由 trainer 落盘

**最适合做 track 骨架的现有键**：`range_id`（检测批次）+ `bbox_xyxy` + `step` + `detector_confidence`；Route A 的 `hypothesis_id` 已是更上层 track，但与 object map 未绑定。

---

### Q7. 最小改动：增加 ACCEPT / DEFER / REJECT 三态准入

设计原则：**在现有 OCV 门位置扩展**，避免改 PointNav；与 object map 解耦或延迟写入。

#### 方案 A（推荐，改动最小）：**写入前门 + 延迟缓冲**

**插入点**：`base_objectnav_policy.py::_update_object_map` 中，替换/包装 `_maybe_apply_oracle_candidate_validation` 与 `update_map` 之间的逻辑。

```text
verdict = candidate_gate(mask, depth, det_meta, track_state)  # 新模块

ACCEPT  → 现有 update_map() 路径不变
REJECT  → continue（同 OCV block）
DEFER   → 写入 CandidateBuffer（内存 dict，按 track_id），不调用 update_map
          → has_object 仍为 False，直到 ACCEPT 或 buffer 超时 REJECT
```

**新增状态（单文件即可）**：

```python
# 建议: vlfm/mapping/candidate_buffer.py 或 vlfm/aware/candidate_gate.py
@dataclass
class CandidateTrack:
    track_id: str          # uuid 或 f"{step}_{bbox_hash}"
    range_id: float        # 若 ACCEPT 后传入 update_map 复用现有 prune
    state: Literal["defer","accepted","rejected"]
    first_step, last_step: int
    detector_confidence, bbox_xyxy, centroid_xy_est
    defer_count: int
```

**track_id 生成（零训练启发式）**：

- 首帧：`hash(bbox_grid) + step`
- 后续：与 buffer 中 defer 轨 centroid 2D 距离 < 1.0m 且同类 → 同 track（复用 `TargetHypothesisMemory._match_existing` 逻辑）

**与现有组件关系**：

| 组件 | 改动 |
|------|------|
| `ObjectPointCloudMap` | ACCEPT 才 `update_map`；可选：REJECT 时 `remove_range_id()` **新 5 行函数**（从 L132 抽通用删除） |
| `has_object` | 仅 ACCEPT 写入后变 True → **修复历史 FP 无法撤销**需配合 `remove_range_id` 或 episode 内「active_track 唯一」 |
| OCV | `candidate_validate` 可映射为 `verdict=ACCEPT/REJECT` 的 oracle 分支 |
| Route A | `route_a_enabled: true` 时：DEFER≈PENDING，ACCEPT≈soft_commit+，REJECT≈rejected；可逐步收敛两套状态机 |
| Phase0 | `record_target_candidate` 增 `verdict`, `track_id` 字段 |

#### 方案 B（更小但能力弱）：**只改 navigate 门，不改 map**

在 `_get_target_object_location` 开头：

```text
if has_object but active_track.state == DEFER/REJECT:
    return None   # 强制 explore
```

缺点：FP 点仍在 map，占用 `get_best_object` 几何；需与方案 A 联用。

#### 方案 C（复用 Route A，配置开关）

诊断配置已有 `TargetHypothesisMemory` 代码路径：

- 将 `route_a_enabled: true` + 调 `min_detections_for_soft_commit`；
- `should_navigate` 已实现 PENDING→不 navigate。

缺点：object map 仍会先写入（`on_detection` 在 `legacy_goal` 之后），**挡不住 Q1 的首次持久化**；须在 `_update_object_map` **之前**或之内 gate，不能只靠 Route A。

#### 推荐最小 PR 切片

1. **`candidate_gate.py`**：`classify(det, geo) -> ACCEPT|DEFER|REJECT`（先规则：det_conf 高+geometry 点够→ACCEPT；中→DEFER；低→REJECT）
2. **`_update_object_map`**：3 行分支替换直接 `update_map`
3. **`ObjectPointCloudMap.remove_range_id(class, rid)`**：复用 `update_explored` 删除逻辑（Q2）
4. **`phase0_collector.record_target_candidate`**：加 `verdict`, `track_id`
5. **配置**：`candidate_gate.enabled`, `defer_max_steps`, `accept_min_conf`

**不必改**：PointNav、HabitatMixin、ValueMap、frontier 逻辑。

---

## 3. 调用链示意图（Mermaid）

```mermaid
flowchart TD
    A[Habitat env.step] --> B[HabitatMixin.act]
    B --> C[BaseObjectNavPolicy.act]
    C --> D[_cache_observations]
    D --> E[_update_object_map]
    E --> F[_get_object_detections YOLO/GDINO]
    F --> G[MobileSAM segment_bbox]
    G --> H{OCV / 未来 Gate}
    H -->|REJECT/continue| E
    H -->|ACCEPT| I[ObjectPointCloudMap.update_map]
    I --> J[clouds target_class 持久化]
    E --> K[update_explored prune]
    C --> L[_get_target_object_location]
    J --> L
    L --> M{goal is None?}
    M -->|Yes| N[explore: ValueMap frontier]
    N --> O[_pointnav stop=False]
    M -->|No| P[navigate]
    P --> Q[_pointnav stop=True]
    Q --> R{rho < stop_radius?}
    R -->|Yes| S[STOP]
    R -->|No| T[PointNav RNN action]
```

---

## 4. 关键文件索引

| 主题 | 文件 | 核心符号 |
|------|------|----------|
| 主循环 / mode | `vlfm/policy/base_objectnav_policy.py` | `act`, `_update_object_map`, `_get_target_object_location`, `_pointnav` |
| 检测 | 同上 + `vlfm/vlm/yolov7.py`, `grounding_dino.py` | `_get_object_detections` |
| SAM | `vlfm/vlm/sam.py` | `MobileSAMClient.segment_bbox` |
| 点云地图 | `vlfm/mapping/object_point_cloud_map.py` | `update_map`, `update_explored`, `get_best_object`, `has_object` |
| OCV | `base_objectnav_policy.py` | `_maybe_apply_oracle_candidate_validation` |
| Oracle 传感器 | `vlfm/oracle/oracle_target_mask_sensor.py` 等 | GT mask / point |
| Habitat 观测 | `vlfm/policy/habitat_policies.py` | `HabitatMixin._cache_observations` |
| Explore | `vlfm/policy/itm_policy.py` | `ITMPolicyV2._explore`, `_get_best_frontier` |
| Route A 门控 | `vlfm/aware/aware_policy_mixin.py` | `_get_target_object_location`, `_pointnav` |
| Hypothesis track | `vlfm/aware/target_hypothesis_memory.py` | `observe_detection`, `_match_existing` |
| Phase0 日志 | `vlfm/aware/phase0_collector.py` | `record_target_candidate` |
| 诊断配置 | `config/experiments/diagnosis_baseline.yaml` | `route_a_enabled: false` |
| OCV 配置 | `config/experiments/oracle_candidate_validate.yaml` | `oracle.type: candidate_validate` |

---

## 5. 与 OCV 实验结论的对照（便于改造优先级）

| 现象 | 调用链原因 |
|------|------------|
| OCV +17pp | 写入前门挡住大量 FP concat |
| OCV harmed 3 | 历史已写入点 / 误拦真候选；map 无撤销 |
| OCV 后仍 23 never_saw | explore 阶段与 candidate gate 无关 |
| 基线 38/43 为 FP | Q1 首次持久化后 navigate+STOP 即失败 |
| Route A 无效（基线对照） | 挡不住 `update_map` 首次写入；且诊断配置关闭 |

---

## 6. 一句话

> **假候选的「生死线」在 `ObjectPointCloudMap.update_map`；OCV 在写入前拦截单帧检测，但无法删除已持久化的 in-range 点云；最小三态改造应在同一位置引入 ACCEPT/DEFER/REJECT，DEFER 不进 map，REJECT 可选 `remove_range_id`，并与 Phase0/`range_id` 对齐做跨帧 track。**

---

*本文基于 commit `6c58d9a` 工作区代码静态阅读，未运行实验。*
