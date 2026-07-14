# 2026-07-13 verifier 离线验证与 ZSON 泛化性风险

> 日期：2026-07-13 14:03（UTC+8）  
> 项目：`project/vlfm_gs`  
> 触发：白天讨论——若方案仍基于当前 round2 dataset 迭代，是否具备 ZSON 泛化性？  
> 关联：`log/00_当前主线.md`、`2026-07-13_白天夜间接续协作与当前主线规划.md`

## 1. 问题陈述

当前 learned verifier 的全部离线 sweep（tri-state / temporal / sequence / focal / reweight 等）与 online main100 验证，**几乎都锁在同一套 HM3D val 分布上**。需要明确区分：

- **能在 val benchmark 上再挤一点 SR**（工程调参价值）
- **能证明 ZSON 跨场景泛化**（论文/主线 claim 价值）

后者**目前证据不足**，不能把 offline best 或 patched tri-state 的 +1~3pp 直接等同于「泛化改进」。

## 2. 两层「零样本」要分开看

| 层级 | 是否 ZSON | 现状 |
|------|-----------|------|
| **导航 policy（VLFM）** | 是 | 预训练 VLM + 固定 policy，不在 HM3D 上训导航权重 |
| **learned verifier（RCAM admission）** | **基本是 val 适配器** | 在 HM3D val 上采集 track、打 oracle 标签、训 MLP/GRU、阈值校准，再在同 split 上评 main100 |

结论：**ZSON 说的是导航；verifier 是在 val 上额外学出来的小模块**，性质更接近「同 benchmark 上的后验校准」，不是跨数据集泛化实验。

## 3. 数据与评测的重叠（具体证据）

### 3.1 采集来源

round2 verifier dataset（tri-state base）：

- 路径：`eval_logs/candidate_learning_round2_tristate_base/candidate_dataset.jsonl`
- 规模：**846 tracks / 2471 prefix rows / 8 个 HM3D val 场景**
- 采集方式：`oracle_track` 跑 `hm3d_val_round2_ca_s8_e25_scene{00..07}`

meta 见：`eval_logs/candidate_learning_round2_tristate_base/candidate_dataset.meta.json`

### 3.2 offline train/val 划分（scene-disjoint，但很弱）

tri-state MLP 训练报告（`candidate_learning_round2_tristate/train_report.json`）：

| 集合 | 场景 |
|------|------|
| **train_scenes（6）** | `4ok3usBNeis`, `6s7QHgap2fW`, `QaLdnwvtxbs`, `TEEsavR23oF`, `bxsVRursffK`, `cvZr5TUy5C5` |
| **val_scenes（2）** | `DYehNKdT76V`, `Dd4bFSTQ8gi` |

offline 指标（如 `recall=0.6629 / FAR=0.1486`）主要来自 **2 个 held-out 场景**，有一定 scene-disjoint 意义，但：

- 仍在 **同一 HM3D val split、同一采集 pipeline** 内
- 样本量小（2/8 场景），方差大
- **不能外推到未见 split / 未见数据集**

### 3.3 online main100 与训练采集重叠

patched tri-state main100 四 shard 对应场景：

| shard | 场景 ID | 是否在 round2 **train_scenes** |
|-------|---------|----------------------------------|
| scene00 | `4ok3usBNeis` | **是** |
| scene01 | `6s7QHgap2fW` | **是** |
| scene02 | `DYehNKdT76V` | 否（offline val） |
| scene03 | `Dd4bFSTQ8gi` | 否（offline val） |

因此 **main100 一半 shard 用过采集数据里的 train 场景**。线上 `60% / 0.3255` 相对 round1/round2 的增益，**可能混有 in-distribution 收益**，不能单独作为泛化证据。

### 3.4 尚未做的泛化检验

- HM3D **train split** 采集 → **val split** 评测（严格 hold-out）
- 从未参与采集的 val 子集 / 额外 val 场景 online
- MP3D 或其他 ObjectNav benchmark 迁移
- 按 scene 分解 offline/online gain，检查是否集中在 train 场景

## 4. 对当前阶段工作的正确定位

### 4.1 仍有价值的事

- 在 **固定 val 子集** 上快速筛方向（focal/reweight 负结论即例）
- 验证 reject 能否进入控制流、离线 recall/FAR 曲面是否可抬
- 与 Oracle（71~72%）对照，定位 verifier 瓶颈

### 4.2 不能过度 claim 的事

- 「offline best 提升 = ZSON 泛化提升」
- 「main100 +3pp = 方法可部署到未见场景」
- 在未 hold-out 前把 Gate 6 通过等同于论文级泛化结论

## 5. 建议的验证门槛（写入后续实验约定）

在继续结构性方向（reject 监督 / state 表达）之前，建议把泛化检验纳入 **Gate 6 附属条件**：

### 5.1 离线（低成本，优先）

1. **按 scene 报告指标**：train_scenes vs val_scenes 分开报 recall/FAR
2. **采集 hold-out 设计**：verifier 训练只用 scene00–05 采集；held-out 为 scene06–07（或固定一半），offline 只在 held-out 上报 primary metric
3. **三门槛不变**：`recall ≥ 0.6629` 且 `FAR ≤ 0.1486` 且 `rejected_tracks ≥ N`（reject 须可感知）

### 5.2 在线（仅在 offline held-out 通过后再烧）

1. **held-out online**：只在从未用于采集的 scene 子集跑（可先 20 ep，再扩）
2. **禁止**用 train 场景采集 + 同场景 main100 作为唯一 online 证据
3. Gate 6 通过需 **held-out online SR 不劣于 patched tri-state**，而非只在重叠 scene 上涨分

## 6. 与策略反思的衔接

此前讨论认为：focal/reweight/GRU 深度等是在 **已知 Pareto 曲线上挪点**，不是抬高上限。若数据集本身锁死 val 分布，这些 sweep 还额外承担 **过拟合 val 子分布** 的风险——offline 曲线再平，也可能只是更贴这 8 个场景。

因此 **下一跳结构性实验**（reject 时机监督、二阶段 decouple 等）应：

- 先在 held-out scene 上证明 offline 增益
- 再考虑 online；避免「同集调参 → 同集报喜」循环

## 7. 一句话

**当前 verifier 迭代是 HM3D val 上的适配与筛方向，不能替代 ZSON 泛化验证；必须在 scene hold-out（采集 ⊂ 训练场景、评测 ⊂ 未见场景）通过之后，才能把 Gate 6 / main100 增益写进泛化结论。**
