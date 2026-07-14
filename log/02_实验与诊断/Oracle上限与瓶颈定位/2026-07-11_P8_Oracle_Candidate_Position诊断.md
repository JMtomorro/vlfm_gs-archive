# 2026-07-11 P8 Oracle Candidate Position 诊断

> 日期：2026-07-11  
> 项目：`project/vlfm_gs`  
> 阶段：摸底方案 `P8 Oracle Candidate Position`  
> 对照：`Oracle Candidate Validation`  
> 状态：`smoke6` 不放行，暂停扩到 `debug20/main100`

---

## 0. 结论

`Oracle Candidate Position (OCP)` 当前实现 **不放行**。

依据：

1. 原始 `smoke6` 结果为 `0/6` 成功，`SR=0`，且把 `OCV smoke6` 中原本成功的 3 条 episode 全部打成 `false_positive`。
2. 诊断后发现两处明确实现问题，并完成修复：
   - `oracle_candidate_point_sensor` 原先把 Habitat 世界坐标 `[x, y, z]` 直接喂给 PointNav，导致策略把垂直高度 `y` 当成平面坐标使用；
   - sensor 原先按“当前 agent 位置”动态挑最近 `view_point`，违反了文档里“多点时按确定性规则选择”的要求。
3. 修复后重跑 `smoke6`，结果仍然是 `0/6`，失败模式与修复前一致：前三条保持原始失败，后三条原本成功 episode 仍全部转成 `false_positive`。

因此，当前 OCP 不是“还没来得及验证”，而是已经达到 **smoke6 gate fail**：不能进入后续 `main100` 扩量。

---

## 1. 已完成的两轮修复

### 1.1 坐标系修复

修复前：

- `oracle_candidate_point_sensor` 直接返回 simulator 世界坐标；
- 策略端随后对 `goal[:2]` 做 PointNav；
- 实际上把 3D 点的第二维高度 `y` 当成了平面坐标。

修复后：

- sensor 输出改成和 Habitat `gps` 一致的 episodic 平面坐标；
- 第三维仅保留为高度占位，不再参与 `goal[:2]` 导航。

### 1.2 固定 Oracle 点选择规则

修复前：

- sensor 每一步都按当前 agent 位置重选“最近 `view_point`”；
- Oracle 目标点可能在多个 view point 之间跳动。

修复后：

- 改为按 `episode.start_position` 的确定性 geodesic 规则固定选择一个 view point；
- 目标点在整条 episode 内保持不变。

---

## 2. 运行结果

### 2.1 原始 OCP smoke6

运行：

```text
eval_logs/diagnosis_20260710/oracle_candidate_position/
└── oracle_candidate_position__hm3d_val_smoke6__seed100__20260711_070105/
```

指标：

| metric | value |
|---|---|
| SR | 0.0 |
| SPL | 0.0 |
| SoftSPL | 0.0328 |

失败分布：

| failure type | count |
|---|---|
| never_saw_target_did_not_travel_stairs_feasible | 2 |
| false_negative | 1 |
| false_positive | 3 |

### 2.2 修复后 OCP smoke6

运行：

```text
eval_logs/diagnosis_20260710/oracle_candidate_position/
└── oracle_candidate_position__hm3d_val_smoke6__seed100__20260711_080319/
```

指标：

| metric | value |
|---|---|
| SR | 0.0 |
| SPL | 0.0 |
| SoftSPL | 0.0660 |

失败分布：

| failure type | count |
|---|---|
| never_saw_target_did_not_travel_stairs_feasible | 2 |
| false_negative | 1 |
| false_positive | 3 |

结论：

- 两轮修复并没有改变 `smoke6` 的最终成败结构；
- OCP 当前定义下，仍会把原本在 `OCV` 中成功的 3 条 episode 全部破坏掉。

---

## 3. 与 OCV smoke6 的直接对照

`OCV smoke6`：

```text
eval_logs/diagnosis_20260710/oracle_candidate_validate/
└── oracle_candidate_validate__hm3d_val_smoke6__seed100__20260711_035913/
```

其结果是：

| metric | value |
|---|---|
| SR | 0.5 |
| SPL | 0.1693 |
| 成功 episode | 3/6 |

关键对照：

| episode | OCV | OCP |
|---|---|---|
| 0 | fail | fail |
| 1 | fail | fail |
| 2 | fail | fail |
| 3 | success | false_positive |
| 4 | success | false_positive |
| 5 | success | false_positive |

也就是说：

- OCP 没有救回任何额外 episode；
- 反而把 OCV 已经成功的 3 条全部损坏。

---

## 4. 当前最可信的解释

修复掉坐标错误后，OCP 仍失败，说明主问题已经不是简单实现 bug，而是 **“用固定 GT view point 替换目标点” 这件事本身，与现有 PointNav/STOP 机制不兼容**。

从修复后日志看：

1. 失败 episode 能进入 `navigate` 模式；
2. `stop_called=False`，说明 PointNav 从未把 agent 带到可触发原策略 STOP 的状态；
3. 部分 episode 最终 `distance_to_goal` 仍卡在 `1.3m ~ 1.5m`，未进入官方成功半径；
4. 这说明当前选取的 `view_point` 虽然来自 GT 标注，但并没有转化成“现有 controller 易于收敛且能触发成功 STOP 的目标”。

因此，当前 OCP 不能被视作“定位上限”的干净测量。

---

## 5. Gate 决策

按照主计划“每一步未验收前，不进入下一步”的要求：

1. `OCP main100` 不应继续扩量。
2. 当前 OCP 应记为：
   - `实现已做两轮修复`
   - `smoke6 仍未通过`
   - `当前定义 No-Go`
3. 主线转到下一阶段 `Oracle Frontier Progress (OFP)`，而不是继续在当前 OCP 定义上烧 `debug20/main100`。
