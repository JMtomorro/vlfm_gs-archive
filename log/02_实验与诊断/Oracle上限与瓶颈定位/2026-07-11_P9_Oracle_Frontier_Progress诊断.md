# 2026-07-11 P9 Oracle Frontier Progress 诊断

> 日期：2026-07-11  
> 项目：`project/vlfm_gs`  
> 阶段：摸底方案 `P9 Oracle Frontier Progress`  
> 状态：`smoke6` 不放行，暂停扩到 `debug20/main100`

---

## 0. 结论

`Oracle Frontier Progress (OFP)` 当前实现 **不放行**。

`smoke6` 已经足够说明这条分支当前不是正信号：

| metric | value |
|---|---|
| SR | 0.0 |
| SPL | 0.0 |
| SoftSPL | 0.0435 |

失败分布：

| failure type | count |
|---|---|
| false_positive | 4 |
| false_negative | 1 |
| bad_stop_true_positive | 1 |

也就是说，`6/6` 全灭，没有任何恢复 episode。

---

## 1. 运行结果

运行目录：

```text
eval_logs/diagnosis_20260710/oracle_frontier_progress/
└── oracle_frontier_progress__hm3d_val_smoke6__seed100__20260711_082554/
```

逐 episode 结果：

| episode | failure | distance_to_goal | stop_called |
|---|---|---:|---|
| 0 | false_positive | 13.67 | True |
| 1 | false_positive | 13.62 | True |
| 2 | false_negative | 17.69 | False |
| 3 | false_positive | 15.89 | True |
| 4 | bad_stop_true_positive | 18.58 | True |
| 5 | false_positive | 9.32 | True |

从这个分布看，当前 OFP 的主要问题不是“没进入导航”，而是：

1. 多数 episode 会进入错误提交/错误 STOP；
2. agent 最终距离目标仍然很远；
3. 即便 `stop_called=True`，也没有任何一次满足官方成功判据。

---

## 2. 当前解释

`OFP` 的设计本意是：

> 在 frontier 选择层优先那些“更接近目标合法停止区域”的 frontier。

但当前 `smoke6` 表现说明：

1. 这条 Oracle frontier 打分并没有把行为推向成功轨迹；
2. 相反，它更像是把 agent 更早推向错误的提交/停止；
3. 至少在当前实现和当前数据子集上，frontier 选择不是一个可直接转化为收益的单点杠杆。

因此，按主计划的 gate 逻辑，`OFP` 不应继续扩到 `debug20/main100`。

---

## 3. Gate 决策

当前决策：

1. `OFP debug20/main100` 暂停，不扩量；
2. 把 frontier 方向记为当前定义下的 `No-Go`；
3. 继续推进最后一条单变量 Oracle：`Last-Meter smoke6`。
