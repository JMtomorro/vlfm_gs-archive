# 2026-07-11 P6 Oracle STOP 结果

> 日期：2026-07-11  
> 项目：`project/vlfm_gs`  
> 阶段：摸底方案 `P6 Oracle STOP`  
> 对照：`baseline_run1__hm3d_val_main100__seed100__20260710_153206`  
> 处理：`oracle_stop__hm3d_val_main100__seed100__20260711_010429`

---

## 0. 执行摘要

`Oracle STOP` 三档位已经完成：`smoke6`、`debug20`、`main100` 全部成功落盘。  
核心结论是：**Oracle STOP 没有带来任何 episode-level 成功恢复，main100 与 baseline 完全等价。**

主证据：

1. `main100` 汇总指标与 baseline 一致：`57.0% SR / 0.300 SPL / 0.336 SoftSPL`。
2. paired 结果为：`both_success=57`、`harmed=0`、`recovered=0`、`both_fail=43`、`net_recovered=0`、`McNemar p=1.0`。
3. trigger 分析显示 Oracle 确实大量触发：`39/100` episode 被触发，`block_wrong_stop` 事件共 `14503` 次，但**0 个 episode 被救回**。

因此，按当前 hook 设计，**“只阻止错误 STOP” 不是有效恢复路径**；至少在这批 episode 上，它既没有改善 SR，也没有改善 SPL。

---

## 1. 主结果

### 1.1 main100 指标

处理 run：

```text
eval_logs/diagnosis_20260710/oracle_stop/
└── oracle_stop__hm3d_val_main100__seed100__20260711_010429/
```

`summary.json` / `run.log` 收敛指标：

| 方法 | SR | SPL | SoftSPL |
|------|----|-----|---------|
| Baseline B1 | 57.0% | 0.3000 | 0.3378 |
| Oracle STOP | 57.0% | 0.3000 | 0.3363 |

说明：

- `SPL` 在四舍五入下与 baseline 相同；
- `SoftSPL` 仅有极小浮动，不构成成功恢复；
- `stop_called` 从日志汇总看下降到 `0.57`，说明 Oracle 的确拦截了大量 STOP，但没有转化成成功数提升。

### 1.2 paired 结果

文件：

```text
eval_logs/diagnosis_20260710/paired_analysis/oracle_stop_vs_baseline/
├── paired_results.json
└── paired_results.md
```

关键统计：

| 指标 | 值 |
|------|----|
| both_success | 57 |
| harmed | 0 |
| recovered | 0 |
| both_fail | 43 |
| net_recovered | 0 |
| paired_delta_sr | 0.0 pp |
| mcnemar_exact_pvalue | 1.0 |

结论：

- Oracle STOP **没有救回任何失败 episode**；
- 也没有额外伤害成功 episode；
- 整体效果等价于 baseline。

---

## 2. Trigger 分析

文件：

```text
eval_logs/diagnosis_20260710/oracle_stop/trigger_analysis_main100/
├── oracle_trigger_episodes.json
└── oracle_trigger_summary.json
```

关键统计：

| 指标 | 值 |
|------|----|
| total_episodes | 100 |
| triggered_total | 39 |
| trigger_coverage | 0.39 |
| triggered_control_failures | 39 |
| triggered_recovered | 0 |
| conditional_recovery_rate | 0.0 |
| oracle_event_type_counts.block_wrong_stop | 14503 |
| mean_first_trigger_distance_to_goal | 9.13 m |
| remaining_budget_at_first_block.mean | 382.87 |

解释：

- Oracle STOP 确实**经常被触发**，不是“根本没接上”；
- 但触发后，这些 episode 仍然全部失败；
- 第一次触发时平均离目标还有 `9.13m`，平均剩余 budget 还有 `382.9` step，说明它更多是在**远距离阶段阻止 STOP**，而不是在“最后一米”精确纠正。

---

## 3. 对方案问题 Q3 的回答

方案中的 Q3 是：

> 完美阻止错误 STOP 的上限多大？

在当前实现下，答案是：

> **近似为 0。**

更精确地说：

- 当前 `Oracle STOP` 的上限实验 **没有带来可恢复增益**；
- 因此不能支持“继续沿 STOP critic / STOP 门控主线深入”的优先级；
- 这更像是在说明：**当前失败并不主要由“错误按下 STOP”单点导致**，或者当前 hook 的介入层级过早、过粗，无法转化成成功恢复。

---

## 4. 对后续路线的影响

这轮结果直接支持以下判断：

1. `P6 Oracle STOP` 可以判为 **No-Go**。
2. 后续主线应继续推进 `P7 Oracle Candidate Validation / Candidate Position`，而不是回头调 STOP 阈值。
3. 若后续 OCV/OCP 显示显著上限，而 STOP 仍为 0 增益，则可基本排除“STOP 是主瓶颈”。

---

## 5. 当前队列状态

`oracle_stop main100` 完成后，tmux 保护队列已自动进入下一阶段：

```text
oracle_candidate_validate__hm3d_val_smoke6__seed100__20260711_035913
```

也就是说，当前已经从 `P6` 切到 `P7`。
