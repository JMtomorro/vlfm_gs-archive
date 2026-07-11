# 2026-07-11 P10 Oracle Last-Meter 诊断

> 日期：2026-07-11  
> 项目：`project/vlfm_gs`  
> 阶段：摸底方案 `P10 Oracle Last-Meter`  
> 状态：`smoke6` 不放行，暂停扩到 `debug20/main100`

---

## 0. 结论

`Oracle Last-Meter (OLM)` 当前实现 **不放行**。

`smoke6` 结果：

| metric | value |
|---|---|
| SR | 0.0 |
| SPL | 0.0 |
| SoftSPL | 0.0797 |

失败分布：

| failure type | count |
|---|---|
| false_positive | 4 |
| false_negative | 1 |
| bad_stop_true_positive | 1 |

也就是说，`6/6` 全灭，没有恢复 episode。

---

## 1. 运行结果

运行目录：

```text
eval_logs/diagnosis_20260710/oracle_last_meter/
└── oracle_last_meter__hm3d_val_smoke6__seed100__20260711_083730/
```

逐 episode 结果：

| episode | failure | distance_to_goal | stop_called | last_meter_triggered |
|---|---|---:|---|---|
| 0 | false_positive | 13.67 | True | 0 |
| 1 | false_positive | 13.62 | True | 0 |
| 2 | false_negative | 0.78 | False | 1 |
| 3 | false_positive | 15.89 | True | 0 |
| 4 | bad_stop_true_positive | 18.58 | True | 0 |
| 5 | false_positive | 9.32 | True | 0 |

---

## 2. Trigger 情况

`OLM` 的关键 gate 本来是：

> 在满足触发条件的 Baseline 失败 episode 中恢复 ≥ 30%，且 harmed ≤ 1/100。

当前 `smoke6` 的实际情况是：

1. 只有 `1/6` episode 触发了 `last_meter`；
2. 触发的唯一 episode 是第 2 条；
3. 该条最终仍然失败，失败类型为 `false_negative`；
4. 触发时记录到：
   - `distance_at_trigger = 0.7782`
   - `trigger_step = 383`

因此：

- 触发覆盖本身就很低；
- 唯一被触发的 episode 也没有恢复；
- 当前实现下不存在可支持继续扩量的正信号。

---

## 3. 当前解释

这轮 `OLM smoke6` 说明：

1. “最后一米接管” 在当前触发定义下几乎很少真正触发；
2. 即便触发，也没有把 episode 转化成成功；
3. 与 `OFP` 一样，当前失败更像是前面已经走错，最后一米阶段已经无药可救，而不是“只差近目标控制一下”。

因此，当前 `OLM` 不支持继续作为主线推进。

---

## 4. Gate 决策

当前决策：

1. `OLM debug20/main100` 暂停，不扩量；
2. 把 last-meter 方向记为当前定义下的 `No-Go`；
3. 至此，本轮单变量 Oracle 摸底已完成：
   - `STOP`：No-Go
   - `OCV`：Go
   - `OCP`：No-Go
   - `OFP`：No-Go
   - `OLM`：No-Go
