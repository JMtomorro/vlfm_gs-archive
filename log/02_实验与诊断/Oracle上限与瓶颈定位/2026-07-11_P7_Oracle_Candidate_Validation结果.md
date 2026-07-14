# 2026-07-11 P7 Oracle Candidate Validation 结果

> 日期：2026-07-11  
> 项目：`project/vlfm_gs`  
> 阶段：摸底方案 `P7 Oracle Candidate Validation`  
> 对照：`baseline_run1__hm3d_val_main100__seed100__20260710_153206`  
> 处理：`oracle_candidate_validate__hm3d_val_main100__seed100__20260711_044506`

---

## 0. 执行摘要

`Oracle Candidate Validation` 三档位已经完成：`smoke6`、`debug20`、`main100` 全部成功落盘。  
核心结论是：**OCV 带来了显著且统计显著的上限增益，是当前 Oracle 系列里第一个明确的 Go 信号。**

主证据：

1. `main100` 正式汇总为：`74.0% SR / 0.3561 SPL / 0.3681 SoftSPL`。
2. 相对 baseline `57.0% SR / 0.3000 SPL`，paired 结果为：`recovered=20`、`harmed=3`、`net_recovered=17`、`paired_delta_sr=+17.0pp`、`McNemar p=0.000488`。
3. trigger 分析显示：`96/100` episode 触发过候选校验，baseline 中失败的 episode 里有 `39` 个被触发，其中 `20` 个被救回，说明“错误候选通过”确实是主瓶颈之一。

因此，按当前 hook 设计，**Candidate Validation 是有效恢复路径**；后续 `OCP / OFP / OLM` 值得继续推进，但优先级上 OCV 已经证明了“候选级别判错”是高价值干预点。

---

## 1. 主结果

### 1.1 main100 指标

处理 run：

```text
eval_logs/diagnosis_20260710/oracle_candidate_validate/
└── oracle_candidate_validate__hm3d_val_main100__seed100__20260711_044506/
```

`summary.json` 收敛指标：

| 方法 | SR | SPL | SoftSPL |
|------|----|-----|---------|
| Baseline B1 | 57.0% | 0.3000 | 0.3378 |
| Oracle Candidate Validation | 74.0% | 0.3561 | 0.3681 |

增益：

- `SR` 提升 `+17.0pp`
- `SPL` 提升 `+0.0561`
- `did_not_fail=74`，对应 `74/100` 成功 episode

失败分解：

| failure type | count |
|-------------|-------|
| did_not_fail | 74 |
| never_saw_target_did_not_travel_stairs_feasible | 23 |
| timeout_true_positive | 1 |
| false_negative | 2 |

说明：

- 主失败类型仍然是 `never_saw_target_did_not_travel_stairs_feasible`；
- 但成功数已从 baseline 的 `57` 提升到 `74`，说明 OCV 明显改善了候选判断质量。

### 1.2 debug20 摸底

`debug20` 运行目录：

```text
eval_logs/diagnosis_20260710/oracle_candidate_validate/
└── oracle_candidate_validate__hm3d_val_debug20__seed100__20260711_041345/
```

可直接读取的汇总量：

- `SPL=0.3368`
- `SoftSPL=0.3453`

该档位已成功跑通并支撑了 `main100` 进入正式评估。

---

## 2. Paired 结果

文件：

```text
eval_logs/diagnosis_20260710/paired_analysis/oracle_candidate_validate_vs_baseline/
├── paired_results.json
└── paired_results.md
```

关键统计：

| 指标 | 值 |
|------|----|
| both_success | 54 |
| harmed | 3 |
| recovered | 20 |
| both_fail | 23 |
| net_recovered | 17 |
| paired_delta_sr | +17.0 pp |
| mcnemar_exact_pvalue | 0.000488 |
| all_episode_delta_spl_mean | +0.0561 |
| all_episode_delta_spl_ci95 | [0.0213, 0.0935] |

结论：

- OCV **救回了 20 个原本失败的 episode**；
- 同时伤害了 `3` 个原本成功 episode；
- 净恢复 `17`，并且 `McNemar p=0.000488`，统计显著；
- 这不是小抖动，而是足够明确的结构性增益。

受伤 episode 共有 3 个，均已在 `paired_results.md` 中列出，可供后续做副作用归因。

---

## 3. Trigger 分析

文件：

```text
eval_logs/diagnosis_20260710/oracle_candidate_validate/trigger_analysis_main100/
├── oracle_trigger_episodes.json
└── oracle_trigger_summary.json
```

关键统计：

| 指标 | 值 |
|------|----|
| total_episodes | 100 |
| triggered_total | 96 |
| trigger_coverage | 0.96 |
| triggered_control_failures | 39 |
| triggered_recovered | 20 |
| conditional_recovery_rate | 51.3% |
| success_after_trigger | 74 |

Oracle 事件类型：

| event type | count |
|-----------|-------|
| block_false_candidate | 1088 |
| pass_true_candidate | 909 |

解释：

- OCV 几乎覆盖了全部 episode，不是“偶然命中”；
- 在 baseline 本来会失败、且被 Oracle 触发的 `39` 个 episode 中，有 `20` 个被救回；
- 这说明“把明显错误候选拦下、把真实候选放行”可以直接转化为成功率提升；
- `false_negative=2` 也说明 OCV 还不是完美 Oracle，仍存在误拦真候选的残余损失。

---

## 4. 对方案问题的回答

这轮结果支持以下判断：

1. `Oracle STOP` 不是主要突破口。
2. `Oracle Candidate Validation` 是当前最明确的高价值干预位点。
3. 失败来源里确实存在一大块“候选级别判断错误”，而不是单纯路线慢或 STOP 时机错误。
4. 后续值得继续看：
   - `P8 Oracle Candidate Position`
   - `P9 Oracle Frontier Progress`
   - `P10 Oracle Last Meter`

如果后续 `OCP/OFP/OLM` 增益弱于 OCV，则基本可以把主线收敛到“候选打分/候选筛选/候选置信控制”。

---

## 5. 当前队列状态

`OCV main100` 完成后，tmux 保护队列已自动进入下一阶段：

```text
eval_logs/diagnosis_20260710/oracle_candidate_position/
└── oracle_candidate_position__hm3d_val_smoke6__seed100__20260711_070105/
```

当前 `OCP smoke6` 已启动，运行仍在继续，尚未收尾。
