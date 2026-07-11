# 2026-07-11 VLFM 摸底 P4 至 Oracle 上限实验总总结与主线决策

> **汇总日期**：2026-07-11  
> **项目路径**：`project/vlfm_gs`  
> **实验周期**：2026-07-10 ~ 2026-07-11  
> **依据方案**：[`log/2026-07-10_VLFM创新方向摸底熟悉与上限实验方案.md`](2026-07-10_VLFM创新方向摸底熟悉与上限实验方案.md)  
> **实验根目录**：`eval_logs/diagnosis_20260710/`  
> **冻结 commit**：`20e64c977cc7ee264ac3c16a377d0fa879caedeb`（`20e64c9`，工作区 dirty）  
> **固定 seed**：100 | **主评测 GPU**：物理 GPU2  
> **主基准 run**：`baseline_run1__hm3d_val_main100__seed100__20260710_153206`  

**本文档性质**：将 07-10 P4 诊断基线、07-11 P6–P10 Oracle 摸底、以及主线 Go/No-Go 决策**合并为一份可下载的完整记录**。分报告见同目录下 `2026-07-10_P4…`、`2026-07-11_P6…` ~ `P10…`、`Oracle阶段总总结…` 等文件。

---

## 0. 执行摘要（一页读完）

### 0.1 我们做了什么

在 HM3D ObjectNav val 上，用**固定 episode manifest**（smoke6 ⊂ debug20 ⊂ main100）建立了可复现的诊断评测流水线，依次完成：

1. **P3** No-op Oracle 等价性验证  
2. **P4** Baseline / Fast+Slow / Route A 三方法同序复现  
3. **P5** 失败分类（主体完成）  
4. **P6–P10** 五个单变量 Oracle 上限实验  

### 0.2 核心数字（main100，相对 B1）

| 方法 | SR | SPL | vs B1 (SR) | 判定 |
|------|-----|-----|------------|------|
| **Baseline B1/B2** | **57.0%** | **0.300** | — | 主基准 |
| Fast+Slow | 55.0% | 0.276 | -2 pp | 无显著增益 |
| Route A（诊断版） | 54.0% | 0.255 | -3 pp | 无增益 |
| Oracle STOP | 57.0% | 0.300 | 0 pp | **No-Go** |
| **Oracle Candidate Validation (OCV)** | **74.0%** | **0.356** | **+17 pp** | **Go（唯一正信号）** |
| Oracle Candidate Position | — | — | — | smoke6 gate fail，未扩 main100 |
| Oracle Frontier Progress | — | — | — | smoke6 gate fail |
| Oracle Last-Meter | — | — | — | smoke6 gate fail |

### 0.3 最终决策

**下一阶段唯一主线：Candidate Validation / Target Verifier（候选真假验证）**

最值得继续投资源的问题不是「什么时候别 STOP」「frontier 怎么排」「最后一米怎么接管」或「GT view point 怎么顶替目标点」，而是：

> **如何更可靠地判断一个检测候选到底是不是真目标实例。**

应暂停的方向：STOP 机制深挖、当前定义下的 OCP、OFP、OLM。

---

## 1. 实验背景与阶段地图

### 1.1 摸底方案总链

```text
P0 预检 → P1 冻结 manifest → P2 统一日志 → P3 No-op
  → P4 同序基线 → P5 失败分类
  → P6 Oracle STOP → P7 OCV → P8 OCP → P9 OFP → P10 OLM
  → P10 选唯一主线
```

### 1.2 本轮各阶段完成度

| 阶段 | 内容 | 状态 | 证据级别 |
|------|------|------|----------|
| P0 | 预检、KeyError | 部分通过 | 各 run 有 summary；Hydra 末尾 KeyError 待修 |
| P1 | manifest / registry | ✅ | `eval_manifests/`、`registry.csv` |
| P2 | events/episodes JSONL | ~70% | GT 候选关联曾不完整，Oracle 运行时已接入 mask |
| P3 | No-op 等价性 | ✅ | smoke6 + debug20 动作 100% 一致 |
| P4 | B1/B2/FS/RA 三档 | ✅ | main100 全部完成 |
| P5 | 互斥失败分类 | ✅ 主体 | taxonomy 已生成 |
| P6 | Oracle STOP | ✅ main100 | paired + trigger 分析完成 |
| P7 | OCV | ✅ main100 | paired + trigger 分析完成 |
| P8 | OCP | ⚠️ smoke6 only | 两轮修复后仍 0/6；debug20 中断 |
| P9 | OFP | ⚠️ smoke6 only | 0/6 |
| P10 | OLM | ⚠️ smoke6 only | 0/6 |
| **选线** | Go/No-Go | ✅ **可决策** | 见 §9 |

### 1.3 时间线

| 日期 | 事件 |
|------|------|
| 07-10 午后 | B1 smoke6/debug20/main100 跑通；B2 可复现性验证 |
| 07-10 傍晚 | Fast+Slow、Route A 三档完成 |
| 07-10 深夜 ~ 07-11 凌晨 | Route A main100 结束（54%） |
| 07-11 00:08–03:59 | Oracle STOP 三档完成 |
| 07-11 03:59–07:01 | OCV 三档完成（main100 **74%**） |
| 07-11 07:01–08:46 | OCP（含修复重跑）/ OFP / OLM smoke6；队列在 OCP debug20 中断 |
| 07-11 当日 | 形成 P6–P10 分报告与主线决策 |

---

## 2. 实验基础设施

### 2.1 固定 Episode Manifest

| Manifest | 集数 | 嵌套关系 | 用途 |
|----------|------|----------|------|
| `hm3d_val_smoke6.json` | 6 | ⊂ debug20 | 快速 gate / 冒烟 |
| `hm3d_val_debug20.json` | 20 | ⊂ main100 | 中间档质检 |
| `hm3d_val_main100.json` | 100 | 主表 | 正式 paired 对比 |

**意义**：所有方法在同一 episode 顺序上逐条可比；口头「前 100 集」不可用于论文主表。

**代表性 smoke episode**（方案设计）：ep45（TP）、ep55（STOP 副作用）、ep42/ep91（FP）、ep85（FN）等。

### 2.2 诊断配置族

```text
config/experiments/
├── diagnosis_common.yaml
├── diagnosis_baseline.yaml          # B1/B2
├── diagnosis_noop_oracle.yaml       # P3
├── diagnosis_fast_slow.yaml         # FS
├── diagnosis_route_a.yaml           # RA
├── oracle_stop.yaml                 # P6
├── oracle_candidate_validate.yaml   # P7 OCV
├── oracle_candidate_position.yaml   # P8 OCP
├── oracle_frontier_progress.yaml    # P9 OFP
└── oracle_last_meter.yaml           # P10 OLM
```

**单变量原则**：各 Oracle 仅改一个 hook；Route A / FS 与 baseline 仅差 policy 开关。

### 2.3 登记与输出契约

- **Registry**：`eval_logs/diagnosis_20260710/registry.csv`（截至 07-11 08:46 共 29 条有效记录）
- **Run ID**：`<method>__<manifest>__seed100__<timestamp>`
- **每个成功 run 含**：`command.txt`、`resolved_config.yaml`、`manifest.json`、`run.log`、`episodes.jsonl`、`events.jsonl`、`summary.json`、`DONE`

### 2.4 检测栈说明（与 Oracle 无关但影响失败解读）

HM3D 六类目标（chair/bed/potted plant/toilet/tv/couch）均在 COCO 内，**实际检测以 YOLOv7 为主**；GroundingDINO 为按类别 fallback，HM3D 上通常不触发。检测后统一经 MobileSAM → ObjectPointCloudMap。

### 2.5 版本与可复现性注意

- Commit `20e64c9`（含 Route A STOP 修复）
- 工作区 **dirty**（诊断脚本、Oracle sensor、trainer 补丁等）；每 run 存 `git_worktree.diff`
- 论文复现 `project/vlfm` 2000 ep（52.4% SR）与本轮 manifest **不可直接对比**

---

## 3. P3：No-op Oracle 等价性

### 3.1 目的

证明：接入 GT 诊断接口、Phase0 日志后，**不改变 agent 动作**。

### 3.2 结果

| 对比 | N | 动作轨迹 | success/SPL |
|------|---|----------|-------------|
| B1 vs No-op smoke6 | 6 | **100% 一致** | 全部一致 |
| B1 vs No-op debug20 | 20 | **100% 一致** | 全部一致 |

**产物**：`paired_analysis/noop_smoke6_vs_baseline_official/`、`noop_debug20_vs_baseline_official/`

**意义**：后续 Oracle 若出现动作差异，可归因于 Oracle hook 本身，而非日志副作用。

---

## 4. P4：严格同序基线复现

### 4.1 全档位指标总表

| 方法 | smoke6 SR/SPL | debug20 SR/SPL | main100 SR/SPL | SoftSPL@100 |
|------|---------------|----------------|----------------|-------------|
| **B1 Baseline** | 33.3% / 0.139 | **45.0% / 0.224** | **57.0% / 0.300** | 0.338 |
| **B2 Baseline** | — | — | **57.0% / 0.300** | 0.338 |
| No-op | 33.3% / 0.139 | 45.0% / 0.224 | — | — |
| Fast+Slow | 50.0% / 0.175 | 45.0% / 0.227 | **55.0% / 0.276** | 0.325 |
| Route A | 33.3% / 0.138 | **35.0% / 0.205** | **54.0% / 0.255** | 0.306 |

**耗时参考**（单 GPU2）：smoke6 ~7–13 min；debug20 ~20–40 min；main100 ~1h20–2h。

### 4.2 B1 vs B2 可复现性（main100）

| 检查项 | 结果 | 判定 |
|--------|------|------|
| episode 顺序 | 一致 | ✅ |
| success 翻转 | **0/100** | ✅ |
| ΔSR | **0 pp** | ✅ |
| ΔSPL | **0** | ✅ |
| 动作 hash 不一致 | **0** | ✅ |
| `gate_pass` | **true** | ✅ |

**产物**：`paired_analysis/baseline_run2_vs_baseline_run1/reproducibility_report.md`

### 4.3 Fast+Slow vs B1（main100 配对）

| 指标 | 值 |
|------|-----|
| both_success | 51 |
| recovered | 4 |
| harmed | **6** |
| both_fail | 39 |
| **net_recovered** | **-2** |
| paired ΔSR | **-2.0 pp** |
| McNemar p | 0.754（不显著） |
| 全体 ΔSPL 均值 | -0.024（95% CI 含 0） |

**结论**：Fast+Slow 在同序 100 ep 上**无显著增益**；harmed > recovered，GS 主动感知可能引入新 FP 或扰动成功轨迹。

**产物**：`paired_analysis/fastslow_vs_baseline/paired_results.md`

### 4.4 Route A vs B1（main100 配对）

| 指标 | 值 |
|------|-----|
| both_success | 53 |
| recovered | 1 |
| harmed | **4** |
| both_fail | 42 |
| **net_recovered** | **-3** |
| paired ΔSR | **-3.0 pp** |
| McNemar p | 0.375 |
| 全体 ΔSPL 均值 | -0.045（95% CI 全负） |

**debug20 信号**：RA **35%** vs B1 **45%**（-10 pp），main100 未能翻盘。

**与过夜 Route A 对照**：过夜 run（`eval_logs/aware_route_a_20260710_010023/`）main100 亦为 54%/0.255，量级一致，但**非 registry 严格流水线**，正式 paired 须用 `routea_run1/*main100*`。

**产物**：`paired_analysis/routea_vs_baseline/paired_results.md`

### 4.5 Episode 翻转结构（main100）

**Fast+Slow vs B1**：

```text
                FS 成功    FS 失败
B1 成功           51         6      ← harmed
B1 失败            4        39      ← recovered / both_fail
```

**Route A vs B1**：净少 3 个成功（harmed 4，recovered 1）。

### 4.6 P4 阶段性结论

1. **评测流水线可信**：manifest + registry + paired + reproducibility gate 全部通过。  
2. **Baseline 57% / 0.30 SPL** 是后续所有 Oracle 的唯一对照。  
3. **调路由/调节奏不够**：FS、RA 均无增益。  
4. **失败主因指向 FP**：见 §5。  
5. **应停止**：继续手调 Route A 参数、用非配对历史数字论证提升。

---

## 5. 失败模式与诊断（P5）

### 5.1 B1 main100：Phase0 标签

| 标签 | 计数 | 占失败比 |
|------|------|----------|
| `false_positive` | 38 | 88.4%（38/43） |
| `never_saw_target_…_feasible` | 4 | 9.3% |
| `false_negative` | 1 | 2.3% |
| 成功 | 57 | — |

**警示**：不能写「消除 38 FP → SR +38pp」。该标签混合语义误检、错误 STOP、3D 定位等。

### 5.2 互斥 taxonomy（Fast+Slow main100）

| primary_failure | 计数 |
|-----------------|------|
| semantic_false_positive | 42 |
| detector_false_negative | 1 |
| frontier_search_failure | 2 |

### 5.3 Phase0 轨迹统计（B1 main100）

| 指标 | 均值 | 解读 |
|------|------|------|
| `frontier_switch_count` | 9.63 | 探索切换偏多 |
| `low_margin_step_ratio` | 0.91 | frontier 打分长期纠结 |
| `mean_top_margin` | 0.016 | top-k 分数差距极小 |

### 5.4 对方案 Q1–Q2 的回答（基线阶段）

- **Q1 评测是否可信？** 是（No-op + B1/B2 + registry）。  
- **Q2 FS/RA 是否值得继续？** 否（严格配对无增益或略差）。

---

## 6. Oracle 摸底总览

### 6.1 五个 Oracle 的定义（单变量）

| Oracle | 配置 `oracle.type` | 干预点 | 问题 |
|--------|-------------------|--------|------|
| **STOP** | `stop` | 挡错误 STOP | 完美 STOP 能救多少？ |
| **OCV** | `candidate_validate` | GT mask 挡假候选进 object map | 完美候选验证能救多少？ |
| **OCP** | `candidate_position` | OCV + 用 GT view point 替换导航目标 | 定位误差还有多少上限？ |
| **OFP** | `frontier_progress` | frontier 优先朝 GT 成功区 | 理想 frontier 能救多少？ |
| **OLM** | `last_meter` | 近距时用 GT 点接管导航 | 最后一米能救多少？ |

### 6.2 跑批完成度总表

| 方向 | smoke6 | debug20 | main100 | 配对分析 | Gate |
|------|--------|---------|---------|----------|------|
| Oracle STOP | ✅ | ✅ | ✅ | ✅ vs B1 | **No-Go** |
| OCV | ✅ | ✅ | ✅ | ✅ vs B1 | **Go** |
| OCP | ✅（4 次，均 0%） | ❌ 9/20 中断 | ❌ | ❌ | **No-Go** |
| OFP | ✅ 0% | ❌ | ❌ | ❌ | **No-Go** |
| OLM | ✅ 0% | ❌ | ❌ | ❌ | **No-Go** |

**队列脚本**：`scripts/run_oracle_round.sh`（tmux 保护队列）。  
OCP debug20 进程异常退出后队列中断；OFP/OLM smoke6 为后续手动补跑。

### 6.3 main100 全景对比表

| 方法 | SR | SPL | SoftSPL | recovered | harmed | net | McNemar p |
|------|-----|-----|---------|-----------|--------|-----|-----------|
| B1 | 57.0% | 0.300 | 0.338 | — | — | — | — |
| FS | 55.0% | 0.276 | 0.325 | 4 | 6 | -2 | 0.75 |
| RA | 54.0% | 0.255 | 0.306 | 1 | 4 | -3 | 0.38 |
| Oracle STOP | 57.0% | 0.300 | 0.336 | 0 | 0 | 0 | 1.0 |
| **OCV** | **74.0%** | **0.356** | **0.368** | **20** | **3** | **+17** | **0.0005** |

---

## 7. P6：Oracle STOP 详细结果

### 7.1 主结果（main100）

**Run**：`oracle_stop/oracle_stop__hm3d_val_main100__seed100__20260711_010429`

| 方法 | SR | SPL | SoftSPL |
|------|-----|-----|---------|
| Baseline B1 | 57.0% | 0.3000 | 0.3378 |
| Oracle STOP | 57.0% | 0.3000 | 0.3363 |

与 baseline **完全等价**。

### 7.2 Paired vs B1

| 指标 | 值 |
|------|-----|
| both_success | 57 |
| harmed | 0 |
| recovered | **0** |
| both_fail | 43 |
| net_recovered | **0** |
| paired ΔSR | 0.0 pp |
| McNemar p | 1.0 |

### 7.3 Trigger 分析

| 指标 | 值 |
|------|-----|
| triggered_total | 39/100 |
| trigger_coverage | 39% |
| triggered_control_failures | 39 |
| triggered_recovered | **0** |
| block_wrong_stop 事件数 | **14503** |
| 首次触发时距目标均值 | **9.13 m** |
| 首次 block 时剩余 step 均值 | **382.9** |

**解释**：

- Oracle **确实大量触发**（不是没接上）；
- 但触发后 **0 集被救回**；
- 多在**远距离**挡 STOP，而非「最后一米」精确纠正；
- 当前失败**不是**「错误按下 STOP」单点主导。

### 7.4 对方案 Q3 的回答

> **完美阻止错误 STOP 的上限 ≈ 0（在本批 episode 与当前 hook 下）。**

**判定**：**No-Go** — 不应继续沿 STOP critic / Route A STOP 门控作为主战线。

**产物**：

- `paired_analysis/oracle_stop_vs_baseline/`
- `oracle_stop/trigger_analysis_main100/`

---

## 8. P7：Oracle Candidate Validation（OCV）详细结果

### 8.1 主结果（main100）

**Run**：`oracle_candidate_validate/oracle_candidate_validate__hm3d_val_main100__seed100__20260711_044506`

| 方法 | SR | SPL | SoftSPL |
|------|-----|-----|---------|
| Baseline B1 | 57.0% | 0.3000 | 0.3378 |
| **OCV** | **74.0%** | **0.3561** | **0.3681** |

增益：**+17.0 pp SR**，**+0.0561 SPL**。

### 8.2 失败分解（OCV main100）

| failure type | count |
|-------------|-------|
| did_not_fail（成功） | 74 |
| never_saw_target_did_not_travel_stairs_feasible | 23 |
| timeout_true_positive | 1 |
| false_negative | 2 |

主剩余失败仍是「从未看到目标」，但成功数从 57 → 74。

### 8.3 Paired vs B1

| 指标 | 值 |
|------|-----|
| both_success | 54 |
| harmed | 3 |
| recovered | **20** |
| both_fail | 23 |
| net_recovered | **+17** |
| paired ΔSR | **+17.0 pp** |
| McNemar p | **0.000488** |
| 全体 ΔSPL 均值 | +0.0561（95% CI [0.0213, 0.0935]） |

**受伤 3 集**（B1 成功 → OCV 失败）：order 21/32/72，均在 scene `5cdEh9F2hJL`。

### 8.4 Trigger 分析

| 指标 | 值 |
|------|-----|
| triggered_total | **96/100** |
| trigger_coverage | **96%** |
| triggered_control_failures | 39 |
| triggered_recovered | **20** |
| conditional_recovery_rate | **51.3%** |
| block_false_candidate | 1088 次 |
| pass_true_candidate | 909 次 |

**解释**：

- 几乎全覆盖，非偶然；
- baseline 失败且被触发的 39 集中 **20 集救回**；
- 「挡假候选、放真候选」**直接转化为 SR**；
- 仍有 2 集 false_negative（误拦真候选）。

### 8.5 smoke6 / debug20 摸底

| 档位 | SR | SPL |
|------|-----|-----|
| smoke6 | 50.0% (3/6) | 0.169 |
| debug20 | 75.0% | 0.337 |

### 8.6 对方案 Q4 的回答

> **完美候选验证的上限很高（main100 74% vs 57%），净 +17pp，统计显著。**

**重要限定**：OCV 使用 GT `oracle_target_mask`，**不可部署**；其价值是证明**瓶颈类型**和**可学习上限**，而非论文最终方法 SR。

**判定**：**Go** — 全 Oracle 阶段**唯一明确正信号**。

**产物**：

- `paired_analysis/oracle_candidate_validate_vs_baseline/`
- `oracle_candidate_validate/trigger_analysis_main100/`

---

## 9. P8：Oracle Candidate Position（OCP）诊断

### 9.1 结论

**smoke6 gate fail，不扩 main100。** 当前定义下 **No-Go**。

### 9.2 OCP 相对 OCV 多做了什么

- 保留 OCV 的 GT mask 候选过滤；
- 额外：`_get_target_object_location()` 用 `OracleCandidatePointSensor` 的 GT view point **替换** object map 估计点；
- Sensor 从 episode `goals[].view_points` 按起点 geodesic 最近选一点，转成 episodic 坐标。

### 9.3 两轮实现修复（仍未通过 smoke6）

| 修复 | 问题 | 处理 |
|------|------|------|
| 坐标系 | 原返回世界坐标，PointNav 误用高度 y 作平面坐标 | 改为与 GPS 一致的 episodic XY |
| 点选择 | 原按当前 agent 动态重选最近 view point | 改为按 `start_position` 确定性固定一点 |

### 9.4 运行结果

**原始 smoke6**（`…070105`）：SR 0%，失败 2 never_saw + 1 FN + 3 FP。

**修复后 smoke6**（`…080319`，取最终一轮）：SR 0%，失败结构**不变**。

### 9.5 与 OCV smoke6 逐集对照

| episode | OCV | OCP（修复后） |
|---------|-----|---------------|
| 0 | fail | fail |
| 1 | fail | fail |
| 2 | fail | fail |
| 3 | **success** | **false_positive** |
| 4 | **success** | **false_positive** |
| 5 | **success** | **false_positive** |

OCP **未救回任何集**，反而把 OCV 已成功的 3 集全部打坏。

### 9.6 debug20 中断

- Run：`…071610`，**9/20** 完成，标记 `failed`；
- 进程在 ep8 中途异常退出（`run.log` 截断），队列 `set -e` 退出。

### 9.7 当前最可信解释

修复坐标后仍全灭，说明问题不仅是实现 bug，而是：

> **「把固定 GT view point 直接当 PointNav 目标」与现有 PointNav/STOP 机制不兼容。**

观测：部分 episode 能进 navigate、`replace_target_point` 大量触发，但 `stop_called=False`，`distance_to_goal` 仍卡在 1.3–1.5 m，无法进入官方成功半径。

**不能**把当前 OCP 当作「3D 定位上限」的干净测量。

### 9.8 对方案 Q5 的回答

> 在当前 OCP 定义下，**无法立项**；smoke6 未通过，不满足「OCP - OCV ≥ 5pp」门槛。

---

## 10. P9：Oracle Frontier Progress（OFP）诊断

### 10.1 结论

**smoke6 0/6，No-Go。** 不扩 debug20/main100。

**Run**：`oracle_frontier_progress/…082554`

| metric | value |
|--------|-------|
| SR | 0.0% |
| SPL | 0.0 |
| SoftSPL | 0.0435 |

失败：4 FP + 1 FN + 1 bad_stop_true_positive。

### 10.2 逐 episode

| ep | failure | distance_to_goal | stop_called |
|----|---------|------------------|-------------|
| 0 | false_positive | 13.67 | True |
| 1 | false_positive | 13.62 | True |
| 2 | false_negative | 17.69 | False |
| 3 | false_positive | 15.89 | True |
| 4 | bad_stop_true_positive | 18.58 | True |
| 5 | false_positive | 9.32 | True |

### 10.3 解释

设计本意：frontier 选择优先「更接近 GT 成功区」的 frontier。  
实际：多数 episode 走向**错误提交/错误 STOP**，距目标仍很远；无一次满足成功判据。

### 10.4 对方案 Q6 的回答

> 当前 frontier Oracle **无恢复信号**；frontier 排序不是可直接转化的单点杠杆。

---

## 11. P10：Oracle Last-Meter（OLM）诊断

### 11.1 结论

**smoke6 0/6，No-Go。** 不扩 debug20/main100。

**Run**：`oracle_last_meter/…083730`

| metric | value |
|--------|-------|
| SR | 0.0% |
| SPL | 0.0 |
| SoftSPL | 0.0797 |

失败：4 FP + 1 FN + 1 bad_stop_true_positive。

### 11.2 逐 episode 与触发

| ep | failure | dist | stop | last_meter_triggered |
|----|---------|------|------|----------------------|
| 0 | FP | 13.67 | T | 0 |
| 1 | FP | 13.62 | T | 0 |
| 2 | FN | 0.78 | F | **1** |
| 3 | FP | 15.89 | T | 0 |
| 4 | bad_stop_TP | 18.58 | T | 0 |
| 5 | FP | 9.32 | T | 0 |

### 11.3 解释

- 仅 **1/6** 触发 last_meter（ep2）；
- 触发时 `distance_at_trigger=0.78 m`，`trigger_step=383`，仍失败（FN）；
- 触发覆盖极低，唯一触发也未恢复；
- 当前失败大多在**前面已走错**，非「只差最后一米」。

### 11.4 对方案 Q7 的回答

> Last-meter 接管**不是**当前高价值突破口。

---

## 12. Go/No-Go 决策矩阵（对照摸底方案 §18）

### 12.1 目标验证 / STOP 路线（§18.1）

门槛：`ΔSR ≥ 5pp` 或 `net recovered ≥ 5/100` 且 `harmed ≤ 1/100`。

| 方向 | 结果 | 判定 |
|------|------|------|
| Oracle STOP | ΔSR=0，recovered=0 | ❌ 不满足 |
| **OCV** | ΔSR=**+17pp**，net=**+17**，harmed=3 | ✅ **强满足** |

### 12.2 3D 定位路线（§18.2）

门槛：OCP - OCV，`ΔSR ≥ 5pp`。

| 结果 | 判定 |
|------|------|
| OCP smoke6 0/6，两轮修复无效 | ❌ 不进入 main100 |

### 12.3 Frontier 路线（§18.3）

| 结果 | 判定 |
|------|------|
| OFP smoke6 0/6 | ❌ No-Go |

### 12.4 Last-Meter 路线（§18.4）

门槛：触发集内恢复 ≥ 30%，harmed ≤ 1/100。

| 结果 | 判定 |
|------|------|
| 触发 1/6，0 恢复 | ❌ No-Go |

### 12.5 决策模板（终稿）

```text
1. Baseline 可复现：是（0/100 翻转，gate_pass=true）
2. Route A vs Baseline：恶化（main100 -3 net）
3. Fast+Slow vs Baseline：恶化（net -2，不显著）
4. Oracle STOP 上限：≈0（No-Go）
5. Candidate Validation 上限：+17pp（Go）
6. Candidate Position 增量：未测到（smoke6 fail，No-Go）
7. Oracle Frontier 上限：smoke6 fail（No-Go）
8. Oracle Last-Meter 上限：smoke6 fail（No-Go）
9. 下一阶段唯一主线：Candidate Validation / Target Verifier
10. 暂停：STOP 深挖、当前 OCP、OFP、OLM、Route A 参数堆叠
```

---

## 13. 下一阶段唯一主线与落地建议

### 13.1 主线定义

**Candidate Validation / Target Verifier**：在不使用 GT mask 的前提下，学习或启发式地判断「检测候选是否为真目标」，减少 FP 进入 object map 与错误 navigate 提交。

### 13.2 选择理由

1. **效应量最大**：OCV +17pp，McNemar 显著。  
2. **SPL 同步提升**：0.30 → 0.356，非纯刷步数。  
3. **可学习性强**：对应 verifier / reranker / confidence model，可脱离 GT。  
4. **实现成本可控**：比重做 frontier、PointNav 或 STOP 机制更聚焦。

### 13.3 建议落地步骤

1. 从 OCV events 抽取 `block_false_candidate` / `pass_true_candidate` 正负样本；  
2. Scene-disjoint 被动 verifier 特征可分性分析；  
3. 轻量 relative verifier / target verification worker 原型；  
4. 仅在此主线上扩训练与评测；  
5. **不要**再烧算力于 OCP main100、OFP/OLM 扩量、Route A 阈值手调。

### 13.4 明确不做（本轮证据支持）

- ❌ 继续堆 Route A soft_commit / verify 阈值  
- ❌ 用 Phase0 `false_positive` 直接估 +40pp SR  
- ❌ 把 OCV 74% 当可部署方法 SR 写进论文  
- ❌ 在当前 OCP 定义上继续 debug20/main100  
- ❌ 以 Oracle STOP 为主战场  

---

## 14. 产物索引与复查命令

### 14.1 目录树（核心）

```text
eval_logs/diagnosis_20260710/
├── registry.csv
├── baseline_run1/…main100…153206/          # B1 主基准
├── baseline_run2/…main100…165527/          # B2 复现
├── fastslow_run1/…main100…184507/
├── routea_run1/…main100…211612/
├── noop_run1/
├── oracle_stop/…main100…010429/
├── oracle_candidate_validate/…main100…044506/
├── oracle_candidate_position/              # smoke6 ×4 + debug20 failed
├── oracle_frontier_progress/…smoke6…082554/
├── oracle_last_meter/…smoke6…083730/
└── paired_analysis/
    ├── baseline_run2_vs_baseline_run1/
    ├── fastslow_vs_baseline/
    ├── routea_vs_baseline/
    ├── oracle_stop_vs_baseline/
    └── oracle_candidate_validate_vs_baseline/
```

### 14.2 分报告原文（本总汇的来源）

| 文件 | 内容 |
|------|------|
| `log/2026-07-10_P4诊断基线复现实验结果.md` | P4 全流程 |
| `log/2026-07-11_P6_Oracle_STOP结果.md` | P6 |
| `log/2026-07-11_P7_Oracle_Candidate_Validation结果.md` | P7 |
| `log/2026-07-11_P8_Oracle_Candidate_Position诊断.md` | P8 |
| `log/2026-07-11_P9_Oracle_Frontier_Progress诊断.md` | P9 |
| `log/2026-07-11_P10_Oracle_Last_Meter诊断.md` | P10 |
| `log/2026-07-11_Oracle阶段总总结与主线决策.md` | 决策摘要 |

### 14.3 常用命令

```bash
cd project/vlfm_gs

# 队列 / registry 状态
bash scripts/watch_p4_queue.sh status

# OCV paired
cat eval_logs/diagnosis_20260710/paired_analysis/oracle_candidate_validate_vs_baseline/paired_results.md

# OCV trigger
cat eval_logs/diagnosis_20260710/oracle_candidate_validate/trigger_analysis_main100/oracle_trigger_summary.json

# B1 可复现性
cat eval_logs/diagnosis_20260710/paired_analysis/baseline_run2_vs_baseline_run1/reproducibility_report.md
```

---

## 15. 附录：Registry 有效 run 一览（截至 07-11 08:46）

| method | manifest | status | SR | SPL |
|--------|----------|--------|-----|-----|
| baseline_run1 | main100 | ok | 0.57 | 0.300 |
| baseline_run2 | main100 | ok | 0.57 | 0.300 |
| fastslow_run1 | main100 | ok | 0.55 | 0.276 |
| routea_run1 | main100 | ok | 0.54 | 0.255 |
| oracle_stop | main100 | ok | 0.57 | 0.300 |
| oracle_candidate_validate | main100 | ok | **0.74** | **0.356** |
| oracle_candidate_position | smoke6 | ok | 0.00 | 0.00 |
| oracle_candidate_position | debug20 | **failed** | 0.00 (9/20) | — |
| oracle_frontier_progress | smoke6 | ok | 0.00 | 0.00 |
| oracle_last_meter | smoke6 | ok | 0.00 | 0.00 |

---

## 16. 一句话总结

> **07-10~11 两轮实验建立了可复现的 HM3D val 诊断流水线：Baseline 57% 可信；Fast+Slow 与 Route A 无增益；Oracle STOP 上限为 0；OCV 上限 74%（+17pp）为唯一 Go 信号；OCP/OFP/OLM 在 smoke6 均未通过 gate。下一阶段应 All-in「可部署的候选验证 / Target Verifier」，暂停 STOP、frontier、last-meter 与当前 OCP 定义。**

---

*文档生成：汇总 `2026-07-10` P4 与 `2026-07-11` P6–P10 分报告及 registry 实测数据。*
