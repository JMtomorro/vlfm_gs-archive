# AWARE Route A 推进与 STOP 修复全记录（2026-07-10）

> **文档目标**：相对 0706/0709 起点，汇总本轮全部代码改动、验证结果与过夜批量评测；便于明早验收与后续对照。  
> **仓库**：`project/vlfm_gs`（分支 `sjm_branch` / `personal/sjm_branch`）  
> **前置文档**：`log/0706总结.md`、`log/0709框架.md`、`log/0709_route_a.md`

---

## 一、起点与本轮目标

### 1.1 0706 起点（Route A 之前）

| 项 | 状态 |
|----|------|
| 基线策略 | `HabitatITMPolicyV2`（VLFM ITM + PointNav） |
| GS 主动感知 | `HabitatITMPolicyV2GSActive`（Fast/Slow think mixin） |
| 主要失败模式 | **false_positive**（检测误报导致错误 navigate/STOP） |
| 10 ep 对照（0708） | Baseline SR=30% SPL=0.099；Fast+Slow SR=40% SPL=0.135 |

### 1.2 0709 本轮目标

落地创新方案 4 **路线 A（Target Commitment / False Positive 治理）**：

1. **RGB History + BLIP2-ITM 语义复核**（慢证据）
2. **Simulated-delay TCP 队列**（`tcp_delay_steps=3`，stale-safe 仲裁）
3. **分级目标承诺状态机**（pending → soft_commit → verified / rejected）
4. **Phase 0 诊断日志**（failure_cause、frontier margin、route 建议）

**约束**：不中断 GPU3 上 `ablation_fast_slow` 2000 ep 全量评测。

---

## 二、代码改动时间线

### 2.1 已提交：`ca90bb6` — Route A MVP

**提交信息**：`feat: AWARE Route A MVP with semantic verify and delayed TCP`  
**时间**：2026-07-10 00:12 CST  
**规模**：26 files, +3325 / -38 lines

#### 新增模块（`vlfm/aware/`）

| 模块 | 作用 |
|------|------|
| `target_hypothesis_memory.py` | 目标假设状态机；观察路径只升到 **pending**，soft_commit 必须经 TCP |
| `target_commitment_policy.py` | navigate/STOP 门控 + 语义评分 + 延迟入队/出队 |
| `rgb_history_buffer.py` | 多帧 RGB / detection crop 缓存 |
| `evidence_workers/rgb_semantic_worker.py` | BLIP2-ITM 对 crop 语义打分 |
| `evidence_workers/target_verification_worker.py` | 几何 + 时序 + 语义 → TCP patch |
| `slow_queue.py` | step-based 延迟队列 |
| `patch_arbitrator.py` | stale-safe 仲裁；**REJECT 不受 low_quality 降级** |
| `aware_policy_mixin.py` | 接入 ITM policy、推 RGB history、Route A 门控 |
| `phase0_collector.py` / `diagnosis_mixin.py` | Phase 0 逐步诊断 |
| `decision_impact_logger.py` | TCP 决策影响记录 |

#### 策略接入

- 新策略类：`HabitatITMPolicyV2Aware`（`habitat_policies.py`）
- 配置：`config/experiments/aware_route_a_mvp.yaml`
- 脚本：`scripts/run_aware_route_a.sh`、`scripts/run_phase0_baseline.sh`
- 分析：`scripts/analyze_phase0.py`
- 单测：`scripts/check_route_a.py`、`test/test_aware_route_a.py`

#### 其它修复（同提交）

- `episode_stats_logger.py`：JSON 序列化跳过 `annotated_rgb` 等大字段 → 修复视频字幕 **Failure cause: Unknown**
- `vlfm_trainer.py`：扩展 eval 指标与 Phase 0 字段

---

### 2.2 门控修复（0709 当晚，含于 `ca90bb6` 前后迭代）

**问题**：观察路径 `auto_soft_commit` 会在延迟 REJECT 到达前放行 navigate；低 conf REJECT 被 `low_quality→weak_merge` 冲淡。

**修复**：

1. 去掉 observation 自动 soft_commit
2. REJECT TCP 直接 accept 应用，不走 low_quality weak_merge
3. 语义 `sem≤0.12` 无条件 veto（不再要求 temporal 低）

**效果**（ep45 smoke v1→v2，`eval_logs/route_a_sem_delay_v2_20260709_230116/`）：

| 指标 | ep45 v1→v2 | ep42 v1→v2 |
|------|------------|------------|
| navigate 步数 | 124 → **47** | 34 → **48** |
| blocked_legacy_nav | 298 → **375** | 455 → **442** |
| 终态 | rejected | rejected |
| stop_called | 0 | 0 |

---

### 2.3 未提交：STOP/SPL 副作用修复（0709 深夜 ~ 0710 凌晨）

**根因**（三层叠加过严 + 旁路泄漏）：

```
Detection → soft_commit(TCP) → navigate 允许
  → rho < stop_radius → allow_stop? 
      verified: OK → 正式 STOP
      soft_commit: 几乎永远 NO（二次 verify≥0.70 + conf≥0.75）
  → STOP blocked → PointNav 仍可能吐 Action 0
  → env success 但 stop_called=0 → SPL 下降
```

**证据**（修前 ep55，`route_a_tp_check_20260709_232935`）：

| | ep33（正常） | ep55（副作用） |
|--|-------------|----------------|
| 终态 | verified | 长期 soft_commit |
| TCP conf | ~0.73 | ~0.59 |
| stop_called | 1 | **0** |
| SPL | 0.13 | **0.54**（baseline 同 ep ~0.71） |
| 日志 | `STOP allowed rho=0.78` | `STOP blocked` + PointNav Action 0 |

#### 改动文件（工作区未 commit）

| 文件 | 改动 |
|------|------|
| `target_hypothesis_memory.py` | soft_commit `allow_stop` 两档：近距放行 + 极近兜底；去掉 `verification_score≥0.70` 二次门槛；新增 `soft_commit_force_stop_rho=0.30`、`soft_commit_min_semantic_for_stop=0.16` |
| `aware_policy_mixin.py` | `rho < stop_radius` 且 STOP 被挡时，抑制 PointNav Action 0 → `TURN_LEFT`，日志 `suppressed_pointnav_stop` |
| `target_verification_worker.py` | VERIFY 语义下限 0.20→**0.18** |
| `aware_route_a_mvp.yaml` | `min_confidence_for_verify` 0.70→**0.62**；同步上述新参数 |
| `check_route_a.py` | +5 个 soft_commit STOP 边界测试 |

**保留不变**（防 FP 核心）：

- `sem≤0.12` → REJECT
- `pending` / `weak_hint` 不能 navigate/STOP
- 未 commit 不误停

---

## 三、验证结果汇总

### 3.1 单元测试 `scripts/check_route_a.py`

| 阶段 | 结果 |
|------|------|
| Route A MVP 初版 | 14/14 PASS |
| STOP 修复后 | **19/19 PASS** |

新增用例：`soft_stop_near` / `soft_stop_far` / `soft_stop_pending` / `soft_stop_semantic_block` / `soft_stop_force_rho`

```bash
cd project/vlfm_gs && PYTHONPATH=. python scripts/check_route_a.py
```

---

### 3.2 Smoke：语义 + 延迟 TCP（修门控后）

**目录**：`eval_logs/route_a_sem_delay_v2_20260709_230116/`（2 ep）

- ep45 / ep42：均 `false_positive`，`stop_called=0`
- 语义 veto + 3 步延迟 REJECT 链路完整
- 关键日志：`queued reject sem=0.108` → `delay_age=3 arb=reject` → `pending_to_rejected`

---

### 3.3 Smoke：真阳性 / FP 抽检（6 ep，修 STOP 后）

**目录**：`eval_logs/route_a_stop_fix_20260710_004155/`  
**GPU**：0 | **耗时**：~16 min | **视频**：`video_dir/aware_route_a_tp_check_20260709_232935/`

| Episode | 类型 | success | SPL | stop_called | failure_cause | 对比修前 |
|---------|------|---------|-----|-------------|---------------|----------|
| ep33 | TP | 1 | 0.13 | 1 | did_not_fail | 不变 |
| ep55 | TP | 1 | **0.70** | **1** | did_not_fail | SPL 0.54→0.70，stop 0→1，步数 134→82 |
| ep45 | FP | 0 | 0 | **0** | false_positive | 防误停有效 |
| ep42 | FP | 0 | 0 | 1 | false_positive | 仍偏松（35 步即停） |
| ep85 | FN | 0 | 0 | 0 | false_negative | — |
| ep91 | FP | 0 | 0 | 1 | false_positive | 仍偏松 |

**STOP 修复验收**：

- ep55：正式 `STOP allowed rho=0.83`，无 `suppressed_pointnav_stop`
- 成功 episode：**全部 stop_called=1**（无旁路泄漏）

---

### 3.4 过夜批量：Route A 100 ep（修 STOP 后）

**启动**：2026-07-10 01:00 CST  
**目录**：`eval_logs/aware_route_a_20260710_010023/`  
**GPU**：物理 GPU0（`NVIDIA_VISIBLE_DEVICES=0`）  
**配置**：`aware_route_a_mvp` + STOP 修复（工作区代码）  
**耗时**：2h 55m（~105 s/ep）  
**进度**：100/100 ep 完成

#### 核心指标（episode JSON，排除 `phase0_*.json` 重复，N=100）

| 指标 | 数值 |
|------|------|
| **Success Rate** | **54.0%**（54/100） |
| **SPL** | **0.255** |
| softSPL | 0.306 |
| stop_called 率 | 83%（83/100） |
| mean distance_to_goal | 3.54 m |

#### 失败分布

| failure_cause | 数量 | 占比 |
|---------------|------|------|
| did_not_fail（成功） | 54 | 54% |
| **false_positive** | **40** | **40%** |
| never_saw_target_did_not_travel_stairs_feasible | 4 | 4% |
| timeout_true_positive | 1 | 1% |
| false_negative | 1 | 1% |

#### STOP 行为分析

| 组合 | 数量 |
|------|------|
| success + stop_called=1 | **54/54**（100% 一致） |
| success + stop_called=0 | 0 |
| fail + stop_called=1 | 29 |
| fail + stop_called=0 | 17 |
| FP 且 stop_called=1 | **29/40**（72.5%） |

#### Phase 0 分析（`analyze_phase0.py`，含 phase0 双份 JSON 共 200 条）

- Route A 相关失败占比：**~89%**
- FP 若全部消除，SR 上界约 **95%**（+41 pp）
- 建议路线：`route_a_target_commitment`

#### 与历史小规模对照

| 配置 | N | SR | SPL | 备注 |
|------|---|-----|-----|------|
| Baseline ITM（0708） | 10 | 30% | 0.099 | `ablation_20260708_113704/A_baseline` |
| Fast+Slow GS（0708） | 10 | 40% | 0.135 | 同目录 `C_fast_slow` |
| **Route A MVP + STOP 修** | **100** | **54%** | **0.255** | 本 run |

> **注意**：100 ep 与 10 ep **非同一 episode 子集**，数值仅供量级参考；严格对照需同序 baseline 100 ep。

#### 3.5 与 GPU3 Fast+Slow、原版 `vlfm` 论文复现对标（0710 补充）

**同批 val 前 100 ep、同评测顺序**（均从 ep45 起）：

| 配置 | N | SR | SPL（全体） | 备注 |
|------|---|-----|------------|------|
| **GPU3 `ablation_fast_slow` @100** | 100 | **55.6%**（55/100） | 日志未打 cumulative | `eval_logs/ablation_fullrun_20260709_010349/` |
| **Route A + STOP 修** | 100 | **54.0%**（54/100） | **0.255** | 本 run JSON 完整 |
| 同序前 10 ep：Baseline ITM | 10 | 30% | 0.099 | `ablation_20260708_113704/A_baseline` |
| 同序前 10 ep：Fast+Slow | 10 | 40% | 0.135 | 同上 `C_fast_slow` |
| 同序前 10 ep：**Route A** | 10 | **30%** | **0.097** | 与 Baseline 几乎相同 |

**原版 `project/vlfm` 论文级全量复现（2026-06-21，2000 ep）**：

| 来源 | N | SR | SPL |
|------|---|-----|-----|
| `vlfm/eval_logs/worker_{0..3}.log` 加权 | 2000 | **52.4%** | **0.305** |

Fast+Slow 前 100 ep 失败构成（日志解析）：FP **42**、FN 1、never_saw 2，共 45 失败——与 Route A（FP **40**/100）同量级，**未见 FP 显著下降**。

**粗结论**：Route A 在 SR 上与 Fast+Slow @100 **打平略低**（-1 succ），SPL 全体均值 **低于** 论文 2000 ep baseline（0.255 vs 0.305）；前 10 集甚至 **不如** Fast+Slow。**不能说导航指标已取得有效改进。**

#### 跑完后的已知问题

末尾 Hydra 汇总崩溃（**不影响 JSON 与逐 ep 结果**）：

```
KeyError: 'phase0_diagnosis.navigate_enter_step'
```

原因：部分 episode 的 `stats_episodes` 缺少该嵌套字段，`vlfm_trainer.py` 聚合 `np.mean` 时失败。  
**待修**：聚合前对缺失 key 填默认值或改扁平化字段名。

---

## 四、并行任务状态（未动）

| 任务 | GPU | 容器 | 状态 |
|------|-----|------|------|
| `ablation_fast_slow` 2000 ep | 3 | `docker-vlfm-run-5abd9a5f944c` | 仍在跑（~38h+） |
| xu 师兄 Isaac 训练 | 1/2 | — | 未干扰 |
| Route A 100 ep | **0** | `docker-vlfm-run-7ed93127b4a7`（已结束） | 已完成 |

---

## 五、Git 状态（截至 0710 上午，后续更新）

```
已推送远程: ca90bb6  feat: AWARE Route A MVP ...  (personal/sjm_branch)

仅本地（待网络恢复 push）:
  20e64c9  fix: Route A soft_commit STOP gating and PointNav stop leak

备选离线包: sjm_route_a_stop_fix.bundle（含 sjm_branch 全量 commit）

eval_logs/  — 评测产物，不入库
```

---

## 六、方案问题与诚实结论（0710 补充）

### 6.1 当前做到了什么（工程层面）

1. **Route A 全链路可跑**：语义复核 + 延迟 TCP + 分级门控 + 逐 ep JSON 日志
2. **门控副作用有修补**：STOP 旁路泄漏、soft_commit 过严导致 SPL 掉（ep55 类）
3. **诊断可复用**：`failure_cause`、Phase0 指标能定位 FP 占比（~89% 失败相关）

### 6.2 没做到什么（指标与科学贡献）

| 预期（方案 4 Route A） | 实际 |
|----------------------|------|
| 降低 false_positive | FP 仍 **40%**；72.5% 的 FP 仍会 `stop_called=1` |
| SR 提升或至少不降 | vs Fast+Slow @100：**55.6% vs 54.0%**（略低） |
| SPL 保持 | 全体 **0.255**，低于论文 2000 ep **0.305** |
| 可写进论文的「创新」 | **尚未成立**——换了一层门控，端到端指标几乎没变 |

**一句话**：机制搭好了，**导航效果没有 statistically 可见的赢面**；修 STOP 是工程债偿还，不是方法贡献。

### 6.3 Phase0 / 监控算不算创新？

**不算主创新，只能算实验基础设施。**

- Phase0 做的事：记录 frontier margin、失败分类、建议走 Route A/B/C——便于**事后分析该攻哪条线**
- 它没有改变策略决策（baseline 配置里 `route_a_enabled: false` 时纯记录）
- 论文里最多放 **analysis toolkit / diagnostic protocol / appendix**；若 main contribution 只有「我们加了一套监控」，审稿人会问：*so what?*

### 6.4 机制 vs 结果的错位（为何「感觉没改进」）

```
设计目标：FP 治理（语义 veto + 承诺门控）
实际瓶颈：FP 仍主导失败，且多数 FP 仍穿过 STOP 门控
同时代价：门控 + 延迟 TCP → 真阳性门口徘徊（ep55 类，已部分修补）
净效果：  SR/SPL 与 Fast+Slow / 论文 baseline 拉不开差距
```

**有用但未转化为指标的环节**：

- `sem≤0.12` reject：对部分 FP 有效（ep45 `stop_called=0`），但对 **72.5% FP 无效**
- 延迟 TCP：链路正确，但没把 FP 率从 ~42% 打到明显更低
- verified 路径：对 FP **偏松**（ep42/ep91 早停）

### 6.5 要算创新还差什么（可检验标准）

至少满足其一，且 **同序 episode、同 split** 可复现：

1. **FP 率** 相对 Fast+Slow / Baseline 下降 ≥5–10 pp，SR 不降
2. 或 **SR** 在 100/2000 ep 上稳定 +2 pp 以上，SPL 不明显劣化
3. 机制上：**误 STOP 率**（FP 且 `stop_called=1`）显著下降，而非只修指标一致性

否则应诚实定位为 **negative / inconclusive result** 或继续迭代门控，而不是包装成已验证创新。

### 6.6 建议下一步（按优先级）

1. **停止把 Phase0 当成果**；指标没动之前不扩写「创新点」
2. **收紧 verified / soft_commit 的 FP 路径**（语义 + 时序 + 负证据），用 100 ep 快迭代
3. **同序 baseline 100 ep**（`phase0_baseline.yaml` + `ZSOS_LOG_DIR`）补对照
4. 修 `vlfm_trainer.py` 聚合 KeyError；GPU3 ablation 脚本补 JSON 日志（见 §七）
5. 若 Route A 再迭代 1–2 轮仍无 FP↓：**考虑 Route B（frontier）或检测侧**，而非继续堆监控

---

## 七、大批量日志约定与体积（0710 补充）

### 7.1 约定

凡 **≥50 ep** 评测，统一：

- 用 `scripts/run_aware_route_a.sh`（或同等脚本）→ `tee` 文本 + `ZSOS_LOG_DIR` / `PHASE0_LOG_DIR`
- 默认 **不开视频**（`video_option=[]`）；仅抽检 1–6 ep 开 `video_option=[disk]`
- GPU3 全量 ablation **当前仅文本+log 稀疏视频**，后续应补 `ZSOS_LOG_DIR`（不改平台，只改启动环境变量）

### 7.2 体积粗估（不必恐慌，视频才是大户）

| 内容 | 100 ep | 2000 ep（估） |
|------|--------|----------------|
| `*.log` 文本 | 6–11 MB | ~100–200 MB |
| 逐 ep JSON（已剔除 `annotated_rgb` 等） | 数 MB | ~50–150 MB |
| 视频 | **GB 级** | **数十 GB** |

JSON 膨胀已通过 `episode_stats_logger._JSON_SKIP_KEYS` 控制；**不会因为「记得更全」而爆盘**，除非误开全量视频。

### 7.3 日志存放与查看

| 项目 | 路径 |
|------|------|
| Route A 批量 | `eval_logs/aware_route_a_*/`（`route_a.log` + `json/`） |
| GPU3 Fast+Slow | `eval_logs/ablation_fullrun_20260709_010349/fast_and_slow.log` |
| 原版论文 2000 ep | `project/vlfm/eval_logs/worker_{0..3}.log` + `.progress` |

```bash
python scripts/analyze_phase0.py --json-dir eval_logs/aware_route_a_20260710_010023/json
rg "Average episode success|failed due to" eval_logs/.../route_a.log | tail -20
```

---

## 八、跑法与路径速查

```bash
# 小规模 Route A
bash scripts/run_aware_route_a.sh 6 0

# 单元测试
PYTHONPATH=. python scripts/check_route_a.py

# 分析 100 ep 结果
python scripts/analyze_phase0.py --json-dir eval_logs/aware_route_a_20260710_010023/json
python scripts/analyze_phase0.py --log eval_logs/aware_route_a_20260710_010023/route_a.log

# 关键日志
rg 'failed due to|STOP allowed|STOP blocked|suppressed_pointnav' \
  eval_logs/aware_route_a_20260710_010023/route_a.log | tail -50
```

| 日志目录 | 内容 |
|----------|------|
| `eval_logs/aware_route_a_20260710_010023/` | **100 ep 过夜主结果** |
| `eval_logs/route_a_stop_fix_20260710_004155/` | STOP 修复 6 ep smoke |
| `eval_logs/route_a_tp_check_20260709_232935/` | 修 STOP **前** 6 ep（含 ep55 副作用） |
| `eval_logs/route_a_sem_delay_v2_20260709_230116/` | 门控修复 2 ep |
| `eval_logs/aware_route_a_overnight_README.md` | 过夜任务说明 |

---

*记录人：Cursor Agent | 日期：2026-07-10*
