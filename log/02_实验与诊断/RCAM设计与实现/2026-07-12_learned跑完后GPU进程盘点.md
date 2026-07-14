# learned verifier main100 结果分析

> 时间：2026-07-12 深夜（UTC+8）  
> 位置：`02_实验与诊断/RCAM设计与实现/`  
> 前置：`2026-07-12_RCAM推进与main100结果.md`（Oracle / rule 主线）  
> 关联：`00_当前主线.md`

---

## 1. 本轮在做什么

**不是训练导航 policy**，而是 RCAM 论文主线的 **Gate 5 → Gate 6** 闭环：

```
oracle_track 采样（4×25ep val）
  → collect / build dataset（1269 prefix rows）
  → train MLP verifier（candidate_mlp.pt）
  → candidate_admission_learned main100 评测（4×25ep 并行）
```

- **策略**：`HabitatITMPolicyV2CandidateAdmission` + `mode=learned`
- **冻结**：VLFM 导航权重、VLM 检测栈不变
- **唯一新增**：19 维 track 特征 → MLP → accept/reject/defer

---

## 2. main100 最终结果

### 2.1 分 shard（各 25 ep，合计 100 ep）

| Shard | Ep 范围 | SR | SPL | Run 目录后缀 |
|-------|---------|-----|-----|----------------|
| scene00 | 0–24 | **56%** | 0.290 | `...scene00__...20260712_231836` |
| scene01 | 25–49 | **52%** | 0.251 | `...scene01__...20260712_231836` |
| scene02 | 50–74 | **68%** | 0.408 | `...scene02__...20260712_231836` |
| scene03 | 75–99 | **60%** | 0.322 | `...scene03__...20260712_231836` |
| **合并** | **100** | **59%** (59/100) | **0.318** | 加权平均 |

产物根目录：
`eval_logs/diagnosis_20260710/ca_learned_main100_hm3d_val_learned_main100_scene{00..03}/`

### 2.2 与已有主线对比

| 方法 | main100 SR | SPL | vs B1(57%) | 可部署 |
|------|------------|-----|------------|--------|
| B1 baseline | 57% | — | — | ✅ |
| rule | 55% | 0.262 | **-2pp** | ✅（已判死） |
| **learned round1** | **59%** | **0.318** | **+2pp** | ✅ |
| oracle_frame | 71% | 0.345 | +14pp | ❌ 需 Oracle |
| oracle_track | 72% | 0.349 | +15pp | ❌ 需 Oracle |
| OCV（旧上限） | 74% | 0.356 | +17pp | ❌ |

**结论**：+2pp 在统计误差内，**不能算有效提升**；距 Oracle 天花板仍差 **13pp**。**不宜作为论文主表结果。**

---

## 3. 离线训练（Gate 5）回顾

### 3.1 数据

| 项 | 值 |
|----|-----|
| 采样 | 4 val 场景 × 25 ep（`candidate_train_val` manifest） |
| prefix rows | 1269 |
| tracks | 207（positive 68 / negative 139） |
| train scenes | 3（qyAac8rV8Zk, XB4GS9ShBRE, mL8ThkuaVTM） |
| val scene（标定） | 1（Nfvxx8J5NCo） |

### 3.2 离线指标（`eval_report_val.json`）

| 指标 | 值 | 解读 |
|------|-----|------|
| Recall@97 | 97.4% | 召回看似够 |
| False Admission | **84.6%** | 假候选大量误接纳 |
| Accept Precision | 63.3% | 偏低 |
| reject_threshold | **-1.0** | reject 路径未生效 |
| rejected_tracks | 0 | 几乎从不拒 |

**离线已预警线上会塌**：高 recall 靠「几乎全 accept」换来的，不是好的 verifier。

### 3.3 Checkpoint

`eval_logs/candidate_learning_round1/candidate_mlp.pt`

---

## 4. 原因分析

### 4.1 为什么 Oracle 能 +15pp，learned 不行？

| 维度 | Oracle | learned round1 |
|------|--------|----------------|
| 标签质量 | 完美 GT | 4 场景弱监督 |
| 数据量 | main100 全场景 | 207 tracks |
| reject | 可靠 | 未标定（-1） |
| 上线行为 | 精准 accept/reject | 倾向 defer/accept 假阳性 |

RCAM **框架有效**（Oracle 72% 已证）；瓶颈在 **verifier 质量**，不是导航 backbone。

### 4.2 中途看板 SR~42% 为何与最终 59% 不一致？

- 早期 34/100 时方差大，scene00 一度 0%
- 后期 scene02/03 拉高；**必须以 100ep 合并为准**

### 4.3 rule 也失败、learned 持平，说明什么？

「候选真假」不能只靠简单规则，也不能靠 **小数据 + 弱标定 MLP**；需要更多 oracle 监督数据 + 正确三态阈值。

---

## 5. 阶段判定

| Gate | 状态 | 说明 |
|------|------|------|
| Gate 1–2 | ✅ | disabled / passthrough 工程验收 |
| Gate 3–4 | ✅ | oracle_frame/track main100 |
| Gate 5 | ⚠️ 链路通、指标差 | 代码可跑，FA 过高 |
| **Gate 6** | **❌ 未通过** | learned main100 59% ≈ B1，无实质增益 |

**论文主结果**：本轮 **不能写**；可作 negative result / ablation「首版 learned verifier 不足」。

---

## 6. 下一步（按优先级）

1. **扩大 oracle 采样**：更多 scene、更多 ep（目标 tracks 500+），scene-disjoint split
2. **修 reject 标定**：让 `reject_threshold` 在 val 上真正工作，压 False Admission
3. **重训 round2** → 再跑 learned main100
4. 可选：`learned_revoke`、特征增强、阈值 per-scene 校准
5. **不要**：继续调 rule；不要重复摸 Oracle 上限

---

## 7. 工程备忘

| 项 | 路径 / 命令 |
|----|-------------|
| 并行评测启动 | `bash scripts/launch_learned_main100_now.sh` |
| 监控看板 | `bash scripts/watch_learned_main100_progress.sh` |
| 训练数据 | `eval_logs/candidate_learning_round1/` |
| merge 100ep | 四 shard 同 manifest 顺序，可直接按 success 数合并（59/100） |

评测结束后可关 VLM：`tmux kill-session -t vlm_servers_26531`（GPU 运维见 `03_环境与运维/tools/`）。

---

## 8. 一句话

**RCAM 上限 72% 已验证；首版 learned verifier 59%≈baseline，根因是训练数据太少 + reject 未标定导致误接纳。方向继续，checkpoint 作废，需 round2。**
