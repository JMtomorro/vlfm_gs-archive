# temporal tri-state 离线首轮结果

> 时间：2026-07-13 上午（UTC+8）  
> 位置：`02_实验与诊断/RCAM设计与实现/`  
> 前置：`2026-07-13_tristate离线首轮结果.md`、`2026-07-12_learned跑完后GPU进程盘点.md`

## 1. 本轮做了什么

在已有 tri-state verifier 基础上，不改训练框架，只把输入从原来的 summary feature 扩到：

- 旧 29 维 summary feature
- 外加最近 `3` 次观测的局部时序特征 `recent{0,1,2}_*`

对应公共 dataset：

- `eval_logs/candidate_learning_round2_temporal_base/`

两组实验都只占 `GPU3`，并通过 `tmux` 会话 `temporal_tri_0713` 启动：

1. `candidate_learning_round2_temporal_tristate/`
   - `target_mode=tristate`
   - `tristate_label_mode=oracle`
   - `temporal_window_size=3`
   - `min_observations_for_accept=1`
2. `candidate_learning_round2_temporal_tristate_moa2/`
   - 同上，但 `min_observations_for_accept=2`

## 2. 关键确认

- temporal dataset 已正确重建，不再是之前的“字段缺失”问题。
- 每条 prefix row 都带有：
  - `oracle_prefix_label`
  - `oracle_prefix_label_index`
  - `recent0_*`
  - `recent1_*`
  - `recent2_*`
- 本轮训练实际使用的特征维度为：
  - `29 + 33 = 62`

## 3. 默认阈值结果

两组 temporal tri-state 在默认 `accept=0.5 / reject=0.5` 下结果完全相同：

| 实验 | accept | reject | defer | recall | FAR | FRR | precision | mean obs |
|------|--------|--------|-------|--------|-----|-----|-----------|----------|
| `temporal_tristate` | 51 | 32 | 154 | 0.4382 | 0.0811 | 0.2247 | 0.7647 | 1.9639 |
| `temporal_tristate_moa2` | 51 | 32 | 154 | 0.4382 | 0.0811 | 0.2247 | 0.7647 | 2.0000 |

直接结论：

- temporal 输入确实让模型学出了更多 `reject`
- 但默认阈值下过于保守，`recall` 明显塌掉

## 4. 阈值校准结果

先按旧流程做 tri-state threshold calibration，结果直接报错：

- `Unable to satisfy tri-state target recall 0.970 on validation split`

这说明 temporal 版已经不像上一轮那样能轻松到高 recall 区域，它的可用阈值区间更窄。

因此又补跑了一轮：

- `--calibrate-tristate-thresholds --allow-below-target-recall`

得到的最好折中点同样在两组实验上完全一致：

| 实验 | accept thr | reject thr | accept | reject | defer | recall | FAR | FRR | precision | mean obs |
|------|------------|------------|--------|--------|-------|--------|-----|-----|-----------|----------|
| `temporal_tristate` relaxed | 0.5828 | 0.8400 | 64 | 1 | 172 | 0.6292 | 0.0541 | 0.0112 | 0.8750 | 2.4462 |
| `temporal_tristate_moa2` relaxed | 0.5828 | 0.8400 | 64 | 1 | 172 | 0.6292 | 0.0541 | 0.0112 | 0.8750 | 2.4462 |

## 5. 与当前 best 对比

当前已有 best：

| 方法 | recall | FAR | FRR | precision |
|------|--------|-----|-----|-----------|
| binary `moa2_best` | 0.6629 | 0.1554 | 0.0000 | 0.7195 |
| tri-state thresholded | 0.6629 | 0.1486 | 0.0000 | 0.7284 |
| temporal tri-state relaxed | 0.6292 | **0.0541** | 0.0112 | **0.8750** |

结论很明确：

- temporal 特征把 `FAR` 从 `0.1486` 压到了 `0.0541`
- 但 `recall` 从 `0.6629` 掉到了 `0.6292`
- 同时开始出现非零 `FRR`

所以它更像是一个**极保守 verifier**，而不是当前主线需要的“在不伤 recall 前提下压假接纳”。

## 6. 本轮判断

1. temporal 输入不是完全无效  
   它确实显著增强了“拒绝错误候选”的能力。
2. 但当前 temporal MLP 学到的边界太保守  
   没法像非 temporal tri-state 那样维持 `0.66+ recall`。
3. 仅增加最近 3 帧原始观测特征，还不足以形成新的主线 best  
   现阶段**不能替代**：
   - `candidate_learning_round2_tristate/eval_report_val_thresholded.json`

## 7. 下一步建议

如果还继续沿 temporal 线推进，优先级应是：

1. 不再先烧 main100，先做更便宜的离线诊断
2. 查 temporal 模型为什么把 `reject_threshold` 推到 `0.84` 仍不敢多 reject
3. 如果继续试 temporal，优先尝试：
   - 更弱的 reject 监督约束
   - temporal 特征与 tri-state threshold/streak 联合搜索
   - 显式 prefix 序列模型，而不是继续堆平铺 MLP

一句话：**temporal 特征让 verifier 更会“谨慎拒绝”，但当前代价是 recall 下滑，暂未超过现有 tri-state best。**
