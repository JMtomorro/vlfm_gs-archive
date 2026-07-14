# 2026-07-13 sequence GRU focal 离线结果

> 日期：2026-07-13 12:43（UTC+8）  
> 项目：`project/vlfm_gs`  
> 前置：`2026-07-13_sequence tri-state离线结果.md`、`2026-07-13_tristate focal离线结果.md`  
> 接续规划：`01_方案与决策/RCAM设计与实现/2026-07-13_白天夜间接续协作与当前主线规划.md`

## 1. 本轮目的

在 **sequence GRU**（非 MLP）上补 `focal loss`（γ=1.0/1.5/2.0），验证「更强时序表达 + focal」能否超过当前 tri-state MLP 离线 best：

- `recall = 0.6629`
- `FAR = 0.1486`
- `accept_precision = 0.7284`

## 2. 工程备注（重要）

首轮启动为 **3 路 docker 并行 + 无限 BLAS 线程**，跑 ~1h45m 仍无 `train_report.json` / epoch 日志。

午间已改为：

- 强制结束旧进程
- **串行** g10 → g15 → g20（`scripts/run_sequence_focal_serial.sh`）
- `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`
- 训练脚本增加每 epoch 写 `train.progress` + stdout `[epoch] k/80`

重跑后 **全程约 5 分钟**（12:38–12:43），与 sequence 首轮文档的 benchmark 一致。

tmux：`tmux -L seq_focal_0713 attach -t seq_focal_serial_0713`  
总日志：`/tmp/seq_focal_serial.log`

## 3. 实验配置

公共 dataset：`eval_logs/candidate_learning_round2_tristate_base/candidate_dataset.jsonl`

| 目录 | focal γ | 产物 |
|------|---------|------|
| `candidate_learning_round2_sequence_tristate_focal_g10/` | 1.0 | `candidate_sequence_gru.pt` |
| `candidate_learning_round2_sequence_tristate_focal_g15/` | 1.5 | 同上 |
| `candidate_learning_round2_sequence_tristate_focal_g20/` | 2.0 | 同上 |

每组均产出：`train_report.json`、`eval_report_val.json`、`eval_report_val_thresholded.json`

## 4. 结果（thresholded 口径）

| 方法 | recall | FAR | FRR | accept_precision | rejected_tracks |
|------|--------|-----|-----|------------------|-----------------|
| **tri-state MLP thresholded（当前 best）** | **0.6629** | **0.1486** | 0.0000 | **0.7284** | 0 |
| sequence GRU moa2 thresholded（首轮 best） | 0.6517 | 0.1419 | 0.0000 | 0.7342 | 0 |
| seq focal g10 | 0.6292 | 0.0608 | 0.0112 | 0.8615 | 1 |
| seq focal g15 | 0.6180 | 0.0811 | 0.0112 | 0.8209 | 1 |
| seq focal g20 | 0.6180 | 0.1149 | 0.0112 | 0.7639 | 1 |

## 5. 结论

1. **未超过当前 tri-state MLP best**  
   最好点是 g10，但 recall 比 best 低 **3.4pp**（0.6292 vs 0.6629）；FAR 虽降到 0.061，属于「更保守分支」，不是更均衡的主线折中。

2. **γ 越大越激进**  
   g15/g20 的 recall 进一步降到 0.618，FAR 回升——与 MLP focal sweep 同型：**focal 推激进 accept，不能稳定长出 reject 区域**。

3. **reject 仍不可用**  
   三组 thresholded 后 `rejected_tracks` 均只有 **1**，与 MLP focal / 前缀加权 一样，**不能认为 reject 已上线**。

4. **与 sequence 首轮 reject2_moa2 同型**  
   g10 近似 `recall≈0.62 / FAR≈0.06` 的保守角，仍伤 recall，不能替代 patched tri-state 在线 best（60% SR）。

## 6. 对主线的意义

**负结论。** 应加入「不建议继续」列表：

- sequence GRU 上继续扫 focal γ
- 3 路并行 CPU 训练（必须串行 + 限线程）

## 7. 下一步建议（待白天确认）

按接续规划 §10.3，若不再沿 loss/reweight 细调，下一跳应转向：

1. 更细粒度的 reject 时机监督（非粗改 final label）
2. 更强 state / sequence 表达（非 focal 补丁）
3. 仅当离线 **recall ≥ 0.6629 且 FAR ≤ 0.1486** 同时成立，才考虑 online main100

**不建议** 再烧 sequence focal 或 MLP focal 细调。

## 8. 一句话

**sequence GRU + focal 跑通了，但最好点仍明显弱于 tri-state MLP best；focal 只把 GRU 推向保守角，没有解开 recall/FAR tradeoff，也不是 reject 解法。**
