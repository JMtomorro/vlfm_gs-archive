# sequence tri-state 离线首轮结果

> 时间：2026-07-13 上午（UTC+8）  
> 位置：`02_实验与诊断/RCAM设计与实现/`  
> 前置：`2026-07-13_tristate离线首轮结果.md`、`2026-07-13_temporal tri-state离线结果.md`

## 1. 本轮目的

前两轮已经基本说明：

- 单纯静态阈值/规则补丁收益很低；
- 把最近 3 帧平铺成 `recent*` 特征后，模型会更保守，但 recall 掉得明显。

因此这轮改成更直接的时序建模：

- 不再把时间维完全压扁进 MLP
- 而是按 `track_id + prefix_observation_count` 还原 prefix 序列
- 用 `GRU(sequence) + summary feature` 做 tri-state 分类

也就是验证一句话：

> 显式 prefix 序列模型，能不能比“summary MLP”更好地解决 early false accept？

## 2. 实现方式

新增离线原型：

- `vlfm/candidate_admission/sequence_model.py`
- `scripts/train_candidate_sequence_verifier.py`
- `scripts/eval_candidate_sequence_verifier.py`

序列输入不需要重建新 dataset，直接复用：

- `eval_logs/candidate_learning_round2_temporal_base/candidate_dataset.jsonl`

因为每个 prefix row 已经有：

- `track_id`
- `prefix_observation_count`
- 当前观测的 `recent0_*`

所以可以恢复出“截至当前 prefix 的完整观测历史”。

本轮序列输入：

- 每步 11 维 observation feature：
  - `detector_confidence`
  - `mask_area_ratio`
  - `depth_valid_ratio`
  - `point_count`
  - `camera_distance`
  - `centroid_x`
  - `centroid_y`
  - `extent_x`
  - `extent_y`
  - `extent_z`
  - `camera_yaw`
- 额外保留旧的 29 维 summary feature 作为并行输入
- 模型结构：
  - `GRU(11 -> hidden)`
  - `last_hidden + summary_feature`
  - `2-layer MLP head`

## 3. 工程备注

第一次并发跑时出现一个纯工程问题：

- 4 路 CPU 训练默认会放开 BLAS / OpenMP 线程
- 结果 4 个小模型互相抢核，训练被严重拖慢

修正后正式实验统一加：

```text
OMP_NUM_THREADS=1
MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
NUMEXPR_NUM_THREADS=1
```

这样 10 epoch benchmark 约 `9s`，正式 80 epoch 四路并发很快就能完成。

## 4. 实验设置

四组实验：

1. `candidate_sequence_tristate/`
   - 无权重
   - `min_observations_for_accept=1`
2. `candidate_sequence_tristate_moa2/`
   - 无权重
   - `min_observations_for_accept=2`
3. `candidate_sequence_tristate_weighted/`
   - `tristate_class_balance=inverse_freq`
   - `min_observations_for_accept=1`
4. `candidate_sequence_tristate_weighted_moa2/`
   - `tristate_class_balance=inverse_freq`
   - `min_observations_for_accept=2`

随后又补了两组**温和 reject 权重**实验：

5. `candidate_sequence_tristate_reject2/`
   - `tristate-class-weights=1,1,2`
   - `min_observations_for_accept=1`
6. `candidate_sequence_tristate_reject2_moa2/`
   - `tristate-class-weights=1,1,2`
   - `min_observations_for_accept=2`

所有实验都补做了：

- `eval_report_val_thresholded_relaxed.json`
- 即：允许低于 `recall=0.97`，直接找该 checkpoint 的 best-effort threshold point

随后又补做了一轮 **accept streak** 搜索：

- `accept_streak_required = 2 / 3`
- 只对三组最有代表性的 `moa2` checkpoint 评估：
  - 无权重
  - `1,1,2`
  - `inverse_freq`

最后又补做了一轮 **auxiliary outcome head**：

- 在 GRU 主干上额外挂一个二分类辅助头
- 直接预测当前 prefix 是否来自最终 `hard negative`（即 `label=negative` 且 `outcome_label=negative`）
- 训练时把该辅助 BCE loss 以小权重加到主 tri-state loss 上

本轮实际跑了 3 组：

7. `candidate_sequence_aux_tristate/`
   - `min_observations_for_accept=1`
   - `aux_outcome_loss_weight=0.25`
   - `aux_outcome_positive_weight=2.0`
8. `candidate_sequence_aux_tristate_moa2/`
   - `min_observations_for_accept=2`
   - `aux_outcome_loss_weight=0.25`
   - `aux_outcome_positive_weight=2.0`
9. `candidate_sequence_aux_tristate_moa2_pos3/`
   - 同上，但 `aux_outcome_positive_weight=3.0`

最后又补做了一轮 **aux head 后处理融合搜索**：

- 先对 aux checkpoint dump 出：
  - `accept_prob`
  - `defer_prob`
  - `reject_prob`
  - `aux_hard_negative_prob`
- 然后搜索一类很直接的 gate：
  - 只有当 `accept_prob >= accept_threshold`
  - 且 `aux_hard_negative_prob <= aux_max_threshold`
  - 才真正 accept
- `reject` 仍只由 `reject_prob >= reject_threshold` 决定

这轮主要验证：

> auxiliary head 有信息，但是不是只是没有被“正确使用”？

## 5. 结果

### 5.1 无权重 sequence GRU

| 实验 | recall | FAR | FRR | precision | mean obs |
|------|--------|-----|-----|-----------|----------|
| `sequence_tristate` train-default | 0.6517 | 0.1554 | 0.0000 | 0.7160 | 1.9012 |
| `sequence_tristate` thresholded | 0.6517 | 0.1486 | 0.0000 | 0.7250 | 1.9000 |
| `sequence_tristate_moa2` train-default | 0.6517 | 0.1486 | 0.0000 | 0.7250 | 2.1125 |
| `sequence_tristate_moa2` thresholded | 0.6517 | **0.1419** | 0.0000 | 0.7342 | 2.1139 |

观察：

- 序列模型确实比最早的 binary baseline 更稳一些
- 但整体上仍非常接近旧的无权重 tri-state MLP
- 最好点是 `sequence_tristate_moa2 thresholded`
  - `recall = 0.6517`
  - `FAR = 0.1419`

这比 temporal flat MLP 更高 recall，
但仍没超过当前主线 best 的：

- `tri-state thresholded`
  - `recall = 0.6629`
  - `FAR = 0.1486`

也就是说：

- sequence GRU 把 FAR 又压低了一点
- 但 recall 仍然少了约 `1.1pp`

### 5.2 inverse-freq weighted sequence GRU

| 实验 | recall | FAR | FRR | precision | mean obs |
|------|--------|-----|-----|-----------|----------|
| `sequence_weighted` train-default | 0.0899 | 0.0338 | 0.5730 | 0.6154 | 1.9412 |
| `sequence_weighted` thresholded | 0.6067 | 0.0203 | 0.0112 | 0.9474 | 2.8448 |
| `sequence_weighted_moa2` train-default | 0.0787 | 0.0135 | 0.5843 | 0.7778 | 2.0120 |
| `sequence_weighted_moa2` thresholded | 0.6067 | **0.0135** | 0.0112 | **0.9643** | 2.8421 |

观察：

- weighted 序列模型和 weighted tri-state MLP 一样，都会变得非常保守
- 但它的校准后折中点比 weighted MLP 更好一些
- 最强点是：
  - `sequence_weighted_moa2 thresholded`
  - `recall = 0.6067`
  - `FAR = 0.0135`
  - `precision = 0.9643`

### 5.3 温和 reject 权重（`1,1,2`）

| 实验 | recall | FAR | FRR | precision | mean obs |
|------|--------|-----|-----|-----------|----------|
| `sequence_reject2` train-default | 0.4045 | 0.1554 | 0.2921 | 0.6102 | 1.7419 |
| `sequence_reject2` thresholded | 0.6517 | 0.1486 | 0.0112 | 0.7250 | 1.9753 |
| `sequence_reject2_moa2` train-default | 0.3708 | 0.1014 | 0.2921 | 0.6875 | 2.0120 |
| `sequence_reject2_moa2` thresholded | 0.6180 | 0.0878 | 0.0112 | 0.8088 | 2.3333 |

观察：

- `1,1,2` 没有像 inverse-freq 那样把模型推到极端保守
- 但也没有形成比无权重更好的主线折中点
- `moa1` 校准后基本退回到与无权重接近：
  - `recall = 0.6517`
  - `FAR = 0.1486`
- `moa2` 虽然把 FAR 压到 `0.0878`
  - 但 recall 同时掉到 `0.6180`

结论：**sequence GRU 上，`1,1,2` 这条 bridge weight 线同样没有翻盘。**

这已经是一个非常“狠”的假接纳压制器，但代价仍然是 recall 损失明显。

## 6. 与当前主线 best 对比

| 方法 | recall | FAR | FRR | precision |
|------|--------|-----|-----|-----------|
| tri-state MLP thresholded | **0.6629** | 0.1486 | 0.0000 | 0.7284 |
| temporal flat MLP relaxed | 0.6292 | 0.0541 | 0.0112 | 0.8750 |
| sequence GRU `moa2` thresholded | 0.6517 | **0.1419** | 0.0000 | 0.7342 |
| sequence GRU `reject2_moa2` thresholded | 0.6180 | 0.0878 | 0.0112 | 0.8088 |
| sequence GRU weighted `moa2` thresholded | 0.6067 | **0.0135** | 0.0112 | **0.9643** |

可以把它们理解成三种不同风格：

1. `tri-state MLP thresholded`
   - 当前最均衡 best
2. `sequence GRU moa2`
   - 比 MLP 略保守，FAR 更低，但 recall 没守住
3. `sequence GRU weighted moa2`
   - 非常保守，几乎把 precision 拉满，但 recall 明显下降

### 6.1 sequence + accept streak

这轮的意义主要是确认：

> sequence GRU 的剩余误接纳，是否只要再加一个“连续正证据”门槛，就能变成新的 best？

答案是否定的。

代表性结果：

| 方法 | recall | FAR | FRR | precision | mean obs |
|------|--------|-----|-----|-----------|----------|
| `sequence moa2` + streak2 | 0.5955 | **0.0000** | 0.0000 | 1.0000 | 3.1509 |
| `sequence moa2` + streak3 | 0.5169 | **0.0000** | 0.0000 | 1.0000 | 4.0870 |
| `sequence reject2_moa2` + streak2 | 0.5506 | **0.0000** | 0.0112 | 1.0000 | 3.3600 |
| `sequence reject2_moa2` + streak3 | 0.4831 | **0.0000** | 0.0112 | 1.0000 | 4.2955 |
| `sequence weighted_moa2` + streak2 | 0.5281 | **0.0000** | 0.0112 | 1.0000 | 3.8333 |
| `sequence weighted_moa2` + streak3 | 0.4494 | **0.0000** | 0.0112 | 1.0000 | 4.7805 |

结论：

- streak 的确把 sequence 线推到了“零假接纳 / 满 precision”的极端角落
- 但 recall 全部明显跌穿当前可用区间
- 因此它只再次证明：
  - sequence verifier 不是不会拒
  - 而是当前模型一旦更谨慎，就会迅速牺牲太多 true positive

### 6.2 sequence + auxiliary outcome head

这轮的目的更直接：

> 不靠更强 class-weight，而是显式给模型一个“最终是否 hard negative”的辅助任务，能不能把 reject 能力换成更好的主线折中？

结果如下：

| 方法 | recall | FAR | FRR | precision | mean obs |
|------|--------|-----|-----|-----------|----------|
| `sequence aux moa1` | 0.6629 | 0.2162 | 0.0112 | 0.6484 | 1.7391 |
| `sequence aux moa2` | 0.5955 | 0.0608 | 0.0112 | 0.8548 | 2.5079 |
| `sequence aux moa2 pos3` | 0.5955 | 0.0608 | 0.0112 | 0.8548 | 2.5079 |

结论：

- `moa1` 版会把模型推向更激进的 accept：
  - recall 回到 `0.6629`
  - 但 FAR 直接炸到 `0.2162`
- `moa2` 版会把模型推向更保守的 accept：
  - FAR 下降到 `0.0608`
  - 但 recall 掉到 `0.5955`
- 把辅助正类权重从 `2.0` 提到 `3.0` 基本没有新增收益

所以 auxiliary outcome head 的信息方向本身是有效的，
但当前这版耦合方式仍然只是在“更敢 accept”和“更敢 defer/reject”之间摆动，
还没有形成比现有 best 更优的折中点。

### 6.3 aux head 后处理融合

对三组 aux checkpoint 做了后处理 gate 搜索后，结果如下：

| 方法 | recall | FAR | FRR | precision | mean obs |
|------|--------|-----|-----|-----------|----------|
| `aux moa1` + gate | 0.6629 | 0.1554 | 0.0112 | 0.7195 | 2.0361 |
| `aux moa2` + gate | 0.6629 | 0.1622 | 0.0000 | 0.7108 | 2.0000 |
| `aux moa2 pos3` + gate | 0.6629 | 0.1622 | 0.0000 | 0.7108 | 2.0000 |

解读很直接：

- `aux moa1` 的 gate 最终只回到了 binary `moa2_best` 附近
- `aux moa2 / pos3` 的最优 gate 基本退化成“几乎不看 aux 头”
  - `accept_threshold` 甚至掉到接近 `0`
  - `aux_max_threshold` 也接近 `1`

说明两件事：

1. aux 头的确不是完全没信号  
   否则 `aux moa1` 不会搜到一个还算正常的点。
2. 但当前这路信号与主 tri-state accept/reject prob 的关系太不稳定  
   简单 gate 融合并不能把它变成新的主线 best。

## 7. 结论

1. 显式 prefix 序列建模不是空转  
   它确实能比 flat MLP 更自然地进入“高 precision / 低 FAR”区域。
2. 但当前这一版 GRU 仍未形成新的主线 best  
   最均衡点仍然没有超过：
   - `candidate_learning_round2_tristate/eval_report_val_thresholded.json`
3. weighted sequence 说明“模型能力”不是完全没有提升  
   它已经能把 FAR 压到 `0.0135`
   但问题依旧是：**如何把这部分 reject 能力换成不伤 recall 的折中点**。
4. sequence + streak 也没有翻盘  
   它能把 FAR 直接压到 `0`，但 recall 会同步坍到 `0.60` 以下，不能作为主线候选。
5. auxiliary outcome head 也没有翻盘  
   它能把 sequence `moa2` 的 FAR 压到 `0.0608`，但 recall 会掉到 `0.5955`；反过来 `moa1` 虽能把 recall 拉回 `0.6629`，FAR 又会升到 `0.2162`。
6. aux head 后处理融合也没有翻盘  
   最好点要么退回 `recall=0.6629 / FAR=0.1554`，要么直接退化成“不怎么看 aux 头”的平凡解。

## 8. 当前判断

这一轮的核心结论不是“序列模型失败”，而是：

> 只把 prefix 历史喂给一个小 GRU，还不足以解决 RCAM 当前最难的 tradeoff。

它比 flat temporal MLP 更有潜力，
但还没强到可以直接接替当前 tri-state MLP 主线。

## 9. 下一步建议

如果继续沿 sequence 线推进，优先级建议是：

1. 先别上 main100
2. 先做更便宜的离线改造：
   - sequence + 更细的 class weight 搜索
   - sequence + streak/threshold 联合搜索
   - sequence + 更明确的 reject supervision
3. 如果还要继续升模型复杂度，下一跳应考虑：
   - attention / transformer-style prefix encoder
   - 或者把“是否最终 poisoning negative”建成辅助任务

一句话：**显式 GRU 序列模型比 flat temporal MLP 更像一个“真 verifier”，但它目前仍然偏保守，尚未超过当前 tri-state MLP 的最佳折中点。**
