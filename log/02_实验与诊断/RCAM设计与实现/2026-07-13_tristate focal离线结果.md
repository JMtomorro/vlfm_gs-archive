# 2026-07-13 tri-state focal 离线结果

> 日期：2026-07-13（UTC+8）  
> 项目：`project/vlfm_gs`  
> 前置：`2026-07-13_tristate离线首轮结果.md`、`2026-07-13_tristate前缀加权离线结果.md`

## 1. 为什么做这轮

前一轮“前缀加权”已经证明：

- 直接降低首帧 `defer` 权重
- 或同步放大 `reject` 样本权重

都会把 tri-state MLP 往更激进的 `accept` 推，`FAR` 直接爆炸。

因此这轮改成更温和的训练侧手段：**不改标签、不改 dataset、不改在线逻辑，只在 tri-state 交叉熵外面套 `focal loss`**，看看能不能：

- 让模型更多关注 hard prefix
- 在不把 FAR 拉爆的前提下，真正学出一点可部署的 reject 区域

## 2. 改动

在 `scripts/train_candidate_verifier.py` 里新增：

- `--tristate-focal-gamma`

实现方式：

- 只对 tri-state `CrossEntropyLoss` 生效
- 按标准 `focal factor = (1 - p_true)^gamma` 重加权
- binary 分支不受影响

同时在 `scripts/run_candidate_learning_round.sh` 里透传该参数，并继续自动产出：

- `eval_report_val_thresholded.json`
- `candidate_mlp_thresholded.pt`

## 3. 实验配置

通过 `tmux` 并行挂了 3 组：

| 实验目录 | gamma |
|---------|-------|
| `candidate_learning_round2_tristate_focal_g10/` | 1.0 |
| `candidate_learning_round2_tristate_focal_g15/` | 1.5 |
| `candidate_learning_round2_tristate_focal_g20/` | 2.0 |

tmux 会话：

- `tri_focal_g10_0713`
- `tri_focal_g15_0713`
- `tri_focal_g20_0713`

## 4. 结果

### 4.1 默认阈值（0.5/0.5）

| 实验 | recall | FAR | FRR | precision | accept | reject | defer |
|------|--------|-----|-----|-----------|--------|--------|-------|
| `focal_g10` | 0.7753 | 0.5270 | 0.0899 | 0.4694 | 147 | 9 | 81 |
| `focal_g15` | 0.7978 | 0.5135 | 0.0899 | 0.4830 | 147 | 10 | 80 |
| `focal_g20` | 0.7978 | 0.4730 | 0.0899 | 0.5035 | 141 | 10 | 86 |

### 4.2 校准后阈值（与当前 best 同口径）

| 实验 | accept thr | reject thr | recall | FAR | FRR | precision | accept | reject | defer |
|------|------------|------------|--------|-----|-----|-----------|--------|--------|-------|
| `focal_g10` thresholded | 0.4697 | 0.8128 | 0.8090 | 0.5135 | 0.0112 | 0.4865 | 148 | 1 | 88 |
| `focal_g15` thresholded | 0.4732 | 0.7877 | 0.8427 | 0.4730 | 0.0112 | 0.5172 | 145 | 1 | 91 |
| `focal_g20` thresholded | 0.4702 | 0.7704 | 0.8427 | 0.4324 | 0.0112 | 0.5396 | 139 | 1 | 97 |
| 当前 best `tristate` thresholded | 0.5237 | 0.2102 | 0.6629 | 0.1486 | 0.0000 | 0.7284 | 81 | 0 | 156 |

## 5. 结论

这轮实验说明：

1. `focal loss` 的确改变了 tri-state MLP 的分布  
   默认 `0.5/0.5` 下，模型开始主动给出 `9~10` 个 `reject`

2. 但这种 `reject` 仍然不稳定  
   一旦切换到可部署口径的阈值校准，`rejected_tracks` 又掉回 `1`

3. 同时 accept 边界明显变得更激进  
   recall 提升到 `0.81~0.84`，但 FAR 仍高达 `0.43~0.51`

也就是说，`focal` 没有解决核心问题：

- 它没有让模型学出“稳定可部署的 reject 区域”
- 它只是把 hard prefix 一起推向了更大的置信度
- 最终表现为 accept/defer/reject 全部更尖锐，但决策边界仍偏向误接纳

## 6. 对主线的意义

这轮 sweep 也应视作一个明确的负结论：

- 只靠 `loss shaping` 去强调 hard prefix，还不够
- 当前瓶颈并不是“普通 CE 太平滑，所以 reject 学不出来”
- 更可能还是状态表达本身不够，或者缺少能稳定区分“该 defer”和“该 reject”的时序证据

因此不建议继续沿 `focal gamma` 这条线细调。

一句话：**focal 比简单前缀加权稍微温和，但本质问题没变；它能让模型更激进，却不能让 reject 变得真正可部署。**
