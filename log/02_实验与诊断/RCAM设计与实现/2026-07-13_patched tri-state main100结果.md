# 2026-07-13 patched tri-state main100 结果

> 日期：2026-07-13（UTC+8）  
> 项目：`project/vlfm_gs`  
> 方案依据：`log/2026-07-11_ObjectNav_RCAM-VLFM代码级完整实施说明.md`  
> 线上分支：`candidate_learning_round2_tristate/candidate_mlp_thresholded.pt`  
> 运行方式：`tmux` 保护下在 `GPU3` 串行跑 `scene00→03`

## 1. 本轮在验证什么

不是重新训练导航 policy，而是验证一个更具体的问题：

- round2 learned main100 只有 `58% / 0.3195`
- tri-state 离线首轮里，`thresholded` checkpoint 给出了当前最好折中：
  - `recall=0.6629`
  - `false_admission_rate=0.1486`
  - `accept_precision=0.7284`
- 因此本轮把这份阈值补丁过的 checkpoint 直接上线，检查它能否比 learned round1 / round2 真正更好

本轮线上 override：

- `candidate_admission.verifier.model_path=/workspace/project/vlfm_gs/eval_logs/candidate_learning_round2_tristate/candidate_mlp_thresholded.pt`
- `candidate_admission.verifier.min_observations_for_accept=1`

## 2. 运行产物

四个 shard 目录：

- `eval_logs/diagnosis_20260710/ca_learned_tristate_thr_scene00/ca_learned_tristate_thr_scene00__hm3d_val_learned_main100_scene00__seed100__20260713_065321/`
- `eval_logs/diagnosis_20260710/ca_learned_tristate_thr_scene01/ca_learned_tristate_thr_scene01__hm3d_val_learned_main100_scene01__seed100__20260713_071926/`
- `eval_logs/diagnosis_20260710/ca_learned_tristate_thr_scene02/ca_learned_tristate_thr_scene02__hm3d_val_learned_main100_scene02__seed100__20260713_074051/`
- `eval_logs/diagnosis_20260710/ca_learned_tristate_thr_scene03/ca_learned_tristate_thr_scene03__hm3d_val_learned_main100_scene03__seed100__20260713_080102/`

临时日志：

- `/tmp/ca_learned_tristate_thr_scene00.log`
- `/tmp/ca_learned_tristate_thr_scene01.log`
- `/tmp/ca_learned_tristate_thr_scene02.log`
- `/tmp/ca_learned_tristate_thr_scene03.log`

## 3. 分 shard 结果

| Shard | Ep 范围 | SR | SPL | SoftSPL | accept_rate | mean_obs_before_accept |
|------|---------|----|-----|---------|-------------|------------------------|
| scene00 | 0–24 | **60%** | 0.3085 | 0.3399 | 0.8742 | 7.28 |
| scene01 | 25–49 | **48%** | 0.2398 | 0.2838 | 0.8951 | 8.49 |
| scene02 | 50–74 | **72%** | 0.4296 | 0.4643 | 0.7950 | 7.53 |
| scene03 | 75–99 | **60%** | 0.3240 | 0.3539 | 0.9634 | 134.53 |
| **合并** | **100** | **60%** | **0.3255** | **0.3605** | — | — |

`scene03` 的 `mean_observations_before_accept` 明显异常偏高，说明这条线在部分长 episode 上仍存在“拖很久才 accept”的现象，但它最终没有把 SR 拉崩到 round2 以下。

## 4. 和已有主线对比

| 方法 | main100 SR | SPL | vs B1(57%) | 结论 |
|------|------------|-----|------------|------|
| B1 baseline | 57% | — | — | 对照 |
| learned round2 | 58% | 0.3195 | +1 pp | 无效 |
| learned round1 | 59% | 0.3180 | +2 pp | 无效 |
| **patched tri-state** | **60%** | **0.3255** | **+3 pp** | 弱正增益 |
| oracle_frame | 71% | 0.3452 | +14 pp | Oracle 上限 |
| oracle_track | 72% | 0.3488 | +15 pp | Oracle 上限 |

相对 learned 分支的直接增益：

- vs round2：`+2pp SR`，`+0.0060 SPL`
- vs round1：`+1pp SR`，`+0.0075 SPL`

## 5. 行为诊断

四个 shard 有一个共同特征：

- `candidate_reject_rate = 0.0`
- `candidate_revoke_count = 0`

这说明当前 tri-state 线上分支虽然名字上是三态，但在线控制流里实际仍主要依赖 accept 阈值重标定，`reject` 基本没有真正参与决策。换句话说：

- 这次 `60% / 0.3255` 的提升是真实的
- 但它主要来自“少放错一点 accept”或“更晚 accept 一点”
- 还不是“reject 分支真正工作起来”的结果

失败分布也支持这个判断：

- scene00：`false_positive=9`
- scene01：`false_positive=10`
- scene02：`false_positive=7`
- scene03：`false_positive=9`

False positive 仍然是最主要的失败模式，没有出现“reject 打开后明显压住假接纳”的信号。

## 6. 结论

这轮 patched tri-state online main100 可以给出三个明确结论：

1. tri-state threshold 的线上路径确实生效了，不是离线自嗨
2. 它比 learned round1 / round2 更好，但只有 **弱正增益**
3. 当前瓶颈没有变，仍然是 **reject 分支在线上几乎不起作用，false admission 还压不下去**

因此它可以作为“当前 learned verifier 的最好线上版”，但还 **不够资格成为论文主表结果**。

## 7. 下一步建议

短期不再继续烧新的 online main100，优先回到低成本离线：

1. 优先做真正让 `reject` 进入线上控制流的 verifier / threshold 设计，而不是继续围绕 `accept` 做小修小补
2. 若离线没有出现明显优于当前 `60% / 0.3255` 的新折中点，不建议再发新的 main100
3. temporal / sequence 方向可以继续留作候选，但只有当它们离线同时优于当前 tri-state best 的 `recall/FAR` 折中时，才值得再次上线

一句话：**patched tri-state 把 learned 主线从 58–59% 推到了 60%，证明方向没错，但离可部署、可写论文主表还差一截。**
