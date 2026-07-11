# AWARE Route A 推进记录（2026-07-09）

## 做了什么

在 `project/vlfm_gs` 落地创新方案4 **路线 A（False Positive / Target Commitment）**，并完成 P0 两项：

1. **RGB History + BLIP2-ITM 语义复核**
2. **Simulated-delay TCP queue（stale-safe）**

不中断正在跑的 `ablation_fast_slow` 全量 eval（GPU 3）。

### 模块（`vlfm/aware/`）

| 模块 | 作用 |
|------|------|
| `target_hypothesis_memory.py` | 目标假设状态机；**观察路径只升到 pending，soft_commit 必须经 TCP** |
| `target_commitment_policy.py` | navigate/STOP 门控 + 语义评分 + 延迟入队/出队 |
| `rgb_history_buffer.py` | 多帧 RGB / detection crop 缓存 |
| `evidence_workers/rgb_semantic_worker.py` | BLIP2-ITM 对 crop 打分 |
| `evidence_workers/target_verification_worker.py` | 几何 + 时序 + **语义** → TCP（语义 veto 优先） |
| `slow_queue.py` | step-based 延迟队列（默认 delay=3） |
| `patch_arbitrator.py` | stale-safe 仲裁；**REJECT 不受 low_quality 降级** |
| `aware_policy_mixin.py` | 接入 ITM、推 RGB history、打日志 |

### 配置（`aware_route_a_mvp.yaml`）

- `aware.tcp_delay_steps: 3`
- `aware.use_semantic: true`
- `target_hypothesis.tcp_ttl_steps: 20`

## 验证

### 单元检查 `scripts/check_route_a.py` → **14/14 PASS**

含：`semantic_reject` / `rgb_semantic_worker` / `delayed_tcp` / `delayed_semantic_reject` / `no_auto_soft_commit`

### Smoke v1（修门控前）`eval_logs/route_a_sem_delay_smoke_20260709_224821/`

2 ep，均 `false_positive`；但链路已通：

| 指标 | ep45 | ep42 |
|------|------|------|
| `route_a_semantic_score` | 0.104 | 0.119 |
| `route_a_queue_delivered` | 419 | 487 |
| `route_a_tcp_delay_steps` | 3 | 3 |
| `route_a_blocked_legacy_navigate` | 298 | 455 |
| `stop_called` | 0 | 0 |

日志可见：`queued=True` → 3 步后 `delay_age=3` + `arb=accept/reject`；`sem≈0.10` 触发 `pending_to_rejected`。

问题：观察路径 `auto_soft_commit` 会在延迟 reject 到达前放行 navigate；低 conf REJECT 被 `low_quality→weak_merge` 冲淡。

### 门控修复（随后）

1. 去掉 observation 自动 soft_commit
2. REJECT TCP 直接 accept 应用，不走 low_quality weak_merge
3. 语义 `sem≤0.12` 无条件 veto（不再要求 temporal 低）

### Smoke v2（修门控后）`eval_logs/route_a_sem_delay_v2_20260709_230116/`

| | ep45 (v1→v2) | ep42 (v1→v2) |
|--|--------------|--------------|
| navigate 步数 | 124 → **47** | 34 → **48** |
| navigate_enter | 79 → **83** | 12 → **20** |
| blocked_legacy_nav | 298 → **375** | 455 → **442** |
| 终态 hypothesis | rejected | **rejected** |
| last_tcp | downgrade/weak_merge → **pending_to_rejected / accept** | 同左 |
| stop_called | 0 | 0 |
| semantic_score | ~0.12 | ~0.11 |
| queue_delivered | 419 / 487 | 同量级 |

关键日志（ep45）：

```text
step=78 queued reject sem=0.108 state=pending   # 入队，未立刻应用
step=81 delay_age=3 arb=reject                  # 3 步后交付
step=83 soft_commit via delayed TCP             # 仅 TCP 可升 soft_commit
step=86 pending_to_rejected arb=accept → rejected
```

说明：语义 + 延迟链路完整；修门控后 **REJECT 真正落地**，不再被 observation 抢先 soft_commit。两 ep 仍记 `false_positive`（检测存在但未成功；`stop_called=0`，未对 FP 误 STOP）。

## 跑法

```bash
# 小规模验证（推荐 1–3 ep）
bash scripts/run_aware_route_a.sh 2 0

# 单元
PYTHONPATH=. python scripts/check_route_a.py
```

## 下一步（仍不做大规模）

1. 可选：负例轨迹 / region anchor / 3DGS verify worker
2. 对照规模再谈 50 ep（等 GPU3 全量结束后）
3. 真阳性 episode 抽 1–2 个，确认语义不会误杀正确目标