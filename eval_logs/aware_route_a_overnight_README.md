# Route A 过夜批量评测 (100 ep)

- **启动时间**: 2026-07-10 01:00 CST
- **GPU**: 物理 GPU0（`NVIDIA_VISIBLE_DEVICES=0`，未占用 GPU3 ablation）
- **配置**: `aware_route_a_mvp` + STOP/SPL 修复
- **Episodes**: 100（val split，无视频）

## 路径

| 项 | 路径 |
|----|------|
| 主日志 | `eval_logs/aware_route_a_20260710_010023/route_a.log` |
| JSON 指标 | `eval_logs/aware_route_a_20260710_010023/json/` |
| 启动器日志 | `eval_logs/aware_route_a_overnight_launcher.log` |
| PID 文件 | `eval_logs/aware_route_a_overnight.pid` |

## 明早验收命令

```bash
cd /home/sjm/Habitat/project/vlfm_gs

# 进度 / 是否跑完
tail -5 eval_logs/aware_route_a_20260710_010023/route_a.log
ls eval_logs/aware_route_a_20260710_010023/json/*.json | wc -l

# 汇总指标
python scripts/analyze_phase0.py --json-dir eval_logs/aware_route_a_20260710_010023/json
python scripts/analyze_phase0.py --log eval_logs/aware_route_a_20260710_010023/route_a.log

# Route A 关键日志
rg 'Average episode|failed due to|RouteA.*STOP' eval_logs/aware_route_a_20260710_010023/route_a.log | tail -30
```

## 预估耗时

约 2.5–3 min/ep → 100 ep 约 **4–5 小时**，预计 05:00–06:00 完成。

## 停止（如需）

```bash
kill $(cat eval_logs/aware_route_a_overnight.pid)
docker stop docker-vlfm-run-7ed93127b4a7  # 若容器仍在
```
