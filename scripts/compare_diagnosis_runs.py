#!/usr/bin/env python3
"""Compare two diagnosis runs for manifest order, metrics, and action traces."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--candidate-run", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_actions(path: Path) -> List[int]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [int(line.strip()) for line in f if line.strip()]


def episode_trace_lengths(episodes: List[Dict[str, Any]]) -> List[int]:
    lengths: List[int] = []
    for episode in episodes:
        phase0 = episode.get("phase0_diagnosis", {}) or {}
        lengths.append(int(phase0.get("step_count") or 0))
    return lengths


def split_actions(actions: List[int], lengths: List[int]) -> List[List[int]]:
    out: List[List[int]] = []
    cursor = 0
    for length in lengths:
        out.append(actions[cursor : cursor + length])
        cursor += length
    return out


def sha256_actions(actions: List[int]) -> str:
    payload = ",".join(str(x) for x in actions).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    args = parse_args()
    baseline_run = Path(args.baseline_run).resolve()
    candidate_run = Path(args.candidate_run).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_eps = load_jsonl(baseline_run / "episodes.jsonl")
    candidate_eps = load_jsonl(candidate_run / "episodes.jsonl")
    baseline_actions = load_actions(baseline_run / "actions" / "actions.txt")
    candidate_actions = load_actions(candidate_run / "actions" / "actions.txt")

    baseline_lengths = episode_trace_lengths(baseline_eps)
    candidate_lengths = episode_trace_lengths(candidate_eps)
    baseline_action_eps = split_actions(baseline_actions, baseline_lengths)
    candidate_action_eps = split_actions(candidate_actions, candidate_lengths)

    report: Dict[str, Any] = {
        "baseline_run": str(baseline_run),
        "candidate_run": str(candidate_run),
        "num_baseline_episodes": len(baseline_eps),
        "num_candidate_episodes": len(candidate_eps),
        "episode_order_match": [
            [ep.get("_manifest_order"), ep.get("scene_id"), ep.get("_manifest_source_episode_id")]
            for ep in baseline_eps
        ]
        == [
            [ep.get("_manifest_order"), ep.get("scene_id"), ep.get("_manifest_source_episode_id")]
            for ep in candidate_eps
        ],
        "global_action_trace_match": baseline_actions == candidate_actions,
        "global_action_trace_sha256": {
            "baseline": sha256_actions(baseline_actions),
            "candidate": sha256_actions(candidate_actions),
        },
        "episodes": [],
    }

    total = min(len(baseline_eps), len(candidate_eps))
    for idx in range(total):
        base = baseline_eps[idx]
        cand = candidate_eps[idx]
        base_phase0 = base.get("phase0_diagnosis", {}) or {}
        cand_phase0 = cand.get("phase0_diagnosis", {}) or {}
        base_trace = baseline_action_eps[idx] if idx < len(baseline_action_eps) else []
        cand_trace = candidate_action_eps[idx] if idx < len(candidate_action_eps) else []
        report["episodes"].append(
            {
                "order": idx,
                "scene_id": base.get("scene_id"),
                "source_episode_id": base.get("_manifest_source_episode_id"),
                "action_trace_match": base_trace == cand_trace,
                "action_trace_sha256": {
                    "baseline": sha256_actions(base_trace),
                    "candidate": sha256_actions(cand_trace),
                },
                "navigate_enter_step_match": base_phase0.get("navigate_enter_step") == cand_phase0.get("navigate_enter_step"),
                "stop_called_step_match": base_phase0.get("stop_called_step") == cand_phase0.get("stop_called_step"),
                "success_match": base.get("success") == cand.get("success"),
                "spl_match": base.get("spl") == cand.get("spl"),
                "step_count_match": base_phase0.get("step_count") == cand_phase0.get("step_count"),
            }
        )

    report["mismatch_counts"] = {
        "episode_action_trace": sum(not ep["action_trace_match"] for ep in report["episodes"]),
        "navigate_enter_step": sum(not ep["navigate_enter_step_match"] for ep in report["episodes"]),
        "stop_called_step": sum(not ep["stop_called_step_match"] for ep in report["episodes"]),
        "success": sum(not ep["success_match"] for ep in report["episodes"]),
        "spl": sum(not ep["spl_match"] for ep in report["episodes"]),
        "step_count": sum(not ep["step_count_match"] for ep in report["episodes"]),
    }

    (output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_lines = [
        f"# {baseline_run.name} vs {candidate_run.name}",
        "",
        f"- episode_order_match: {report['episode_order_match']}",
        f"- global_action_trace_match: {report['global_action_trace_match']}",
        f"- episode_action_trace_mismatches: {report['mismatch_counts']['episode_action_trace']}",
        f"- navigate_enter_step_mismatches: {report['mismatch_counts']['navigate_enter_step']}",
        f"- stop_called_step_mismatches: {report['mismatch_counts']['stop_called_step']}",
        f"- success_mismatches: {report['mismatch_counts']['success']}",
        f"- spl_mismatches: {report['mismatch_counts']['spl']}",
        f"- step_count_mismatches: {report['mismatch_counts']['step_count']}",
    ]
    (output_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
