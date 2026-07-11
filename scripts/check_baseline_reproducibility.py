#!/usr/bin/env python3
"""Check B1 vs B2 reproducibility against the P4 gate."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-success-mismatch", type=int, default=2)
    parser.add_argument("--max-sr-delta-pp", type=float, default=1.0)
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    args = parse_args()
    run_a = Path(args.run_a).resolve()
    run_b = Path(args.run_b).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    compare_report = load_json(output_dir / "report.json") if (output_dir / "report.json").exists() else None
    if compare_report is None:
        import subprocess

        subprocess.run(
            [
                "python",
                "scripts/compare_diagnosis_runs.py",
                "--baseline-run",
                str(run_a),
                "--candidate-run",
                str(run_b),
                "--output-dir",
                str(output_dir),
            ],
            check=True,
        )
        compare_report = load_json(output_dir / "report.json")

    a_summary = load_json(run_a / "summary.json")
    b_summary = load_json(run_b / "summary.json")
    a_episodes = load_jsonl(run_a / "episodes.jsonl")
    b_episodes = load_jsonl(run_b / "episodes.jsonl")

    success_mismatch = compare_report["mismatch_counts"]["success"]
    step_mismatch = compare_report["mismatch_counts"]["step_count"]
    action_mismatch = compare_report["mismatch_counts"]["episode_action_trace"]
    sr_delta_pp = abs(float(a_summary["sr"]) - float(b_summary["sr"])) * 100.0
    spl_delta = float(b_summary["spl"]) - float(a_summary["spl"])

    failure_a = Counter(str(ep.get("failure_cause", "")) for ep in a_episodes if float(ep.get("success", 0.0)) != 1.0)
    failure_b = Counter(str(ep.get("failure_cause", "")) for ep in b_episodes if float(ep.get("success", 0.0)) != 1.0)

    gate_pass = (
        bool(compare_report["episode_order_match"])
        and success_mismatch <= args.max_success_mismatch
        and sr_delta_pp <= args.max_sr_delta_pp
    )

    report = {
        "run_a": str(run_a),
        "run_b": str(run_b),
        "episode_order_match": compare_report["episode_order_match"],
        "success_mismatch_count": success_mismatch,
        "sr_delta_pp": sr_delta_pp,
        "spl_delta": spl_delta,
        "step_count_mismatch_count": step_mismatch,
        "action_trace_hash_mismatch_count": action_mismatch,
        "failure_distribution_a": dict(failure_a),
        "failure_distribution_b": dict(failure_b),
        "gate_pass": gate_pass,
        "thresholds": {
            "max_success_mismatch": args.max_success_mismatch,
            "max_sr_delta_pp": args.max_sr_delta_pp,
        },
    }
    (output_dir / "reproducibility_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        f"# {run_a.name} vs {run_b.name}",
        "",
        f"- episode_order_match: {report['episode_order_match']}",
        f"- success_mismatch_count: {success_mismatch}",
        f"- sr_delta_pp: {sr_delta_pp:.4f}",
        f"- spl_delta: {spl_delta:.4f}",
        f"- step_count_mismatch_count: {step_mismatch}",
        f"- action_trace_hash_mismatch_count: {action_mismatch}",
        f"- gate_pass: {gate_pass}",
    ]
    (output_dir / "reproducibility_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not gate_pass:
        raise SystemExit("Baseline reproducibility gate failed")


if __name__ == "__main__":
    main()
