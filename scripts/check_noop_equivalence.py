#!/usr/bin/env python3
"""Check baseline vs noop diagnosis equivalence and fail on mismatches."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--candidate-run", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    subprocess.run(
        [
            "python",
            "scripts/compare_diagnosis_runs.py",
            "--baseline-run",
            args.baseline_run,
            "--candidate-run",
            args.candidate_run,
            "--output-dir",
            args.output_dir,
        ],
        check=True,
    )
    report = json.loads((Path(args.output_dir) / "report.json").read_text(encoding="utf-8"))
    checks = {
        "episode_order_match": bool(report["episode_order_match"]),
        "global_action_trace_match": bool(report["global_action_trace_match"]),
        "episode_action_trace_mismatches": int(report["mismatch_counts"]["episode_action_trace"]) == 0,
        "navigate_enter_step_mismatches": int(report["mismatch_counts"]["navigate_enter_step"]) == 0,
        "stop_called_step_mismatches": int(report["mismatch_counts"]["stop_called_step"]) == 0,
        "success_mismatches": int(report["mismatch_counts"]["success"]) == 0,
        "spl_mismatches": int(report["mismatch_counts"]["spl"]) == 0,
        "step_count_mismatches": int(report["mismatch_counts"]["step_count"]) == 0,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(f"No-op equivalence failed: {', '.join(failed)}")
    print(json.dumps({"status": "ok", "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
