#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    summary_path = run_dir / "summary.json"
    events_path = run_dir / "events.jsonl"
    episodes_path = run_dir / "episodes.jsonl"

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    events = load_jsonl(events_path)
    episodes = load_jsonl(episodes_path)

    event_counts = Counter(str(row.get("event")) for row in events if str(row.get("event", "")).startswith("candidate_"))
    accept_obs = [float(row.get("observation_count")) for row in events if row.get("event") == "candidate_accepted" and row.get("observation_count") is not None]
    defer_count = event_counts.get("candidate_deferred", 0)
    accept_count = event_counts.get("candidate_accepted", 0)
    reject_count = event_counts.get("candidate_rejected", 0)
    revoke_count = event_counts.get("candidate_revoked", 0)
    total_decisions = max(accept_count + reject_count + defer_count, 1)

    report = {
        "run_dir": str(run_dir),
        "sr": summary.get("sr"),
        "spl": summary.get("spl"),
        "soft_spl": summary.get("soft_spl"),
        "failure_counts": summary.get("failure_counts"),
        "candidate_event_counts": dict(event_counts),
        "accept_rate": accept_count / total_decisions,
        "reject_rate": reject_count / total_decisions,
        "defer_rate": defer_count / total_decisions,
        "revoke_count": revoke_count,
        "mean_observations_before_accept": (sum(accept_obs) / len(accept_obs)) if accept_obs else None,
        "num_completed_episodes": len(episodes),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
