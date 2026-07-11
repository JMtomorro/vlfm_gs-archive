#!/usr/bin/env python3
"""Basic structural checks for oracle event logging and trace parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--expect-oracle-events", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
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
    events = load_jsonl(run_dir / "events.jsonl")
    oracle_events = [event for event in events if event.get("event") == "oracle_event"]
    if args.expect_oracle_events and not oracle_events:
        raise SystemExit("Expected oracle_event entries but found none")
    if not args.expect_oracle_events and oracle_events:
        raise SystemExit(f"Unexpected oracle_event entries: {len(oracle_events)}")
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "num_events": len(events),
                "num_oracle_events": len(oracle_events),
                "status": "ok",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
