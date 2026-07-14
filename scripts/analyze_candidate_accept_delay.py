#!/usr/bin/env python3
"""Analyze candidate acceptance delay at episode+track granularity."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", help="Optional output JSON path")
    return parser.parse_args()


def track_key(event: Dict[str, Any]) -> Tuple[Any, Any]:
    return (event.get("_manifest_order"), event.get("track_id"))


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    events_path = run_dir / "events.jsonl"
    if not events_path.exists():
        raise SystemExit(f"Missing events.jsonl: {events_path}")

    tracks: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    event_counts = Counter()
    with events_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            name = event.get("event")
            event_counts[str(name)] += 1
            if name not in {"target_candidate", "candidate_accepted"}:
                continue
            tid = event.get("track_id")
            if tid is None:
                continue
            rec = tracks.setdefault(
                track_key(event),
                {
                    "manifest_order": event.get("_manifest_order"),
                    "scene_id": event.get("scene_id"),
                    "source_episode_id": event.get("_manifest_source_episode_id"),
                    "track_id": tid,
                    "target_category": event.get("target_category"),
                    "first_candidate_step": None,
                    "first_accept_step": None,
                    "first_accept_observation_count": None,
                    "first_accept_reason_codes": None,
                },
            )
            step = event.get("step")
            if name == "target_candidate" and rec["first_candidate_step"] is None:
                rec["first_candidate_step"] = step
            if name == "candidate_accepted" and rec["first_accept_step"] is None:
                rec["first_accept_step"] = step
                rec["first_accept_observation_count"] = event.get("observation_count")
                rec["first_accept_reason_codes"] = event.get("reason_codes")

    rows = []
    delays = []
    accept_obs = []
    for rec in tracks.values():
        if rec["first_candidate_step"] is None or rec["first_accept_step"] is None:
            continue
        delay = int(rec["first_accept_step"]) - int(rec["first_candidate_step"])
        row = dict(rec)
        row["accept_delay_steps"] = delay
        rows.append(row)
        delays.append(delay)
        if rec["first_accept_observation_count"] is not None:
            accept_obs.append(float(rec["first_accept_observation_count"]))

    rows.sort(key=lambda item: (int(item["manifest_order"]), str(item["track_id"])))
    summary = {
        "run_dir": str(run_dir),
        "num_tracks_with_accept": len(rows),
        "num_tracks_total": len(tracks),
        "mean_accept_delay_steps": mean(delays) if delays else None,
        "median_accept_delay_steps": median(delays) if delays else None,
        "max_accept_delay_steps": max(delays) if delays else None,
        "min_accept_delay_steps": min(delays) if delays else None,
        "accept_delay_le_3_count": sum(delay <= 3 for delay in delays),
        "accept_delay_le_3_rate": (sum(delay <= 3 for delay in delays) / len(delays)) if delays else None,
        "mean_first_accept_observation_count": mean(accept_obs) if accept_obs else None,
        "event_counts": dict(event_counts),
        "tracks": rows,
    }

    output_path = Path(args.output).resolve() if args.output else run_dir / "candidate_accept_delay_summary.json"
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(output_path)
    print(
        json.dumps(
            {
                "num_tracks_with_accept": summary["num_tracks_with_accept"],
                "mean_accept_delay_steps": summary["mean_accept_delay_steps"],
                "median_accept_delay_steps": summary["median_accept_delay_steps"],
                "accept_delay_le_3_rate": summary["accept_delay_le_3_rate"],
                "mean_first_accept_observation_count": summary["mean_first_accept_observation_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
