#!/usr/bin/env python3
"""Analyze oracle trigger coverage and conditional recovery outcomes."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--control-episodes")
    parser.add_argument("--oracle-type")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def episode_key(row: Dict[str, Any]) -> tuple[Any, Any, Any]:
    return (row.get("_manifest_order"), row.get("scene_id"), row.get("_manifest_source_episode_id"))


def get_oracle_field(ep: Dict[str, Any], field: str) -> Any:
    if field in ep:
        return ep.get(field)
    oracle = ep.get("oracle")
    if isinstance(oracle, dict) and field in oracle:
        return oracle.get(field)
    return ep.get(f"oracle.{field}")


def main() -> None:
    args = parse_args()
    episodes = load_jsonl(Path(args.episodes).resolve())
    events = load_jsonl(Path(args.events).resolve())
    control_episodes = load_jsonl(Path(args.control_episodes).resolve()) if args.control_episodes else None
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if control_episodes is not None:
        if len(control_episodes) != len(episodes):
            raise ValueError(
                f"Control/treatment episode count mismatch: control={len(control_episodes)} treatment={len(episodes)}"
            )
        if [episode_key(ep) for ep in control_episodes] != [episode_key(ep) for ep in episodes]:
            raise ValueError("Control/treatment episode order mismatch")

    oracle_events_by_episode: Dict[tuple[Any, Any, Any], List[Dict[str, Any]]] = defaultdict(list)
    for event in events:
        if event.get("event") != "oracle_event":
            continue
        if args.oracle_type and event.get("oracle_type") != args.oracle_type:
            continue
        oracle_events_by_episode[episode_key(event)].append(event)

    episode_rows: List[Dict[str, Any]] = []
    category_counter: Counter[str] = Counter()
    event_type_counter: Counter[str] = Counter()
    trigger_distances: List[float] = []
    remaining_budgets: List[float] = []
    steps_after_first_block: List[float] = []
    path_after_first_block: List[float] = []
    triggered_control_failures = 0
    triggered_recovered = 0
    for idx, ep in enumerate(episodes):
        key = episode_key(ep)
        oracle_events = oracle_events_by_episode.get(key, [])
        for event in oracle_events:
            event_type_counter[str(event.get("oracle_event_type", "unknown"))] += 1
        triggered = bool(oracle_events)
        success = int(round(float(ep.get("success", 0.0))))
        control_success = None
        if control_episodes is not None:
            control_success = int(round(float(control_episodes[idx].get("success", 0.0))))
        if not triggered:
            category = "untriggered"
        elif control_success is None:
            category = "triggered_success" if success else "triggered_but_still_failed"
        elif control_success == 0 and success == 1:
            category = "triggered_recovered"
            triggered_control_failures += 1
            triggered_recovered += 1
        elif control_success == 1 and success == 1:
            category = "triggered_preserved_success"
        elif control_success == 1 and success == 0:
            category = "triggered_harmed"
        else:
            category = "triggered_but_still_failed"
            triggered_control_failures += 1
        category_counter[category] += 1
        stop_events = [event for event in oracle_events if event.get("distance_to_goal") is not None]
        first_distance = None
        if stop_events:
            first_distance = float(stop_events[0]["distance_to_goal"])
            trigger_distances.append(first_distance)
        remaining_budget = None
        remaining_budget = get_oracle_field(ep, "remaining_budget_at_first_block")
        if remaining_budget is not None:
            remaining_budget = float(remaining_budget)
            remaining_budgets.append(remaining_budget)
        steps_after_block = None
        steps_after_block = get_oracle_field(ep, "steps_after_first_block")
        if steps_after_block is not None:
            steps_after_block = float(steps_after_block)
            steps_after_first_block.append(steps_after_block)
        path_after_block = None
        path_after_block = get_oracle_field(ep, "path_length_after_first_block")
        if path_after_block is not None:
            path_after_block = float(path_after_block)
            path_after_first_block.append(path_after_block)
        episode_rows.append(
            {
                "order": ep.get("_manifest_order"),
                "scene_id": ep.get("scene_id"),
                "source_episode_id": ep.get("_manifest_source_episode_id"),
                "triggered": triggered,
                "control_success": control_success,
                "success": success,
                "category": category,
                "oracle_event_count": len(oracle_events),
                "first_trigger_distance_to_goal": first_distance,
                "remaining_budget_at_first_block": remaining_budget,
                "steps_after_first_block": steps_after_block,
                "path_length_after_first_block": path_after_block,
            }
        )

    triggered_total = sum(1 for row in episode_rows if row["triggered"])
    success_after_trigger = sum(
        1 for row in episode_rows if row["triggered"] and row["success"] == 1
    )
    summary = {
        "total_episodes": len(episode_rows),
        "triggered_total": triggered_total,
        "trigger_coverage": (triggered_total / len(episode_rows)) if episode_rows else 0.0,
        "success_after_trigger": success_after_trigger,
        "trigger_success_rate": (success_after_trigger / triggered_total) if triggered_total else 0.0,
        "conditional_recovery_rate": (
            triggered_recovered / triggered_control_failures
        ) if triggered_control_failures and control_episodes is not None else (
            (success_after_trigger / triggered_total) if triggered_total else 0.0
        ),
        "triggered_control_failures": triggered_control_failures if control_episodes is not None else None,
        "triggered_recovered": triggered_recovered if control_episodes is not None else None,
        "recovery_precision": (triggered_recovered / triggered_total) if triggered_total and control_episodes is not None else None,
        "conditional_recovery_rate_vs_failed_control": (
            triggered_recovered / triggered_control_failures
        ) if triggered_control_failures and control_episodes is not None else None,
        "category_counts": dict(category_counter),
        "oracle_event_type_counts": dict(event_type_counter),
        "mean_first_trigger_distance_to_goal": mean(trigger_distances) if trigger_distances else None,
        "remaining_budget_at_first_block": {
            "count": len(remaining_budgets),
            "mean": mean(remaining_budgets) if remaining_budgets else None,
            "median": median(remaining_budgets) if remaining_budgets else None,
            "min": min(remaining_budgets) if remaining_budgets else None,
            "max": max(remaining_budgets) if remaining_budgets else None,
        },
        "steps_after_first_block": {
            "count": len(steps_after_first_block),
            "mean": mean(steps_after_first_block) if steps_after_first_block else None,
            "median": median(steps_after_first_block) if steps_after_first_block else None,
            "min": min(steps_after_first_block) if steps_after_first_block else None,
            "max": max(steps_after_first_block) if steps_after_first_block else None,
        },
        "path_length_after_first_block": {
            "count": len(path_after_first_block),
            "mean": mean(path_after_first_block) if path_after_first_block else None,
            "median": median(path_after_first_block) if path_after_first_block else None,
            "min": min(path_after_first_block) if path_after_first_block else None,
            "max": max(path_after_first_block) if path_after_first_block else None,
        },
    }

    (output_dir / "oracle_trigger_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "oracle_trigger_episodes.json").write_text(
        json.dumps(episode_rows, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
