#!/usr/bin/env python3
"""Convert raw per-episode JSON files into ordered diagnosis run artifacts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--raw-json-dir", required=True)
    return parser.parse_args()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    manifest = load_json(Path(args.manifest).resolve())
    raw_json_dir = Path(args.raw_json_dir).resolve()

    ordered_records: List[Dict[str, Any]] = []
    event_records: List[Dict[str, Any]] = []
    missing: List[str] = []
    for entry in manifest["episodes"]:
        scene_token = entry["scene_token"]
        source_episode_id = entry["episode_id"]
        run_episode_id = entry.get("run_episode_id", entry["order"])
        candidate_paths = [
            raw_json_dir / f"{source_episode_id}_{scene_token}.json",
            raw_json_dir / f"{run_episode_id}_{scene_token}.json",
        ]
        raw_path = next((path for path in candidate_paths if path.exists()), None)
        if raw_path is None:
            missing.append(candidate_paths[0].name)
            continue
        episode = load_json(raw_path)
        episode["_manifest_order"] = entry["order"]
        episode["_manifest_source_episode_id"] = source_episode_id
        episode["_manifest_run_episode_id"] = str(run_episode_id)
        for event in episode.get("diagnosis_events", []):
            if not isinstance(event, dict):
                continue
            event_row = dict(event)
            event_row.setdefault("scene_id", episode.get("scene_id", entry["scene_id"]))
            event_row.setdefault("episode_id", str(episode.get("episode_id", run_episode_id)))
            event_row.setdefault("target_category", episode.get("target_object"))
            event_row["_manifest_order"] = entry["order"]
            event_row["_manifest_source_episode_id"] = source_episode_id
            event_row["_manifest_run_episode_id"] = str(run_episode_id)
            event_records.append(event_row)
        ordered_records.append(episode)

    episodes_path = run_dir / "episodes.jsonl"
    with episodes_path.open("w", encoding="utf-8") as f:
        for episode in ordered_records:
            f.write(json.dumps(episode, ensure_ascii=False) + "\n")

    events_path = run_dir / "events.jsonl"
    with events_path.open("w", encoding="utf-8") as f:
        for event in sorted(event_records, key=lambda item: (item.get("_manifest_order", 0), item.get("step", 0), item.get("event_id", 0))):
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    success_values = [float(ep.get("success", 0.0)) for ep in ordered_records]
    spl_values = [float(ep.get("spl", 0.0)) for ep in ordered_records]
    soft_spl_values = [float(ep.get("soft_spl", 0.0)) for ep in ordered_records if ep.get("soft_spl") is not None]
    failure_counts = Counter(str(ep.get("failure_cause", "unknown")) for ep in ordered_records)
    candidate_counts = Counter()
    observations_before_accept: List[float] = []
    for event in event_records:
        name = str(event.get("event", ""))
        if name.startswith("candidate_"):
            candidate_counts[name] += 1
            if name == "candidate_accepted" and event.get("observation_count") is not None:
                observations_before_accept.append(float(event["observation_count"]))

    summary = {
        "num_expected": int(manifest["num_episodes"]),
        "num_completed": len(ordered_records),
        "num_missing": len(missing),
        "missing": missing,
        "sr": mean(success_values) if success_values else 0.0,
        "spl": mean(spl_values) if spl_values else 0.0,
        "soft_spl": mean(soft_spl_values) if soft_spl_values else None,
        "failure_counts": dict(failure_counts),
        "candidate_event_counts": dict(candidate_counts),
        "candidate_accept_rate": (
            candidate_counts.get("candidate_accepted", 0)
            / max(
                candidate_counts.get("candidate_accepted", 0)
                + candidate_counts.get("candidate_rejected", 0)
                + candidate_counts.get("candidate_deferred", 0),
                1,
            )
        ),
        "candidate_reject_rate": (
            candidate_counts.get("candidate_rejected", 0)
            / max(
                candidate_counts.get("candidate_accepted", 0)
                + candidate_counts.get("candidate_rejected", 0)
                + candidate_counts.get("candidate_deferred", 0),
                1,
            )
        ),
        "candidate_revoke_count": candidate_counts.get("candidate_revoked", 0),
        "mean_observations_before_accept": mean(observations_before_accept) if observations_before_accept else None,
    }

    summary_path = run_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    summary_md = run_dir / "summary.md"
    lines = [
        f"# {run_dir.name}",
        "",
        f"- expected episodes: {summary['num_expected']}",
        f"- completed episodes: {summary['num_completed']}",
        f"- success rate: {summary['sr']:.4f}",
        f"- SPL: {summary['spl']:.4f}",
    ]
    if summary["soft_spl"] is not None:
        lines.append(f"- SoftSPL: {summary['soft_spl']:.4f}")
    if missing:
        lines.append(f"- missing: {', '.join(missing)}")
    if failure_counts:
        lines.append("")
        lines.append("## Failure Counts")
        for name, count in sorted(failure_counts.items()):
            lines.append(f"- {name}: {count}")
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
