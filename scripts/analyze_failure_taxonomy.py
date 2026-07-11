#!/usr/bin/env python3
"""Heuristic mutually-exclusive failure taxonomy over diagnosis episodes/events."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


CLASSIFICATION_VERSION = "v1_event_first_heuristic"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--events", required=True)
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


def classify_episode(ep: Dict[str, Any], events: List[Dict[str, Any]]) -> Dict[str, Any]:
    if float(ep.get("success", 0.0)) == 1.0:
        return {
            "primary_failure": "",
            "primary_failure_reason": "successful_episode",
            "secondary_failures": [],
            "evidence_event_ids": [],
            "classification_version": CLASSIFICATION_VERSION,
            "classification_confidence": 1.0,
            "needs_manual_review": False,
            "association_ambiguous": False,
        }

    failure_cause = str(ep.get("failure_cause", "unknown"))
    phase0 = ep.get("phase0_diagnosis", {}) or {}
    candidate_events = [event for event in events if event.get("event") == "target_candidate"]
    stop_events = [event for event in events if event.get("event") == "stop_attempt"]
    nav_enter_events = [event for event in events if event.get("event") == "target_navigation_enter"]
    semantic_positive_candidates = [event for event in candidate_events if event.get("gt_semantic_match") is True]
    semantic_negative_candidates = [event for event in candidate_events if event.get("gt_semantic_match") is False]
    evidence_ids = [event.get("event_id") for event in events[:8] if event.get("event_id") is not None]
    secondary: List[str] = []
    confidence = 0.55
    needs_review = False
    association_ambiguous = False

    if semantic_negative_candidates and not semantic_positive_candidates:
        primary = "semantic_false_positive"
        reason = "candidate events have gt_semantic_match=false without any positive target candidate"
        evidence_ids = [
            event.get("event_id")
            for event in semantic_negative_candidates[:8]
            if event.get("event_id") is not None
        ]
        confidence = 0.95
    elif failure_cause == "false_positive":
        primary = "semantic_false_positive"
        reason = "legacy failure_cause=false_positive and target_detected=true"
        confidence = 0.9
    elif failure_cause == "false_negative":
        primary = "detector_false_negative"
        reason = "legacy failure_cause=false_negative"
        confidence = 0.9
    elif failure_cause.endswith("_feasible"):
        primary = "frontier_search_failure"
        reason = "legacy failure_cause indicates target never seen in feasible map"
        confidence = 0.8
    elif failure_cause.endswith("_likely_infeasible"):
        primary = "timeout_or_other"
        reason = "legacy failure_cause indicates likely infeasible episode"
        confidence = 0.6
        needs_review = True
    elif semantic_positive_candidates and ep.get("stop_called"):
        primary = "wrong_stop_pose"
        reason = "semantic-positive candidate reached but final STOP still failed"
        evidence_ids = [
            event.get("event_id")
            for event in (semantic_positive_candidates[:4] + stop_events[:4])
            if event.get("event_id") is not None
        ]
        confidence = 0.75
        secondary.append("last_meter_failure")
    elif ep.get("target_detected") and ep.get("stop_called"):
        primary = "wrong_stop_pose"
        reason = "target_detected=true and stop_called=true without success"
        confidence = 0.6
        secondary.append("last_meter_failure")
        needs_review = True
    elif semantic_positive_candidates and nav_enter_events:
        primary = "last_meter_failure"
        reason = "semantic-positive candidate entered target navigation but episode still failed"
        evidence_ids = [
            event.get("event_id")
            for event in (semantic_positive_candidates[:4] + nav_enter_events[:4] + stop_events[:2])
            if event.get("event_id") is not None
        ]
        confidence = 0.7
    elif ep.get("target_detected"):
        primary = "last_meter_failure"
        reason = "target_detected=true without success and no legacy FP/FN label"
        confidence = 0.6
        if phase0.get("navigate_enter_step") is None:
            secondary.append("frontier_search_failure")
    else:
        primary = "timeout_or_other"
        reason = "insufficient evidence for stricter taxonomy bucket"
        confidence = 0.4
        needs_review = True

    if primary in {"timeout_or_other", "wrong_stop_pose", "last_meter_failure"}:
        association_ambiguous = True

    return {
        "primary_failure": primary,
        "primary_failure_reason": reason,
        "secondary_failures": secondary,
        "evidence_event_ids": evidence_ids,
        "classification_version": CLASSIFICATION_VERSION,
        "classification_confidence": confidence,
        "needs_manual_review": needs_review,
        "association_ambiguous": association_ambiguous,
    }


def main() -> None:
    args = parse_args()
    episodes = load_jsonl(Path(args.episodes).resolve())
    events = load_jsonl(Path(args.events).resolve())
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    events_by_episode: Dict[tuple[Any, Any, Any], List[Dict[str, Any]]] = defaultdict(list)
    for event in events:
        key = (event.get("_manifest_order"), event.get("scene_id"), event.get("_manifest_source_episode_id"))
        events_by_episode[key].append(event)

    fieldnames = [
        "order",
        "scene_id",
        "source_episode_id",
        "success",
        "failure_cause",
        "primary_failure",
        "primary_failure_reason",
        "secondary_failures",
        "evidence_event_ids",
        "classification_version",
        "classification_confidence",
        "needs_manual_review",
        "association_ambiguous",
    ]
    rows: List[Dict[str, Any]] = []
    ambiguous_rows: List[Dict[str, Any]] = []
    summary_counter: Counter[str] = Counter()
    failed_total = 0
    for ep in episodes:
        key = episode_key(ep)
        result = classify_episode(ep, events_by_episode.get(key, []))
        row = {
            "order": ep.get("_manifest_order"),
            "scene_id": ep.get("scene_id"),
            "source_episode_id": ep.get("_manifest_source_episode_id"),
            "success": ep.get("success"),
            "failure_cause": ep.get("failure_cause"),
            "primary_failure": result["primary_failure"],
            "primary_failure_reason": result["primary_failure_reason"],
            "secondary_failures": json.dumps(result["secondary_failures"], ensure_ascii=False),
            "evidence_event_ids": json.dumps(result["evidence_event_ids"], ensure_ascii=False),
            "classification_version": result["classification_version"],
            "classification_confidence": result["classification_confidence"],
            "needs_manual_review": result["needs_manual_review"],
            "association_ambiguous": result["association_ambiguous"],
        }
        rows.append(row)
        if float(ep.get("success", 0.0)) != 1.0:
            failed_total += 1
            summary_counter[result["primary_failure"]] += 1
        if result["needs_manual_review"] or result["association_ambiguous"]:
            ambiguous_rows.append(row)

    with (output_dir / "failure_taxonomy.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / "ambiguous_cases.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(ambiguous_rows)

    summary = {
        "classification_version": CLASSIFICATION_VERSION,
        "total_episodes": len(episodes),
        "failed_episodes": failed_total,
        "primary_failure_counts": dict(summary_counter),
        "sum_primary_failures": sum(summary_counter.values()),
        "unknown_or_other_rate": (summary_counter.get("timeout_or_other", 0) / failed_total) if failed_total else 0.0,
        "ambiguous_cases": len(ambiguous_rows),
        "gt_candidate_annotations_available_episodes": sum(
            1
            for row in rows
            if row["primary_failure_reason"].startswith("candidate events have gt_semantic_match")
            or row["primary_failure_reason"].startswith("semantic-positive candidate")
        ),
    }
    (output_dir / "failure_taxonomy_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
