#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probs-jsonl", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--target-recall", type=float, default=0.66)
    parser.add_argument("--min-observations-for-accept", type=int, default=1)
    parser.add_argument("--min-observations-for-reject", type=int, default=2)
    parser.add_argument("--max-threshold-candidates", type=int, default=32)
    parser.add_argument("--allow-below-target-recall", action="store_true", default=False)
    return parser.parse_args()


def _candidate_values_desc(values: np.ndarray, *, max_count: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    uniq = np.unique(arr)
    if uniq.size > max_count:
        quantiles = np.linspace(0.0, 1.0, num=max_count)
        uniq = np.unique(np.quantile(uniq, quantiles))
    return uniq[::-1]


def _metrics_better(candidate: Mapping[str, Any], best: Mapping[str, Any]) -> bool:
    candidate_score = (
        -float(candidate["false_admission_rate"]),
        -float(candidate["false_reject_rate"]),
        -float(candidate["defer_rate"]),
        -(float(candidate["mean_observations_before_decision"]) if candidate["mean_observations_before_decision"] is not None else 1e9),
    )
    best_score = (
        -float(best["false_admission_rate"]),
        -float(best["false_reject_rate"]),
        -float(best["defer_rate"]),
        -(float(best["mean_observations_before_decision"]) if best["mean_observations_before_decision"] is not None else 1e9),
    )
    return candidate_score > best_score


def _best_effort_metrics_better(candidate: Mapping[str, Any], best: Mapping[str, Any]) -> bool:
    candidate_score = (
        float(candidate["recall"]),
        -float(candidate["false_admission_rate"]),
        -float(candidate["false_reject_rate"]),
        -float(candidate["defer_rate"]),
        -(float(candidate["mean_observations_before_decision"]) if candidate["mean_observations_before_decision"] is not None else 1e9),
    )
    best_score = (
        float(best["recall"]),
        -float(best["false_admission_rate"]),
        -float(best["false_reject_rate"]),
        -float(best["defer_rate"]),
        -(float(best["mean_observations_before_decision"]) if best["mean_observations_before_decision"] is not None else 1e9),
    )
    return candidate_score > best_score


def evaluate(rows: list[dict[str, Any]], *, accept_threshold: float, reject_threshold: float, min_observations_for_accept: int, min_observations_for_reject: int, aggregation: str) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["scene_id"], row["episode_id"], row["track_id"])].append(row)

    decisions: list[dict[str, Any]] = []
    for _, items in grouped.items():
        items.sort(key=lambda item: int(item["prefix_observation_count"]))
        label = str(items[0]["label"])
        decision = "defer"
        decision_obs = int(items[-1]["prefix_observation_count"])
        decision_probability = float(max(items[-1]["accept_prob"], items[-1]["reject_prob"]))
        accept_history: list[float] = []
        reject_history: list[float] = []
        for item in items:
            accept_prob = float(item["accept_prob"])
            defer_prob = float(item["defer_prob"])
            reject_prob = float(item["reject_prob"])
            obs_count = int(item["prefix_observation_count"])
            accept_history.append(accept_prob)
            reject_history.append(reject_prob)
            if aggregation == "mean":
                accept_score = float(np.mean(accept_history))
                reject_score = float(np.mean(reject_history))
            elif aggregation == "max":
                accept_score = float(np.max(accept_history))
                reject_score = float(np.max(reject_history))
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")
            if (
                accept_score >= accept_threshold
                and accept_prob >= defer_prob
                and accept_prob >= reject_prob
                and obs_count >= min_observations_for_accept
            ):
                decision = "accept"
                decision_obs = obs_count
                decision_probability = accept_score
                break
            if (
                reject_score >= reject_threshold
                and reject_prob >= defer_prob
                and reject_prob > accept_prob
                and obs_count >= min_observations_for_reject
            ):
                decision = "reject"
                decision_obs = obs_count
                decision_probability = reject_score
                break
        decisions.append({"label": label, "decision": decision, "decision_observation_count": decision_obs, "decision_probability": decision_probability})

    positive_tracks = [item for item in decisions if item["label"] == "positive"]
    negative_tracks = [item for item in decisions if item["label"] != "positive"]
    accepted = [item for item in decisions if item["decision"] == "accept"]
    rejected = [item for item in decisions if item["decision"] == "reject"]
    deferred = [item for item in decisions if item["decision"] == "defer"]
    tp_accept = sum(item["label"] == "positive" for item in accepted)
    false_accept = sum(item["label"] != "positive" for item in accepted)
    false_reject = sum(item["label"] == "positive" for item in rejected)
    recall = tp_accept / len(positive_tracks) if positive_tracks else 0.0
    false_admission_rate = false_accept / len(negative_tracks) if negative_tracks else 0.0
    false_reject_rate = false_reject / len(positive_tracks) if positive_tracks else 0.0
    accept_precision = tp_accept / len(accepted) if accepted else 0.0
    defer_rate = len(deferred) / len(decisions) if decisions else 0.0
    mean_obs_before_decision = float(np.mean([item["decision_observation_count"] for item in decisions if item["decision"] != "defer"])) if any(item["decision"] != "defer" for item in decisions) else None
    return {
        "num_tracks": len(decisions),
        "num_positive_tracks": len(positive_tracks),
        "num_negative_tracks": len(negative_tracks),
        "accepted_tracks": len(accepted),
        "rejected_tracks": len(rejected),
        "deferred_tracks": len(deferred),
        "recall": recall,
        "false_admission_rate": false_admission_rate,
        "false_reject_rate": false_reject_rate,
        "accept_precision": accept_precision,
        "defer_rate": defer_rate,
        "mean_observations_before_decision": mean_obs_before_decision,
        "true_candidate_reject_count": false_reject,
        "accept_threshold": accept_threshold,
        "reject_threshold": reject_threshold,
        "aggregation": aggregation,
        "decision_mode": "tristate_temporal_aggregation",
    }


def main() -> None:
    args = parse_args()
    rows = [json.loads(line) for line in Path(args.probs_jsonl).open(encoding="utf-8") if line.strip()]
    accept_values = np.asarray([row["accept_prob"] for row in rows], dtype=np.float64)
    reject_values = np.asarray([row["reject_prob"] for row in rows], dtype=np.float64)
    accept_candidates = _candidate_values_desc(accept_values, max_count=args.max_threshold_candidates)
    reject_candidates = _candidate_values_desc(reject_values, max_count=max(8, args.max_threshold_candidates // 2))

    best_metrics = None
    best_params = None
    for aggregation in ("mean", "max"):
        for accept_threshold in accept_candidates:
            for reject_threshold in reject_candidates:
                metrics = evaluate(
                    rows,
                    accept_threshold=float(accept_threshold),
                    reject_threshold=float(reject_threshold),
                    min_observations_for_accept=args.min_observations_for_accept,
                    min_observations_for_reject=args.min_observations_for_reject,
                    aggregation=aggregation,
                )
                if metrics["recall"] < args.target_recall:
                    continue
                if best_metrics is None or _metrics_better(metrics, best_metrics):
                    best_metrics = metrics
                    best_params = (aggregation, float(accept_threshold), float(reject_threshold))

    if best_metrics is None or best_params is None:
        if not args.allow_below_target_recall:
            raise ValueError(f"Unable to satisfy target recall {args.target_recall:.3f}")
        for aggregation in ("mean", "max"):
            for accept_threshold in accept_candidates:
                for reject_threshold in reject_candidates:
                    metrics = evaluate(
                        rows,
                        accept_threshold=float(accept_threshold),
                        reject_threshold=float(reject_threshold),
                        min_observations_for_accept=args.min_observations_for_accept,
                        min_observations_for_reject=args.min_observations_for_reject,
                        aggregation=aggregation,
                    )
                    if best_metrics is None or _best_effort_metrics_better(metrics, best_metrics):
                        best_metrics = metrics
                        best_params = (aggregation, float(accept_threshold), float(reject_threshold))
    if best_metrics is None or best_params is None:
        raise ValueError("Unable to find temporal aggregation setting")

    aggregation, accept_threshold, reject_threshold = best_params
    report = {
        "probs_jsonl": args.probs_jsonl,
        "thresholds": {
            "aggregation": aggregation,
            "accept_threshold": accept_threshold,
            "reject_threshold": reject_threshold,
            "min_observations_for_accept": args.min_observations_for_accept,
            "min_observations_for_reject": args.min_observations_for_reject,
            "target_recall": args.target_recall,
        },
        "selected_metrics": best_metrics,
    }
    Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
