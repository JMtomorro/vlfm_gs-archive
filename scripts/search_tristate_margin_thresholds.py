#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlfm.candidate_admission.dataset_writer import load_jsonl, sha256_file
from vlfm.candidate_admission.offline_eval import apply_normalization, extract_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--split", choices=["all", "train", "val"], default="val")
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


def evaluate_margin_thresholds(
    rows: Sequence[Mapping[str, Any]],
    probabilities: np.ndarray,
    *,
    accept_threshold: float,
    accept_margin: float,
    reject_threshold: float,
    reject_margin: float,
    min_observations_for_accept: int,
    min_observations_for_reject: int,
) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row, prob in zip(rows, probabilities):
        key = (str(row.get("scene_id", "")), str(row.get("episode_id", "")), str(row.get("track_id", "")))
        item = dict(row)
        item["class_probabilities"] = [float(prob[0]), float(prob[1]), float(prob[2])]
        grouped[key].append(item)

    decisions: list[dict[str, Any]] = []
    for key, items in grouped.items():
        items.sort(key=lambda item: int(item.get("prefix_observation_count", 0)))
        label = str(items[0].get("label", "unknown"))
        decision = "defer"
        decision_obs = int(items[-1].get("prefix_observation_count", 0))
        decision_probability = float(max(items[-1]["class_probabilities"][0], items[-1]["class_probabilities"][2]))
        for item in items:
            accept_prob, defer_prob, reject_prob = [float(v) for v in item["class_probabilities"]]
            obs_count = int(item.get("prefix_observation_count", 0))
            accept_gap = accept_prob - max(defer_prob, reject_prob)
            reject_gap = reject_prob - max(defer_prob, accept_prob)
            if (
                accept_prob >= accept_threshold
                and accept_gap >= accept_margin
                and obs_count >= min_observations_for_accept
            ):
                decision = "accept"
                decision_obs = obs_count
                decision_probability = accept_prob
                break
            if (
                reject_prob >= reject_threshold
                and reject_gap >= reject_margin
                and obs_count >= min_observations_for_reject
            ):
                decision = "reject"
                decision_obs = obs_count
                decision_probability = reject_prob
                break
        decisions.append(
            {
                "scene_id": key[0],
                "episode_id": key[1],
                "track_id": key[2],
                "label": label,
                "decision": decision,
                "decision_observation_count": decision_obs,
                "decision_probability": decision_probability,
            }
        )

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
    mean_obs_before_decision = (
        float(np.mean([item["decision_observation_count"] for item in decisions if item["decision"] != "defer"]))
        if any(item["decision"] != "defer" for item in decisions)
        else None
    )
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
        "accept_margin": accept_margin,
        "reject_threshold": reject_threshold,
        "reject_margin": reject_margin,
        "decision_mode": "tristate_margin",
    }


def main() -> None:
    try:
        import torch
    except Exception as exc:
        raise SystemExit(f"torch is required: {exc}") from exc

    from vlfm.candidate_admission.verifiers.learned import CandidateMLP

    args = parse_args()
    dataset_path = Path(args.dataset_jsonl).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    output_path = Path(args.output_json).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = torch.load(ckpt_path, map_location="cpu")
    rows = [row for row in load_jsonl(dataset_path) if str(row.get("label")) in {"positive", "negative"}]
    train_scenes = set(payload.get("train_scenes") or [])
    val_scenes = set(payload.get("val_scenes") or [])
    if args.split == "train":
        rows = [row for row in rows if str(row.get("scene_id", "")) in train_scenes]
    elif args.split == "val":
        rows = [row for row in rows if str(row.get("scene_id", "")) in val_scenes]

    feature_names = list(payload["feature_names"])
    x = apply_normalization(
        extract_matrix(rows, feature_names),
        np.asarray(payload["mean"], dtype=np.float32),
        np.asarray(payload["std"], dtype=np.float32),
    )
    model = CandidateMLP(len(feature_names), output_dim=3)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(np.asarray(x, dtype=np.float32))), dim=-1).cpu().numpy()

    accept_candidates = _candidate_values_desc(probs[:, 0], max_count=args.max_threshold_candidates)
    accept_margin_candidates = _candidate_values_desc(probs[:, 0] - np.maximum(probs[:, 1], probs[:, 2]), max_count=args.max_threshold_candidates)
    reject_candidates = _candidate_values_desc(probs[:, 2], max_count=max(8, args.max_threshold_candidates // 2))
    reject_margin_candidates = _candidate_values_desc(probs[:, 2] - np.maximum(probs[:, 1], probs[:, 0]), max_count=max(8, args.max_threshold_candidates // 2))

    best_metrics: dict[str, Any] | None = None
    best_params: tuple[float, float, float, float] | None = None
    for accept_threshold in accept_candidates:
        for accept_margin in accept_margin_candidates:
            for reject_threshold in reject_candidates:
                for reject_margin in reject_margin_candidates:
                    metrics = evaluate_margin_thresholds(
                        rows,
                        probs,
                        accept_threshold=float(accept_threshold),
                        accept_margin=float(accept_margin),
                        reject_threshold=float(reject_threshold),
                        reject_margin=float(reject_margin),
                        min_observations_for_accept=args.min_observations_for_accept,
                        min_observations_for_reject=args.min_observations_for_reject,
                    )
                    if metrics["recall"] < args.target_recall:
                        continue
                    if best_metrics is None or _metrics_better(metrics, best_metrics):
                        best_metrics = metrics
                        best_params = (
                            float(accept_threshold),
                            float(accept_margin),
                            float(reject_threshold),
                            float(reject_margin),
                        )

    if best_metrics is None or best_params is None:
        if not args.allow_below_target_recall:
            raise ValueError(f"Unable to satisfy target recall {args.target_recall:.3f}")
        for accept_threshold in accept_candidates:
            for accept_margin in accept_margin_candidates:
                for reject_threshold in reject_candidates:
                    for reject_margin in reject_margin_candidates:
                        metrics = evaluate_margin_thresholds(
                            rows,
                            probs,
                            accept_threshold=float(accept_threshold),
                            accept_margin=float(accept_margin),
                            reject_threshold=float(reject_threshold),
                            reject_margin=float(reject_margin),
                            min_observations_for_accept=args.min_observations_for_accept,
                            min_observations_for_reject=args.min_observations_for_reject,
                        )
                        if best_metrics is None or _best_effort_metrics_better(metrics, best_metrics):
                            best_metrics = metrics
                            best_params = (
                                float(accept_threshold),
                                float(accept_margin),
                                float(reject_threshold),
                                float(reject_margin),
                            )
    if best_metrics is None or best_params is None:
        raise ValueError("Unable to find margin-aware threshold setting")

    accept_threshold, accept_margin, reject_threshold, reject_margin = best_params
    report = {
        "dataset_jsonl": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "checkpoint": str(ckpt_path),
        "split": args.split,
        "thresholds": {
            "accept_threshold": accept_threshold,
            "accept_margin": accept_margin,
            "reject_threshold": reject_threshold,
            "reject_margin": reject_margin,
            "min_observations_for_accept": args.min_observations_for_accept,
            "min_observations_for_reject": args.min_observations_for_reject,
            "target_recall": args.target_recall,
        },
        "selected_metrics": best_metrics,
    }
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
