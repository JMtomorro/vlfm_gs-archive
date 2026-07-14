from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from .feature_extractor import FEATURE_NAMES


def split_rows_by_scene(
    rows: Sequence[Mapping[str, Any]],
    *,
    val_fraction: float = 0.2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    scenes = sorted({str(row.get("scene_id", "")) for row in rows})
    if len(scenes) < 2:
        raise ValueError(f"Need at least 2 scenes for scene-disjoint split, got {len(scenes)}")
    target_val = max(1, int(round(len(scenes) * val_fraction)))
    ordered = sorted(scenes, key=lambda scene: (_stable_scene_bucket(scene), scene))
    val_scenes = sorted(ordered[:target_val])
    train_scenes = sorted(scene for scene in scenes if scene not in val_scenes)
    train_rows = [dict(row) for row in rows if str(row.get("scene_id", "")) in train_scenes]
    val_rows = [dict(row) for row in rows if str(row.get("scene_id", "")) in val_scenes]
    return train_rows, val_rows, train_scenes, val_scenes


def extract_matrix(rows: Sequence[Mapping[str, Any]], feature_names: Sequence[str] | None = None) -> np.ndarray:
    names = list(feature_names or FEATURE_NAMES)
    matrix = np.zeros((len(rows), len(names)), dtype=np.float32)
    for idx, row in enumerate(rows):
        matrix[idx, :] = np.asarray([float(row.get(name, 0.0) or 0.0) for name in names], dtype=np.float32)
    return matrix


def compute_normalization(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if matrix.size == 0:
        raise ValueError("Cannot normalize empty feature matrix")
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std = np.where(np.abs(std) < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_normalization(matrix: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((matrix - mean) / std).astype(np.float32)


def labels_from_rows(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray([int(row.get("label_binary", 0)) for row in rows], dtype=np.int64)


def calibrate_thresholds(
    rows: Sequence[Mapping[str, Any]],
    probabilities: Sequence[float],
    *,
    min_observations_for_accept: int = 1,
    min_observations_for_reject: int,
    target_recall: float = 0.97,
    max_threshold_candidates: int = 256,
    max_false_admission_rate: float | None = None,
    max_false_reject_rate: float | None = None,
    require_reject_threshold: bool = False,
    allow_below_target_recall: bool = False,
) -> dict[str, Any]:
    probs = np.asarray(probabilities, dtype=np.float64)
    accept_candidates = _candidate_thresholds_desc(probs, max_count=max_threshold_candidates)
    reject_candidates = _candidate_thresholds_asc(probs, max_count=max_threshold_candidates)
    best_metrics: dict[str, Any] | None = None
    best_pair: tuple[float, float] | None = None

    for accept_threshold in accept_candidates:
        for reject_threshold in reject_candidates:
            if reject_threshold > accept_threshold:
                continue
            metrics = evaluate_thresholds(
                rows,
                probs,
                accept_threshold=float(accept_threshold),
                reject_threshold=float(reject_threshold),
                min_observations_for_accept=min_observations_for_accept,
                min_observations_for_reject=min_observations_for_reject,
            )
            if metrics["recall"] < target_recall:
                continue
            if max_false_admission_rate is not None and metrics["false_admission_rate"] > max_false_admission_rate:
                continue
            if max_false_reject_rate is not None and metrics["false_reject_rate"] > max_false_reject_rate:
                continue
            if require_reject_threshold and reject_threshold < 0.0:
                continue
            if best_metrics is None or _metrics_better(metrics, best_metrics):
                best_metrics = metrics
                best_pair = (float(accept_threshold), float(reject_threshold))

    if best_metrics is None or best_pair is None:
        if max_false_admission_rate is not None or max_false_reject_rate is not None or require_reject_threshold:
            return calibrate_thresholds(
                rows,
                probabilities,
                min_observations_for_accept=min_observations_for_accept,
                min_observations_for_reject=min_observations_for_reject,
                target_recall=target_recall,
                max_threshold_candidates=max_threshold_candidates,
                max_false_admission_rate=None,
                max_false_reject_rate=None,
                require_reject_threshold=False,
                allow_below_target_recall=allow_below_target_recall,
            )
        if allow_below_target_recall:
            fallback_metrics, fallback_pair = _best_effort_thresholds(
                rows,
                probs,
                min_observations_for_accept=min_observations_for_accept,
                min_observations_for_reject=min_observations_for_reject,
                max_threshold_candidates=max_threshold_candidates,
            )
            best_metrics = fallback_metrics
            best_pair = fallback_pair
        else:
            raise ValueError(f"Unable to satisfy target recall {target_recall:.3f} on validation split")

    accept_threshold, reject_threshold = best_pair
    return {
        "accept_threshold": accept_threshold,
        "reject_threshold": reject_threshold,
        "revoke_threshold": reject_threshold,
        "target_recall": target_recall,
        "target_recall_satisfied": float(best_metrics["recall"]) >= float(target_recall),
        "selected_metrics": best_metrics,
        "recall_at_97": _best_accept_only_metrics(rows, probs, target_recall=0.97),
        "recall_at_99": _best_accept_only_metrics(rows, probs, target_recall=0.99),
    }


def best_accept_only_metrics(
    rows: Sequence[Mapping[str, Any]],
    probabilities: Sequence[float],
    *,
    target_recall: float,
) -> dict[str, Any]:
    probs = np.asarray(probabilities, dtype=np.float64)
    return _best_accept_only_metrics(rows, probs, target_recall=target_recall)


def evaluate_thresholds(
    rows: Sequence[Mapping[str, Any]],
    probabilities: Sequence[float],
    *,
    accept_threshold: float,
    reject_threshold: float,
    min_observations_for_accept: int = 1,
    min_observations_for_reject: int,
) -> dict[str, Any]:
    decisions = simulate_track_decisions(
        rows,
        probabilities,
        accept_threshold=accept_threshold,
        reject_threshold=reject_threshold,
        min_observations_for_accept=min_observations_for_accept,
        min_observations_for_reject=min_observations_for_reject,
    )
    if not decisions:
        raise ValueError("No track decisions available for evaluation")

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
        "reject_threshold": reject_threshold,
    }


def simulate_track_decisions(
    rows: Sequence[Mapping[str, Any]],
    probabilities: Sequence[float],
    *,
    accept_threshold: float,
    reject_threshold: float,
    min_observations_for_accept: int = 1,
    min_observations_for_reject: int,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row, prob in zip(rows, probabilities):
        key = (
            str(row.get("scene_id", "")),
            str(row.get("episode_id", "")),
            str(row.get("track_id", "")),
        )
        item = dict(row)
        item["probability"] = float(prob)
        grouped[key].append(item)

    decisions: list[dict[str, Any]] = []
    for key, items in grouped.items():
        items.sort(key=lambda item: int(item.get("prefix_observation_count", 0)))
        label = str(items[0].get("label", "unknown"))
        decision = "defer"
        decision_obs = int(items[-1].get("prefix_observation_count", 0))
        decision_probability = float(items[-1]["probability"])
        for item in items:
            prob = float(item["probability"])
            obs_count = int(item.get("prefix_observation_count", 0))
            if prob >= accept_threshold and obs_count >= min_observations_for_accept:
                decision = "accept"
                decision_obs = obs_count
                decision_probability = prob
                break
            if prob <= reject_threshold and obs_count >= min_observations_for_reject:
                decision = "reject"
                decision_obs = obs_count
                decision_probability = prob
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
                "track_total_observations": int(items[-1].get("track_total_observations", len(items))),
            }
        )
    return decisions


def simulate_tristate_track_decisions(
    rows: Sequence[Mapping[str, Any]],
    probabilities: Sequence[Sequence[float]],
    *,
    min_observations_for_accept: int = 1,
    min_observations_for_reject: int,
) -> list[dict[str, Any]]:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError(f"Expected tri-state probability matrix with shape [N, 3], got {probs.shape}")

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row, prob in zip(rows, probs):
        key = (
            str(row.get("scene_id", "")),
            str(row.get("episode_id", "")),
            str(row.get("track_id", "")),
        )
        item = dict(row)
        item["class_probabilities"] = [float(prob[0]), float(prob[1]), float(prob[2])]
        item["predicted_label"] = int(np.argmax(prob))
        grouped[key].append(item)

    decisions: list[dict[str, Any]] = []
    label_map = {0: "accept", 1: "defer", 2: "reject"}
    for key, items in grouped.items():
        items.sort(key=lambda item: int(item.get("prefix_observation_count", 0)))
        label = str(items[0].get("label", "unknown"))
        decision = "defer"
        decision_obs = int(items[-1].get("prefix_observation_count", 0))
        decision_probability = float(items[-1]["class_probabilities"][0])
        for item in items:
            pred = label_map[int(item["predicted_label"])]
            obs_count = int(item.get("prefix_observation_count", 0))
            class_probabilities = item["class_probabilities"]
            if pred == "accept" and obs_count >= min_observations_for_accept:
                decision = "accept"
                decision_obs = obs_count
                decision_probability = float(class_probabilities[0])
                break
            if pred == "reject" and obs_count >= min_observations_for_reject:
                decision = "reject"
                decision_obs = obs_count
                decision_probability = float(class_probabilities[2])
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
                "track_total_observations": int(items[-1].get("track_total_observations", len(items))),
            }
        )
    return decisions


def evaluate_tristate_predictions(
    rows: Sequence[Mapping[str, Any]],
    probabilities: Sequence[Sequence[float]],
    *,
    min_observations_for_accept: int = 1,
    min_observations_for_reject: int,
) -> dict[str, Any]:
    decisions = simulate_tristate_track_decisions(
        rows,
        probabilities,
        min_observations_for_accept=min_observations_for_accept,
        min_observations_for_reject=min_observations_for_reject,
    )
    if not decisions:
        raise ValueError("No track decisions available for tri-state evaluation")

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
        "decision_mode": "tristate",
    }


def simulate_tristate_threshold_track_decisions(
    rows: Sequence[Mapping[str, Any]],
    probabilities: Sequence[Sequence[float]],
    *,
    accept_threshold: float,
    reject_threshold: float,
    min_observations_for_accept: int = 1,
    min_observations_for_reject: int,
    accept_streak_required: int = 1,
    reject_streak_required: int = 1,
) -> list[dict[str, Any]]:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError(f"Expected tri-state probability matrix with shape [N, 3], got {probs.shape}")

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row, prob in zip(rows, probs):
        key = (
            str(row.get("scene_id", "")),
            str(row.get("episode_id", "")),
            str(row.get("track_id", "")),
        )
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
        accept_streak = 0
        reject_streak = 0
        for item in items:
            accept_prob, defer_prob, reject_prob = [float(v) for v in item["class_probabilities"]]
            obs_count = int(item.get("prefix_observation_count", 0))
            accept_ready = (
                accept_prob >= accept_threshold
                and accept_prob >= defer_prob
                and accept_prob >= reject_prob
                and obs_count >= min_observations_for_accept
            )
            reject_ready = (
                reject_prob >= reject_threshold
                and reject_prob >= defer_prob
                and reject_prob > accept_prob
                and obs_count >= min_observations_for_reject
            )
            accept_streak = accept_streak + 1 if accept_ready else 0
            reject_streak = reject_streak + 1 if reject_ready else 0
            if accept_ready and accept_streak >= accept_streak_required:
                decision = "accept"
                decision_obs = obs_count
                decision_probability = accept_prob
                break
            if reject_ready and reject_streak >= reject_streak_required:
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
                "track_total_observations": int(items[-1].get("track_total_observations", len(items))),
            }
        )
    return decisions


def evaluate_tristate_thresholds(
    rows: Sequence[Mapping[str, Any]],
    probabilities: Sequence[Sequence[float]],
    *,
    accept_threshold: float,
    reject_threshold: float,
    min_observations_for_accept: int = 1,
    min_observations_for_reject: int,
    accept_streak_required: int = 1,
    reject_streak_required: int = 1,
) -> dict[str, Any]:
    decisions = simulate_tristate_threshold_track_decisions(
        rows,
        probabilities,
        accept_threshold=accept_threshold,
        reject_threshold=reject_threshold,
        min_observations_for_accept=min_observations_for_accept,
        min_observations_for_reject=min_observations_for_reject,
        accept_streak_required=accept_streak_required,
        reject_streak_required=reject_streak_required,
    )
    if not decisions:
        raise ValueError("No track decisions available for tri-state threshold evaluation")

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
        "reject_threshold": reject_threshold,
        "decision_mode": "tristate_threshold",
        "accept_streak_required": accept_streak_required,
        "reject_streak_required": reject_streak_required,
    }


def calibrate_tristate_thresholds(
    rows: Sequence[Mapping[str, Any]],
    probabilities: Sequence[Sequence[float]],
    *,
    min_observations_for_accept: int = 1,
    min_observations_for_reject: int,
    target_recall: float = 0.97,
    max_threshold_candidates: int = 128,
    max_false_admission_rate: float | None = None,
    max_false_reject_rate: float | None = None,
    allow_below_target_recall: bool = False,
    accept_streak_required: int = 1,
    reject_streak_required: int = 1,
) -> dict[str, Any]:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError(f"Expected tri-state probability matrix with shape [N, 3], got {probs.shape}")

    accept_candidates = _candidate_thresholds_desc(probs[:, 0], max_count=max_threshold_candidates)
    reject_candidates = _candidate_thresholds_desc(probs[:, 2], max_count=max_threshold_candidates)
    best_metrics: dict[str, Any] | None = None
    best_pair: tuple[float, float] | None = None

    for accept_threshold in accept_candidates:
        for reject_threshold in reject_candidates:
            metrics = evaluate_tristate_thresholds(
                rows,
                probs,
                accept_threshold=float(accept_threshold),
                reject_threshold=float(reject_threshold),
                min_observations_for_accept=min_observations_for_accept,
                min_observations_for_reject=min_observations_for_reject,
                accept_streak_required=accept_streak_required,
                reject_streak_required=reject_streak_required,
            )
            if metrics["recall"] < target_recall:
                continue
            if max_false_admission_rate is not None and metrics["false_admission_rate"] > max_false_admission_rate:
                continue
            if max_false_reject_rate is not None and metrics["false_reject_rate"] > max_false_reject_rate:
                continue
            if best_metrics is None or _metrics_better(metrics, best_metrics):
                best_metrics = metrics
                best_pair = (float(accept_threshold), float(reject_threshold))

    if best_metrics is None or best_pair is None:
        if max_false_admission_rate is not None or max_false_reject_rate is not None:
            return calibrate_tristate_thresholds(
                rows,
                probabilities,
                min_observations_for_accept=min_observations_for_accept,
                min_observations_for_reject=min_observations_for_reject,
                target_recall=target_recall,
                max_threshold_candidates=max_threshold_candidates,
                max_false_admission_rate=None,
                max_false_reject_rate=None,
                allow_below_target_recall=allow_below_target_recall,
                accept_streak_required=accept_streak_required,
                reject_streak_required=reject_streak_required,
            )
        if allow_below_target_recall:
            for accept_threshold in accept_candidates:
                for reject_threshold in reject_candidates:
                    metrics = evaluate_tristate_thresholds(
                        rows,
                        probs,
                        accept_threshold=float(accept_threshold),
                        reject_threshold=float(reject_threshold),
                        min_observations_for_accept=min_observations_for_accept,
                        min_observations_for_reject=min_observations_for_reject,
                        accept_streak_required=accept_streak_required,
                        reject_streak_required=reject_streak_required,
                    )
                    if best_metrics is None or _best_effort_metrics_better(metrics, best_metrics):
                        best_metrics = metrics
                        best_pair = (float(accept_threshold), float(reject_threshold))
        else:
            raise ValueError(f"Unable to satisfy tri-state target recall {target_recall:.3f} on validation split")

    if best_metrics is None or best_pair is None:
        raise ValueError("Unable to find tri-state threshold pair")
    accept_threshold, reject_threshold = best_pair
    return {
        "accept_threshold": accept_threshold,
        "reject_threshold": reject_threshold,
        "revoke_threshold": reject_threshold,
        "target_recall": target_recall,
        "target_recall_satisfied": float(best_metrics["recall"]) >= float(target_recall),
        "selected_metrics": best_metrics,
        "recall_at_97": None,
        "recall_at_99": None,
        "accept_streak_required": accept_streak_required,
        "reject_streak_required": reject_streak_required,
    }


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


def _best_effort_thresholds(
    rows: Sequence[Mapping[str, Any]],
    probs: np.ndarray,
    *,
    min_observations_for_accept: int,
    min_observations_for_reject: int,
    max_threshold_candidates: int,
) -> tuple[dict[str, Any], tuple[float, float]]:
    accept_candidates = _candidate_thresholds_desc(probs, max_count=max_threshold_candidates)
    reject_candidates = _candidate_thresholds_asc(probs, max_count=max_threshold_candidates)
    best_metrics: dict[str, Any] | None = None
    best_pair: tuple[float, float] | None = None
    for accept_threshold in accept_candidates:
        for reject_threshold in reject_candidates:
            if reject_threshold > accept_threshold:
                continue
            metrics = evaluate_thresholds(
                rows,
                probs,
                accept_threshold=float(accept_threshold),
                reject_threshold=float(reject_threshold),
                min_observations_for_accept=min_observations_for_accept,
                min_observations_for_reject=min_observations_for_reject,
            )
            if best_metrics is None or _best_effort_metrics_better(metrics, best_metrics):
                best_metrics = metrics
                best_pair = (float(accept_threshold), float(reject_threshold))
    if best_metrics is None or best_pair is None:
        raise ValueError("Unable to find any threshold pair for best-effort calibration")
    return best_metrics, best_pair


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


def _best_accept_only_metrics(
    rows: Sequence[Mapping[str, Any]],
    probabilities: np.ndarray,
    *,
    target_recall: float,
) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    for accept_threshold in _candidate_thresholds_desc(probabilities):
        metrics = evaluate_thresholds(
            rows,
            probabilities,
            accept_threshold=float(accept_threshold),
            reject_threshold=-1.0,
            min_observations_for_reject=10**9,
        )
        if metrics["recall"] < target_recall:
            continue
        if best is None or _metrics_better(metrics, best):
            best = metrics
    if best is None:
        raise ValueError(f"Unable to satisfy accept-only recall target {target_recall:.3f}")
    return best


def _candidate_thresholds_desc(probabilities: np.ndarray, *, max_count: int = 256) -> np.ndarray:
    values = np.unique(np.clip(probabilities, 0.0, 1.0))
    if values.size > max_count:
        quantiles = np.linspace(0.0, 1.0, num=max_count)
        values = np.unique(np.quantile(values, quantiles))
    return values[::-1]


def _candidate_thresholds_asc(probabilities: np.ndarray, *, max_count: int = 256) -> np.ndarray:
    values = np.unique(np.clip(probabilities, 0.0, 1.0))
    if values.size > max_count:
        quantiles = np.linspace(0.0, 1.0, num=max_count)
        values = np.unique(np.quantile(values, quantiles))
    values = np.concatenate([[-1.0], values])
    return np.unique(values)


def _stable_scene_bucket(scene: str) -> tuple[int, int]:
    checksum = sum(ord(ch) for ch in scene)
    return checksum % 97, checksum
