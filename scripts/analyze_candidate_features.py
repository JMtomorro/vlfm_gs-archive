#!/usr/bin/env python3
"""Lightweight candidate-feature separability analysis."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV or JSONL candidate file")
    parser.add_argument("--label-field", default="label")
    parser.add_argument("--scene-field", default="scene_id")
    parser.add_argument("--feature-fields", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_rows(path: Path) -> List[Dict[str, Any]]:
    if path.suffix != ".csv":
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    if path.suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported input type: {path}")


def as_binary_label(value: Any) -> int:
    if isinstance(value, str):
        if value.lower() in {"1", "true", "tp", "positive"}:
            return 1
        return 0
    return int(bool(value))


def numeric_values(rows: Sequence[Dict[str, Any]], key: str) -> List[tuple[float, int]]:
    out: List[tuple[float, int]] = []
    for row in rows:
        if key not in row or row[key] in (None, "", "null"):
            continue
        try:
            out.append((float(row[key]), as_binary_label(row["__label__"])))
        except Exception:
            continue
    return out


def rankdata(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return None
    ranks = rankdata(scores)
    sum_pos = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    return (sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)


def auprc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    pos = sum(labels)
    if pos == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for idx in order:
        if labels[idx] == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / pos
        area += precision * max(recall - prev_recall, 0.0)
        prev_recall = recall
    return area


def scene_disjoint_hash_split(rows: Sequence[Dict[str, Any]], scene_field: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train: List[Dict[str, Any]] = []
    val: List[Dict[str, Any]] = []
    for row in rows:
        scene = str(row.get(scene_field, ""))
        bucket = sum(ord(ch) for ch in scene) % 5
        if bucket == 0:
            val.append(row)
        else:
            train.append(row)
    return train, val


def zscore_fit(rows: Sequence[Dict[str, Any]], features: Sequence[str]) -> tuple[Dict[str, float], Dict[str, float]]:
    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for feat in features:
        values = [float(row[feat]) for row in rows if row.get(feat) not in (None, "", "null")]
        means[feat] = mean(values) if values else 0.0
        variance = mean([(value - means[feat]) ** 2 for value in values]) if values else 0.0
        stds[feat] = math.sqrt(variance) if variance > 1e-12 else 1.0
    return means, stds


def zscore_transform(rows: Sequence[Dict[str, Any]], features: Sequence[str], means: Dict[str, float], stds: Dict[str, float]) -> List[List[float]]:
    matrix: List[List[float]] = []
    for row in rows:
        matrix.append(
            [
                (float(row.get(feat, 0.0) or 0.0) - means[feat]) / stds[feat]
                for feat in features
            ]
        )
    return matrix


def fit_logreg_gd(x: Sequence[Sequence[float]], y: Sequence[int], steps: int = 400, lr: float = 0.1) -> List[float]:
    if not x:
        return []
    dim = len(x[0]) + 1
    weights = [0.0] * dim
    for _ in range(steps):
        grads = [0.0] * dim
        for row, label in zip(x, y):
            z = weights[0] + sum(w * v for w, v in zip(weights[1:], row))
            pred = 1.0 / (1.0 + math.exp(-max(min(z, 40.0), -40.0)))
            err = pred - label
            grads[0] += err
            for i, value in enumerate(row, start=1):
                grads[i] += err * value
        n = max(len(x), 1)
        for i in range(dim):
            weights[i] -= lr * grads[i] / n
    return weights


def predict_logreg(x: Sequence[Sequence[float]], weights: Sequence[float]) -> List[float]:
    if not weights:
        return []
    out: List[float] = []
    for row in x:
        z = weights[0] + sum(w * v for w, v in zip(weights[1:], row))
        out.append(1.0 / (1.0 + math.exp(-max(min(z, 40.0), -40.0))))
    return out


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.input).resolve())
    for row in rows:
        row["__label__"] = as_binary_label(row.get(args.label_field, 0))

    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    label_counter = Counter(row["__label__"] for row in rows)
    feature_report: Dict[str, Any] = {}
    for feature in args.feature_fields:
        pairs = numeric_values(rows, feature)
        scores = [score for score, _ in pairs]
        labels = [label for _, label in pairs]
        feature_report[feature] = {
            "count": len(pairs),
            "mean_tp": mean([score for score, label in pairs if label == 1]) if any(label == 1 for _, label in pairs) else None,
            "mean_fp": mean([score for score, label in pairs if label == 0]) if any(label == 0 for _, label in pairs) else None,
            "auroc": auroc(scores, labels),
            "auprc": auprc(scores, labels),
        }

    train_rows, val_rows = scene_disjoint_hash_split(rows, args.scene_field)
    means, stds = zscore_fit(train_rows, args.feature_fields)
    train_x = zscore_transform(train_rows, args.feature_fields, means, stds)
    val_x = zscore_transform(val_rows, args.feature_fields, means, stds)
    train_y = [row["__label__"] for row in train_rows]
    val_y = [row["__label__"] for row in val_rows]
    weights = fit_logreg_gd(train_x, train_y)
    val_scores = predict_logreg(val_x, weights)
    logreg_report = {
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "weights": dict(zip(["bias", *args.feature_fields], weights)),
        "val_auroc": auroc(val_scores, val_y),
        "val_auprc": auprc(val_scores, val_y),
    }

    summary = {
        "total_rows": len(rows),
        "label_counts": dict(label_counter),
        "feature_report": feature_report,
        "scene_disjoint_logreg": logreg_report,
    }
    (output_dir / "candidate_feature_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
