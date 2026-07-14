#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlfm.candidate_admission.dataset_writer import load_jsonl, sha256_file
from vlfm.candidate_admission.feature_extractor import FEATURE_NAMES, build_temporal_feature_names
from vlfm.candidate_admission.offline_eval import (
    apply_normalization,
    calibrate_thresholds,
    compute_normalization,
    evaluate_tristate_predictions,
    extract_matrix,
    labels_from_rows,
    split_rows_by_scene,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--output-ckpt", required=True)
    parser.add_argument("--output-report", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--target-recall", type=float, default=0.97)
    parser.add_argument("--min-observations-for-accept", type=int, default=1)
    parser.add_argument("--max-false-admission-rate", type=float, default=None)
    parser.add_argument("--max-false-reject-rate", type=float, default=0.02)
    parser.add_argument("--require-reject-threshold", action="store_true", default=False)
    parser.add_argument("--allow-below-target-recall", action="store_true", default=False)
    parser.add_argument("--recoverable-negative-target", type=float, default=0.35)
    parser.add_argument("--recoverable-negative-weight", type=float, default=0.35)
    parser.add_argument("--poisoning-negative-weight", type=float, default=2.0)
    parser.add_argument("--target-mode", choices=["binary", "tristate"], default="binary")
    parser.add_argument("--tristate-label-mode", choices=["oracle", "hybrid_final_reject"], default="oracle")
    parser.add_argument("--tristate-class-balance", choices=["none", "inverse_freq"], default="none")
    parser.add_argument("--tristate-class-weights", type=str, default="")
    parser.add_argument("--tristate-first-defer-weight", type=float, default=1.0)
    parser.add_argument("--tristate-reject-sample-weight", type=float, default=1.0)
    parser.add_argument("--tristate-focal-gamma", type=float, default=0.0)
    parser.add_argument("--temporal-window-size", type=int, default=0)
    return parser.parse_args()


def build_training_supervision(
    rows: List[Dict[str, Any]],
    *,
    recoverable_negative_target: float,
    recoverable_negative_weight: float,
    poisoning_negative_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    targets = np.zeros((len(rows),), dtype=np.float32)
    weights = np.ones((len(rows),), dtype=np.float32)
    for idx, row in enumerate(rows):
        label = str(row.get("label", ""))
        outcome_label = str(row.get("outcome_label", ""))
        if label == "positive":
            targets[idx] = 1.0
            weights[idx] = 1.0
            continue
        if outcome_label == "recoverable_negative":
            targets[idx] = float(recoverable_negative_target)
            weights[idx] = float(recoverable_negative_weight)
            continue
        targets[idx] = 0.0
        weights[idx] = float(poisoning_negative_weight if outcome_label == "poisoning_negative" else 1.0)
    return targets, weights


def build_tristate_targets(
    rows: List[Dict[str, Any]],
    *,
    label_mode: str,
    first_defer_weight: float = 1.0,
    reject_sample_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    targets_list: list[int] = []
    weights_list: list[float] = []
    for row in rows:
        if label_mode == "oracle":
            target_idx = int(row.get("oracle_prefix_label_index", 1))
        elif label_mode == "hybrid_final_reject":
            label = str(row.get("label", ""))
            outcome_label = str(row.get("outcome_label", ""))
            oracle_label = str(row.get("oracle_prefix_label", "defer"))
            is_final_prefix = bool(row.get("is_final_prefix", False))
            if label == "positive":
                target_idx = {"accept": 0, "defer": 1, "reject": 2}.get(oracle_label, 1)
            elif outcome_label == "recoverable_negative":
                target_idx = 1
            elif oracle_label == "accept":
                target_idx = 0
            elif is_final_prefix:
                target_idx = 2
            else:
                target_idx = 1
        else:
            raise ValueError(f"Unknown tristate label mode: {label_mode}")
        targets_list.append(target_idx)
        weight = 1.0
        prefix_count = int(row.get("prefix_observation_count", row.get("observation_count", 0)) or 0)
        if target_idx == 1 and prefix_count <= 1:
            weight *= float(first_defer_weight)
        if target_idx == 2:
            weight *= float(reject_sample_weight)
        weights_list.append(weight)
    targets = np.asarray(targets_list, dtype=np.int64)
    weights = np.asarray(weights_list, dtype=np.float32)
    return targets, weights


def build_tristate_class_weights(targets: np.ndarray) -> np.ndarray:
    counts = np.bincount(targets, minlength=3).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(counts) * counts)
    return weights.astype(np.float32)


def parse_tristate_class_weights(raw: str) -> np.ndarray | None:
    text = str(raw or "").strip()
    if not text:
        return None
    parts = [float(part.strip()) for part in text.split(",") if part.strip()]
    if len(parts) != 3:
        raise ValueError(f"--tristate-class-weights expects 3 comma-separated floats, got: {raw}")
    arr = np.asarray(parts, dtype=np.float32)
    if np.any(arr <= 0):
        raise ValueError(f"--tristate-class-weights must be positive, got: {raw}")
    return arr


def main() -> None:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as exc:  # pragma: no cover - exercised in docker runtime
        raise SystemExit(f"torch is required to train candidate verifier: {exc}") from exc

    def _to_tensor(arr: np.ndarray, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        np_dtype = np.float32 if dtype == torch.float32 else None
        return torch.tensor(np.asarray(arr, dtype=np_dtype), dtype=dtype)

    from vlfm.candidate_admission.verifiers.learned import CandidateMLP

    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset_path = Path(args.dataset_jsonl).resolve()
    output_ckpt = Path(args.output_ckpt).resolve()
    output_report = Path(args.output_report).resolve()
    output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    output_report.parent.mkdir(parents=True, exist_ok=True)

    rows = [
        row
        for row in load_jsonl(dataset_path)
        if str(row.get("label")) in {"positive", "negative"}
    ]
    feature_names = list(FEATURE_NAMES)
    if args.temporal_window_size > 0:
        feature_names.extend(build_temporal_feature_names(args.temporal_window_size))
    train_rows, val_rows, train_scenes, val_scenes = split_rows_by_scene(rows)
    x_train = extract_matrix(train_rows, feature_names)
    x_val = extract_matrix(val_rows, feature_names)
    y_train = labels_from_rows(train_rows)
    y_val = labels_from_rows(val_rows)
    if args.target_mode == "binary":
        y_train_targets, y_train_weights = build_training_supervision(
            train_rows,
            recoverable_negative_target=args.recoverable_negative_target,
            recoverable_negative_weight=args.recoverable_negative_weight,
            poisoning_negative_weight=args.poisoning_negative_weight,
        )
        y_val_targets, y_val_weights = build_training_supervision(
            val_rows,
            recoverable_negative_target=args.recoverable_negative_target,
            recoverable_negative_weight=args.recoverable_negative_weight,
            poisoning_negative_weight=args.poisoning_negative_weight,
        )
    else:
        y_train_targets, y_train_weights = build_tristate_targets(
            train_rows,
            label_mode=args.tristate_label_mode,
            first_defer_weight=args.tristate_first_defer_weight,
            reject_sample_weight=args.tristate_reject_sample_weight,
        )
        y_val_targets, y_val_weights = build_tristate_targets(
            val_rows,
            label_mode=args.tristate_label_mode,
            first_defer_weight=args.tristate_first_defer_weight,
            reject_sample_weight=args.tristate_reject_sample_weight,
        )
    mean, std = compute_normalization(x_train)
    x_train_norm = apply_normalization(x_train, mean, std)
    x_val_norm = apply_normalization(x_val, mean, std)

    target_tensor_dtype = torch.float32 if args.target_mode == "binary" else torch.long
    train_dataset = TensorDataset(_to_tensor(x_train_norm), _to_tensor(y_train_targets, dtype=target_tensor_dtype), _to_tensor(y_train_weights.astype(np.float32)))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    output_dim = 3 if args.target_mode == "tristate" else 1
    model = CandidateMLP(len(feature_names), output_dim=output_dim)
    pos_count = max(int(y_train.sum()), 1)
    neg_count = max(int(len(y_train) - y_train.sum()), 1)
    positive_multiplier = float(neg_count / pos_count)
    tristate_class_weights = None
    if args.target_mode == "tristate":
        explicit_tristate_weights = parse_tristate_class_weights(args.tristate_class_weights)
        if explicit_tristate_weights is not None:
            tristate_class_weights = _to_tensor(explicit_tristate_weights)
        elif args.tristate_class_balance == "inverse_freq":
            tristate_class_weights = _to_tensor(build_tristate_class_weights(y_train_targets))
    criterion = (
        nn.CrossEntropyLoss(reduction="none", weight=tristate_class_weights)
        if args.target_mode == "tristate"
        else nn.BCEWithLogitsLoss(reduction="none")
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_state = None
    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        total = 0
        for batch_x, batch_y, batch_w in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            if args.target_mode == "tristate":
                base_loss = criterion(logits, batch_y)
                if args.tristate_focal_gamma > 0:
                    probs = torch.softmax(logits, dim=-1)
                    true_probs = probs.gather(1, batch_y.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
                    base_loss = base_loss * torch.pow(1.0 - true_probs, float(args.tristate_focal_gamma))
                loss = (base_loss * batch_w).sum() / torch.clamp(batch_w.sum(), min=1e-6)
            else:
                base_loss = criterion(logits, batch_y)
                class_weights = torch.where(batch_y >= 0.5, torch.full_like(batch_y, positive_multiplier), torch.ones_like(batch_y))
                loss = (base_loss * batch_w * class_weights).sum() / torch.clamp((batch_w * class_weights).sum(), min=1e-6)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * int(batch_x.shape[0])
            total += int(batch_x.shape[0])

        model.eval()
        with torch.no_grad():
            val_logits = model(_to_tensor(x_val_norm))
            val_weights = _to_tensor(y_val_weights.astype(np.float32))
            if args.target_mode == "tristate":
                val_targets = _to_tensor(y_val_targets, dtype=torch.long)
                val_base_loss = criterion(val_logits, val_targets)
                if args.tristate_focal_gamma > 0:
                    val_probs_for_loss = torch.softmax(val_logits, dim=-1)
                    val_true_probs = val_probs_for_loss.gather(1, val_targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
                    val_base_loss = val_base_loss * torch.pow(1.0 - val_true_probs, float(args.tristate_focal_gamma))
                val_loss = float(((val_base_loss * val_weights).sum() / torch.clamp(val_weights.sum(), min=1e-6)).item())
            else:
                val_targets = _to_tensor(y_val_targets.astype(np.float32))
                val_base_loss = criterion(val_logits, val_targets)
                val_class_weights = torch.where(val_targets >= 0.5, torch.full_like(val_targets, positive_multiplier), torch.ones_like(val_targets))
                val_loss = float(((val_base_loss * val_weights * val_class_weights).sum() / torch.clamp((val_weights * val_class_weights).sum(), min=1e-6)).item())
        epoch_record = {
            "epoch": float(epoch),
            "train_loss": train_loss / max(total, 1),
            "val_loss": val_loss,
        }
        history.append(epoch_record)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        if args.target_mode == "tristate":
            val_probs = np.asarray(torch.softmax(model(_to_tensor(x_val_norm)), dim=-1).detach().cpu().tolist(), dtype=np.float32)
            train_probs = np.asarray(torch.softmax(model(_to_tensor(x_train_norm)), dim=-1).detach().cpu().tolist(), dtype=np.float32)
        else:
            val_probs = np.asarray(torch.sigmoid(model(_to_tensor(x_val_norm))).detach().cpu().tolist(), dtype=np.float32)
            train_probs = np.asarray(torch.sigmoid(model(_to_tensor(x_train_norm))).detach().cpu().tolist(), dtype=np.float32)

    if args.target_mode == "tristate":
        selected_metrics = evaluate_tristate_predictions(
            val_rows,
            val_probs,
            min_observations_for_accept=args.min_observations_for_accept,
            min_observations_for_reject=2,
        )
        thresholds = {
            "accept_threshold": 0.5,
            "reject_threshold": 0.5,
            "revoke_threshold": 0.5,
            "target_recall": args.target_recall,
            "target_recall_satisfied": float(selected_metrics["recall"]) >= float(args.target_recall),
            "selected_metrics": selected_metrics,
            "recall_at_97": None,
            "recall_at_99": None,
        }
    else:
        thresholds = calibrate_thresholds(
            val_rows,
            val_probs,
            min_observations_for_accept=args.min_observations_for_accept,
            min_observations_for_reject=2,
            target_recall=args.target_recall,
            max_false_admission_rate=args.max_false_admission_rate,
            max_false_reject_rate=args.max_false_reject_rate,
            require_reject_threshold=args.require_reject_threshold,
            allow_below_target_recall=args.allow_below_target_recall,
        )
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    payload = {
        "state_dict": best_state,
        "task_type": args.target_mode,
        "output_dim": output_dim,
        "feature_names": feature_names,
        "temporal_window_size": args.temporal_window_size,
        "tristate_label_mode": args.tristate_label_mode,
        "tristate_class_balance": args.tristate_class_balance,
        "tristate_class_weights": args.tristate_class_weights,
        "tristate_first_defer_weight": args.tristate_first_defer_weight,
        "tristate_reject_sample_weight": args.tristate_reject_sample_weight,
        "tristate_focal_gamma": args.tristate_focal_gamma,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "accept_threshold": thresholds["accept_threshold"],
        "reject_threshold": thresholds["reject_threshold"],
        "revoke_threshold": thresholds["revoke_threshold"],
        "min_observations_for_accept": args.min_observations_for_accept,
        "allow_below_target_recall": args.allow_below_target_recall,
        "recoverable_negative_target": args.recoverable_negative_target,
        "recoverable_negative_weight": args.recoverable_negative_weight,
        "poisoning_negative_weight": args.poisoning_negative_weight,
        "training_commit": git_commit,
        "dataset_sha256": sha256_file(dataset_path),
        "train_scenes": train_scenes,
        "val_scenes": val_scenes,
    }
    torch.save(payload, output_ckpt)

    report = {
        "dataset_jsonl": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "num_rows": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "target_mode": args.target_mode,
        "temporal_window_size": args.temporal_window_size,
        "tristate_label_mode": args.tristate_label_mode,
        "tristate_class_balance": args.tristate_class_balance,
        "tristate_class_weights": args.tristate_class_weights,
        "tristate_first_defer_weight": args.tristate_first_defer_weight,
        "tristate_reject_sample_weight": args.tristate_reject_sample_weight,
        "tristate_focal_gamma": args.tristate_focal_gamma,
        "train_scenes": train_scenes,
        "val_scenes": val_scenes,
        "feature_names": feature_names,
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
        "thresholds": thresholds,
        "min_observations_for_accept": args.min_observations_for_accept,
        "allow_below_target_recall": args.allow_below_target_recall,
        "recoverable_negative_target": args.recoverable_negative_target,
        "recoverable_negative_weight": args.recoverable_negative_weight,
        "poisoning_negative_weight": args.poisoning_negative_weight,
        "history": history,
        "train_probability_summary": (
            {
                "accept_mean": float(np.mean(train_probs[:, 0])),
                "defer_mean": float(np.mean(train_probs[:, 1])),
                "reject_mean": float(np.mean(train_probs[:, 2])),
            }
            if args.target_mode == "tristate"
            else {
                "mean": float(np.mean(train_probs)),
                "std": float(np.std(train_probs)),
            }
        ),
        "val_probability_summary": (
            {
                "accept_mean": float(np.mean(val_probs[:, 0])),
                "defer_mean": float(np.mean(val_probs[:, 1])),
                "reject_mean": float(np.mean(val_probs[:, 2])),
            }
            if args.target_mode == "tristate"
            else {
                "mean": float(np.mean(val_probs)),
                "std": float(np.std(val_probs)),
            }
        ),
        "checkpoint_path": str(output_ckpt),
    }
    output_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
