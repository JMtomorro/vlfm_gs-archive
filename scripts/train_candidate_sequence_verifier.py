#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlfm.candidate_admission.dataset_writer import load_jsonl, sha256_file
from vlfm.candidate_admission.feature_extractor import FEATURE_NAMES
from vlfm.candidate_admission.offline_eval import (
    apply_normalization,
    compute_normalization,
    evaluate_tristate_predictions,
    split_rows_by_scene,
)
from vlfm.candidate_admission.sequence_model import (
    CandidateSequenceGRU,
    SEQUENCE_FEATURE_NAMES,
    apply_sequence_normalization,
    build_prefix_sequence_tensors,
    compute_sequence_normalization,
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
    parser.add_argument("--min-observations-for-accept", type=int, default=1)
    parser.add_argument("--tristate-label-mode", choices=["oracle", "hybrid_final_reject"], default="oracle")
    parser.add_argument("--tristate-class-balance", choices=["none", "inverse_freq"], default="none")
    parser.add_argument("--tristate-class-weights", type=str, default="")
    parser.add_argument("--tristate-focal-gamma", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--mlp-hidden-dim", type=int, default=64)
    parser.add_argument("--aux-outcome-head", action="store_true", default=False)
    parser.add_argument("--aux-outcome-loss-weight", type=float, default=0.25)
    parser.add_argument("--aux-outcome-positive-weight", type=float, default=2.0)
    return parser.parse_args()


def build_tristate_targets(rows: List[Dict[str, Any]], *, label_mode: str) -> tuple[np.ndarray, np.ndarray]:
    targets_list: list[int] = []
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
    return np.asarray(targets_list, dtype=np.int64), np.ones((len(rows),), dtype=np.float32)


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


def build_aux_outcome_targets(rows: List[Dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            1.0 if str(row.get("label", "")) == "negative" and str(row.get("outcome_label", "")) == "negative" else 0.0
            for row in rows
        ],
        dtype=np.float32,
    )


def main() -> None:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"torch is required to train sequence verifier: {exc}") from exc

    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset_path = Path(args.dataset_jsonl).resolve()
    output_ckpt = Path(args.output_ckpt).resolve()
    output_report = Path(args.output_report).resolve()
    output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    output_report.parent.mkdir(parents=True, exist_ok=True)

    rows = [row for row in load_jsonl(dataset_path) if str(row.get("label")) in {"positive", "negative"}]
    train_rows, val_rows, train_scenes, val_scenes = split_rows_by_scene(rows)
    summary_train, sequence_train, lengths_train = build_prefix_sequence_tensors(
        train_rows,
        summary_feature_names=FEATURE_NAMES,
        sequence_feature_names=SEQUENCE_FEATURE_NAMES,
    )
    summary_val, sequence_val, lengths_val = build_prefix_sequence_tensors(
        val_rows,
        summary_feature_names=FEATURE_NAMES,
        sequence_feature_names=SEQUENCE_FEATURE_NAMES,
    )
    y_train_targets, y_train_weights = build_tristate_targets(train_rows, label_mode=args.tristate_label_mode)
    y_val_targets, y_val_weights = build_tristate_targets(val_rows, label_mode=args.tristate_label_mode)
    aux_train_targets = build_aux_outcome_targets(train_rows)
    aux_val_targets = build_aux_outcome_targets(val_rows)

    summary_mean, summary_std = compute_normalization(summary_train)
    sequence_mean, sequence_std = compute_sequence_normalization(sequence_train, lengths_train)
    summary_train_norm = apply_normalization(summary_train, summary_mean, summary_std)
    summary_val_norm = apply_normalization(summary_val, summary_mean, summary_std)
    sequence_train_norm = apply_sequence_normalization(sequence_train, sequence_mean, sequence_std)
    sequence_val_norm = apply_sequence_normalization(sequence_val, sequence_mean, sequence_std)

    train_dataset = TensorDataset(
        torch.tensor(sequence_train_norm, dtype=torch.float32),
        torch.tensor(lengths_train, dtype=torch.long),
        torch.tensor(summary_train_norm, dtype=torch.float32),
        torch.tensor(y_train_targets, dtype=torch.long),
        torch.tensor(y_train_weights.astype(np.float32), dtype=torch.float32),
        torch.tensor(aux_train_targets, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    model = CandidateSequenceGRU(
        sequence_input_dim=len(SEQUENCE_FEATURE_NAMES),
        summary_input_dim=len(FEATURE_NAMES),
        hidden_dim=args.hidden_dim,
        mlp_hidden_dim=args.mlp_hidden_dim,
        output_dim=3,
        auxiliary_outcome_head=args.aux_outcome_head,
    )
    explicit_weights = parse_tristate_class_weights(args.tristate_class_weights)
    class_weights = None
    if explicit_weights is not None:
        class_weights = torch.tensor(explicit_weights, dtype=torch.float32)
    elif args.tristate_class_balance == "inverse_freq":
        class_weights = torch.tensor(build_tristate_class_weights(y_train_targets), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(reduction="none", weight=class_weights)
    aux_criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_state = None
    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        total = 0
        for batch_sequence, batch_lengths, batch_summary, batch_y, batch_w, batch_aux in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch_sequence, batch_lengths, batch_summary)
            if args.aux_outcome_head:
                logits, aux_logits = outputs
            else:
                logits = outputs
                aux_logits = None
            base_loss = criterion(logits, batch_y)
            if args.tristate_focal_gamma > 0:
                probs = torch.softmax(logits, dim=-1)
                true_probs = probs.gather(1, batch_y.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
                base_loss = base_loss * torch.pow(1.0 - true_probs, float(args.tristate_focal_gamma))
            loss = (base_loss * batch_w).sum() / torch.clamp(batch_w.sum(), min=1e-6)
            if aux_logits is not None:
                # Hard negative auxiliary target: negative + final outcome negative.
                batch_aux = batch_aux.to(aux_logits.device)
                aux_weights = torch.where(
                    batch_aux >= 0.5,
                    torch.full_like(batch_aux, float(args.aux_outcome_positive_weight)),
                    torch.ones_like(batch_aux),
                )
                aux_loss = aux_criterion(aux_logits, batch_aux)
                aux_loss = (aux_loss * aux_weights).sum() / torch.clamp(aux_weights.sum(), min=1e-6)
                loss = loss + float(args.aux_outcome_loss_weight) * aux_loss
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * int(batch_sequence.shape[0])
            total += int(batch_sequence.shape[0])

        model.eval()
        with torch.no_grad():
            val_outputs = model(
                torch.tensor(sequence_val_norm, dtype=torch.float32),
                torch.tensor(lengths_val, dtype=torch.long),
                torch.tensor(summary_val_norm, dtype=torch.float32),
            )
            if args.aux_outcome_head:
                val_logits, val_aux_logits = val_outputs
            else:
                val_logits = val_outputs
                val_aux_logits = None
            val_targets = torch.tensor(y_val_targets, dtype=torch.long)
            val_weights = torch.tensor(y_val_weights.astype(np.float32), dtype=torch.float32)
            val_base_loss = criterion(val_logits, val_targets)
            if args.tristate_focal_gamma > 0:
                val_probs_for_loss = torch.softmax(val_logits, dim=-1)
                val_true_probs = val_probs_for_loss.gather(1, val_targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
                val_base_loss = val_base_loss * torch.pow(1.0 - val_true_probs, float(args.tristate_focal_gamma))
            val_loss = float(((val_base_loss * val_weights).sum() / torch.clamp(val_weights.sum(), min=1e-6)).item())
            if val_aux_logits is not None:
                val_aux_targets_tensor = torch.tensor(aux_val_targets, dtype=torch.float32)
                val_aux_weights = torch.where(
                    val_aux_targets_tensor >= 0.5,
                    torch.full_like(val_aux_targets_tensor, float(args.aux_outcome_positive_weight)),
                    torch.ones_like(val_aux_targets_tensor),
                )
                val_aux_loss = aux_criterion(val_aux_logits, val_aux_targets_tensor)
                val_loss += float(
                    args.aux_outcome_loss_weight
                    * ((val_aux_loss * val_aux_weights).sum() / torch.clamp(val_aux_weights.sum(), min=1e-6)).item()
                )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": train_loss / max(total, 1),
                "val_loss": val_loss,
            }
        )
        progress_path = Path(args.output_report).parent / "train.progress"
        progress_path.write_text(
            f"{epoch + 1}\t{args.epochs}\t{val_loss:.6f}\t{train_loss / max(total, 1):.6f}\n",
            encoding="utf-8",
        )
        print(
            f"[epoch] {epoch + 1}/{args.epochs} train_loss={train_loss / max(total, 1):.4f} val_loss={val_loss:.4f}",
            flush=True,
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_outputs = model(
            torch.tensor(sequence_val_norm, dtype=torch.float32),
            torch.tensor(lengths_val, dtype=torch.long),
            torch.tensor(summary_val_norm, dtype=torch.float32),
        )
        val_logits = val_outputs[0] if args.aux_outcome_head else val_outputs
        val_probs = np.asarray(
            torch.softmax(
                val_logits,
                dim=-1,
            )
            .detach()
            .cpu()
            .tolist(),
            dtype=np.float32,
        )
    selected_metrics = evaluate_tristate_predictions(
        val_rows,
        val_probs,
        min_observations_for_accept=args.min_observations_for_accept,
        min_observations_for_reject=2,
    )

    payload = {
        "model_type": "candidate_sequence_gru_aux" if args.aux_outcome_head else "candidate_sequence_gru",
        "state_dict": best_state,
        "task_type": "tristate",
        "output_dim": 3,
        "summary_feature_names": list(FEATURE_NAMES),
        "sequence_feature_names": list(SEQUENCE_FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "summary_mean": summary_mean.tolist(),
        "summary_std": summary_std.tolist(),
        "sequence_mean": sequence_mean.tolist(),
        "sequence_std": sequence_std.tolist(),
        "accept_threshold": 0.5,
        "reject_threshold": 0.5,
        "revoke_threshold": 0.5,
        "train_scenes": train_scenes,
        "val_scenes": val_scenes,
        "min_observations_for_accept": args.min_observations_for_accept,
        "hidden_dim": args.hidden_dim,
        "mlp_hidden_dim": args.mlp_hidden_dim,
        "tristate_focal_gamma": float(args.tristate_focal_gamma),
        "auxiliary_outcome_head": bool(args.aux_outcome_head),
        "aux_outcome_loss_weight": float(args.aux_outcome_loss_weight),
        "aux_outcome_positive_weight": float(args.aux_outcome_positive_weight),
    }
    torch.save(payload, output_ckpt)

    report = {
        "dataset_jsonl": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "num_rows": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "task_type": "tristate",
        "model_type": payload["model_type"],
        "tristate_label_mode": args.tristate_label_mode,
        "tristate_class_balance": args.tristate_class_balance,
        "tristate_class_weights": args.tristate_class_weights,
        "summary_feature_names": list(FEATURE_NAMES),
        "sequence_feature_names": list(SEQUENCE_FEATURE_NAMES),
        "summary_mean": summary_mean.tolist(),
        "summary_std": summary_std.tolist(),
        "sequence_mean": sequence_mean.tolist(),
        "sequence_std": sequence_std.tolist(),
        "train_scenes": train_scenes,
        "val_scenes": val_scenes,
        "hidden_dim": args.hidden_dim,
        "mlp_hidden_dim": args.mlp_hidden_dim,
        "tristate_focal_gamma": float(args.tristate_focal_gamma),
        "auxiliary_outcome_head": bool(args.aux_outcome_head),
        "aux_outcome_loss_weight": float(args.aux_outcome_loss_weight),
        "aux_outcome_positive_weight": float(args.aux_outcome_positive_weight),
        "thresholds": {
            "accept_threshold": 0.5,
            "reject_threshold": 0.5,
            "revoke_threshold": 0.5,
            "selected_metrics": selected_metrics,
        },
        "min_observations_for_accept": args.min_observations_for_accept,
        "history": history,
        "val_probability_summary": {
            "accept_mean": float(val_probs[:, 0].mean()),
            "defer_mean": float(val_probs[:, 1].mean()),
            "reject_mean": float(val_probs[:, 2].mean()),
        },
        "checkpoint_path": str(output_ckpt),
    }
    output_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
