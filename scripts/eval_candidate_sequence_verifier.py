#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlfm.candidate_admission.dataset_writer import load_jsonl, sha256_file
from vlfm.candidate_admission.offline_eval import (
    evaluate_tristate_predictions,
    evaluate_tristate_thresholds,
    calibrate_tristate_thresholds,
)
from vlfm.candidate_admission.sequence_model import (
    CandidateSequenceGRU,
    apply_sequence_normalization,
    build_prefix_sequence_tensors,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--split", choices=["all", "train", "val"], default="val")
    parser.add_argument("--min-observations-for-accept", type=int, default=None)
    parser.add_argument("--min-observations-for-reject", type=int, default=2)
    parser.add_argument("--accept-streak-required", type=int, default=1)
    parser.add_argument("--reject-streak-required", type=int, default=1)
    parser.add_argument("--tristate-accept-threshold", type=float, default=None)
    parser.add_argument("--tristate-reject-threshold", type=float, default=None)
    parser.add_argument("--calibrate-tristate-thresholds", action="store_true", default=False)
    parser.add_argument("--target-recall", type=float, default=0.97)
    parser.add_argument("--allow-below-target-recall", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        raise SystemExit(f"torch is required to eval sequence verifier: {exc}") from exc

    args = parse_args()
    dataset_path = Path(args.dataset_jsonl).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    output_path = Path(args.output_json).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = torch.load(ckpt_path, map_location="cpu")
    if str(payload.get("model_type")) not in {"candidate_sequence_gru", "candidate_sequence_gru_aux"}:
        raise ValueError(f"Unsupported checkpoint model_type: {payload.get('model_type')}")
    rows = [row for row in load_jsonl(dataset_path) if str(row.get("label")) in {"positive", "negative"}]
    train_scenes = set(payload.get("train_scenes") or [])
    val_scenes = set(payload.get("val_scenes") or [])
    if args.split == "train":
        rows = [row for row in rows if str(row.get("scene_id", "")) in train_scenes]
    elif args.split == "val":
        rows = [row for row in rows if str(row.get("scene_id", "")) in val_scenes]

    summary_feature_names = list(payload["summary_feature_names"])
    sequence_feature_names = list(payload["sequence_feature_names"])
    summary_x, sequence_x, sequence_lengths = build_prefix_sequence_tensors(
        rows,
        summary_feature_names=summary_feature_names,
        sequence_feature_names=sequence_feature_names,
    )
    summary_mean = np.asarray(payload["summary_mean"], dtype=np.float32)
    summary_std = np.asarray(payload["summary_std"], dtype=np.float32)
    sequence_mean = np.asarray(payload["sequence_mean"], dtype=np.float32)
    sequence_std = np.asarray(payload["sequence_std"], dtype=np.float32)
    summary_norm = ((summary_x - summary_mean) / summary_std).astype(np.float32)
    sequence_norm = apply_sequence_normalization(sequence_x, sequence_mean, sequence_std)

    model = CandidateSequenceGRU(
        sequence_input_dim=len(sequence_feature_names),
        summary_input_dim=len(summary_feature_names),
        hidden_dim=int(payload.get("hidden_dim", 64)),
        mlp_hidden_dim=int(payload.get("mlp_hidden_dim", 64)),
        output_dim=3,
        auxiliary_outcome_head=bool(payload.get("auxiliary_outcome_head", False)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    with torch.no_grad():
        outputs = model(
            torch.tensor(sequence_norm, dtype=torch.float32),
            torch.tensor(sequence_lengths, dtype=torch.long),
            torch.tensor(summary_norm, dtype=torch.float32),
        )
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        probs = np.asarray(
            torch.softmax(
                logits,
                dim=-1,
            )
            .detach()
            .cpu()
            .tolist(),
            dtype=np.float32,
        )

    min_observations_for_accept = int(
        payload.get("min_observations_for_accept", 1)
        if args.min_observations_for_accept is None
        else args.min_observations_for_accept
    )
    if args.calibrate_tristate_thresholds:
        threshold_report = calibrate_tristate_thresholds(
            rows,
            probs,
            min_observations_for_accept=min_observations_for_accept,
            min_observations_for_reject=args.min_observations_for_reject,
            target_recall=args.target_recall,
            allow_below_target_recall=args.allow_below_target_recall,
            accept_streak_required=args.accept_streak_required,
            reject_streak_required=args.reject_streak_required,
        )
        selected = threshold_report["selected_metrics"]
        report_thresholds = {
            "accept_threshold": float(threshold_report["accept_threshold"]),
            "reject_threshold": float(threshold_report["reject_threshold"]),
            "revoke_threshold": float(threshold_report["revoke_threshold"]),
            "min_observations_for_accept": min_observations_for_accept,
            "accept_streak_required": args.accept_streak_required,
            "reject_streak_required": args.reject_streak_required,
        }
    elif args.tristate_accept_threshold is not None or args.tristate_reject_threshold is not None:
        accept_threshold = float(
            payload.get("accept_threshold", 0.5)
            if args.tristate_accept_threshold is None
            else args.tristate_accept_threshold
        )
        reject_threshold = float(
            payload.get("reject_threshold", 0.5)
            if args.tristate_reject_threshold is None
            else args.tristate_reject_threshold
        )
        selected = evaluate_tristate_thresholds(
            rows,
            probs,
            accept_threshold=accept_threshold,
            reject_threshold=reject_threshold,
            min_observations_for_accept=min_observations_for_accept,
            min_observations_for_reject=args.min_observations_for_reject,
            accept_streak_required=args.accept_streak_required,
            reject_streak_required=args.reject_streak_required,
        )
        report_thresholds = {
            "accept_threshold": accept_threshold,
            "reject_threshold": reject_threshold,
            "revoke_threshold": reject_threshold,
            "min_observations_for_accept": min_observations_for_accept,
            "accept_streak_required": args.accept_streak_required,
            "reject_streak_required": args.reject_streak_required,
        }
    else:
        selected = evaluate_tristate_predictions(
            rows,
            probs,
            min_observations_for_accept=min_observations_for_accept,
            min_observations_for_reject=args.min_observations_for_reject,
        )
        report_thresholds = {
            "accept_threshold": float(payload.get("accept_threshold", 0.5)),
            "reject_threshold": float(payload.get("reject_threshold", 0.5)),
            "revoke_threshold": float(payload.get("revoke_threshold", 0.5)),
            "min_observations_for_accept": min_observations_for_accept,
            "accept_streak_required": 1,
            "reject_streak_required": 1,
        }

    report = {
        "dataset_jsonl": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "checkpoint": str(ckpt_path),
        "task_type": "tristate",
        "model_type": str(payload.get("model_type")),
        "split": args.split,
        "num_rows": len(rows),
        "num_scenes": len({str(row.get("scene_id", "")) for row in rows}),
        "thresholds": report_thresholds,
        "selected_metrics": selected,
        "recall_at_97": None,
        "recall_at_99": None,
    }
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
