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
    apply_normalization,
    best_accept_only_metrics,
    calibrate_tristate_thresholds,
    evaluate_thresholds,
    evaluate_tristate_predictions,
    evaluate_tristate_thresholds,
    extract_matrix,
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
    except Exception as exc:  # pragma: no cover - exercised in docker runtime
        raise SystemExit(f"torch is required to eval candidate verifier: {exc}") from exc

    from vlfm.candidate_admission.verifiers.learned import CandidateMLP

    args = parse_args()
    dataset_path = Path(args.dataset_jsonl).resolve()
    ckpt_path = Path(args.checkpoint).resolve()
    output_path = Path(args.output_json).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = torch.load(ckpt_path, map_location="cpu")
    task_type = str(payload.get("task_type") or ("tristate" if int(payload.get("output_dim", 1)) == 3 else "binary"))
    feature_names = list(payload.get("feature_names") or [])
    if not feature_names:
        raise ValueError("Checkpoint feature_names missing or empty")
    rows = [
        row
        for row in load_jsonl(dataset_path)
        if str(row.get("label")) in {"positive", "negative"}
    ]
    train_scenes = set(payload.get("train_scenes") or [])
    val_scenes = set(payload.get("val_scenes") or [])
    if args.split == "train":
        rows = [row for row in rows if str(row.get("scene_id", "")) in train_scenes]
    elif args.split == "val":
        rows = [row for row in rows if str(row.get("scene_id", "")) in val_scenes]

    output_dim = 3 if task_type == "tristate" else int(payload.get("output_dim", 1) or 1)
    model = CandidateMLP(len(feature_names), output_dim=output_dim)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    mean = np.asarray(payload["mean"], dtype=np.float32)
    std = np.asarray(payload["std"], dtype=np.float32)
    x = apply_normalization(extract_matrix(rows, feature_names), mean, std)
    with torch.no_grad():
        outputs = model(torch.tensor(np.asarray(x, dtype=np.float32)))
        if task_type == "tristate":
            probs = np.asarray(torch.softmax(outputs, dim=-1).detach().cpu().tolist(), dtype=np.float32)
        else:
            probs = np.asarray(torch.sigmoid(outputs).detach().cpu().tolist(), dtype=np.float32)

    min_observations_for_accept = int(
        payload.get("min_observations_for_accept", 1)
        if args.min_observations_for_accept is None
        else args.min_observations_for_accept
    )
    if task_type == "tristate":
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
                "accept_threshold": float(payload["accept_threshold"]),
                "reject_threshold": float(payload["reject_threshold"]),
                "revoke_threshold": float(payload["revoke_threshold"]),
                "min_observations_for_accept": min_observations_for_accept,
                "accept_streak_required": 1,
                "reject_streak_required": 1,
            }
        recall97 = None
        recall99 = None
    else:
        selected = evaluate_thresholds(
            rows,
            probs,
            accept_threshold=float(payload["accept_threshold"]),
            reject_threshold=float(payload["reject_threshold"]),
            min_observations_for_accept=min_observations_for_accept,
            min_observations_for_reject=args.min_observations_for_reject,
        )
        report_thresholds = {
            "accept_threshold": float(payload["accept_threshold"]),
            "reject_threshold": float(payload["reject_threshold"]),
            "revoke_threshold": float(payload["revoke_threshold"]),
            "min_observations_for_accept": min_observations_for_accept,
        }
        recall97 = best_accept_only_metrics(rows, probs, target_recall=0.97)
        recall99 = best_accept_only_metrics(rows, probs, target_recall=0.99)
    report = {
        "dataset_jsonl": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "checkpoint": str(ckpt_path),
        "task_type": task_type,
        "split": args.split,
        "num_rows": len(rows),
        "num_scenes": len({str(row.get("scene_id", "")) for row in rows}),
        "thresholds": report_thresholds,
        "selected_metrics": selected,
        "recall_at_97": recall97,
        "recall_at_99": recall99,
    }
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
