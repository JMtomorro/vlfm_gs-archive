#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlfm.candidate_admission.dataset_writer import load_jsonl
from vlfm.candidate_admission.sequence_model import (
    CandidateSequenceGRU,
    apply_sequence_normalization,
    build_prefix_sequence_tensors,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--split", choices=["all", "train", "val"], default="val")
    return parser.parse_args()


def main() -> None:
    try:
        import torch
    except Exception as exc:
        raise SystemExit(f"torch is required: {exc}") from exc

    args = parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu")
    if str(payload.get("model_type")) not in {"candidate_sequence_gru", "candidate_sequence_gru_aux"}:
        raise ValueError(f"Unsupported checkpoint model_type: {payload.get('model_type')}")

    rows = [row for row in load_jsonl(Path(args.dataset_jsonl)) if str(row.get("label")) in {"positive", "negative"}]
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
        if isinstance(outputs, tuple):
            logits, aux_logits = outputs
            aux_probs = torch.sigmoid(aux_logits).cpu().numpy()
        else:
            logits = outputs
            aux_probs = np.zeros((len(rows),), dtype=np.float32)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row, prob, aux_prob in zip(rows, probs, aux_probs):
            out = {
                "scene_id": row["scene_id"],
                "episode_id": row["episode_id"],
                "track_id": row["track_id"],
                "label": row["label"],
                "outcome_label": row.get("outcome_label", ""),
                "prefix_observation_count": row["prefix_observation_count"],
                "track_total_observations": row["track_total_observations"],
                "accept_prob": float(prob[0]),
                "defer_prob": float(prob[1]),
                "reject_prob": float(prob[2]),
                "aux_hard_negative_prob": float(aux_prob),
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
