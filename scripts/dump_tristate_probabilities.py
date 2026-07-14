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
from vlfm.candidate_admission.offline_eval import apply_normalization, extract_matrix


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

    from vlfm.candidate_admission.verifiers.learned import CandidateMLP

    args = parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu")
    rows = [row for row in load_jsonl(Path(args.dataset_jsonl)) if str(row.get("label")) in {"positive", "negative"}]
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

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row, prob in zip(rows, probs):
            out = {
                "scene_id": row["scene_id"],
                "episode_id": row["episode_id"],
                "track_id": row["track_id"],
                "label": row["label"],
                "prefix_observation_count": row["prefix_observation_count"],
                "track_total_observations": row["track_total_observations"],
                "accept_prob": float(prob[0]),
                "defer_prob": float(prob[1]),
                "reject_prob": float(prob[2]),
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
