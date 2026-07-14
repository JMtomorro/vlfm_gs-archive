#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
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
    feature_names = list(payload["feature_names"])
    rows = [row for row in load_jsonl(Path(args.dataset_jsonl)) if str(row.get("label")) in {"positive", "negative"}]
    train_scenes = set(payload.get("train_scenes") or [])
    val_scenes = set(payload.get("val_scenes") or [])
    if args.split == "train":
        rows = [row for row in rows if str(row.get("scene_id", "")) in train_scenes]
    elif args.split == "val":
        rows = [row for row in rows if str(row.get("scene_id", "")) in val_scenes]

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

    by_track: dict[tuple[str, str, str], list[tuple[int, str, np.ndarray]]] = defaultdict(list)
    for row, prob in zip(rows, probs):
        key = (str(row["scene_id"]), str(row["episode_id"]), str(row["track_id"]))
        by_track[key].append((int(row["prefix_observation_count"]), str(row["label"]), np.asarray(prob)))

    final_probs: dict[str, list[np.ndarray]] = {"positive": [], "negative": []}
    for items in by_track.values():
        items.sort(key=lambda x: x[0])
        _, label, prob = items[-1]
        final_probs[label].append(prob)

    for label in ("positive", "negative"):
        arr = np.asarray(final_probs[label], dtype=np.float32)
        print(f"[{label}] count={len(arr)}")
        print(
            "  means:",
            f"accept={arr[:, 0].mean():.4f}",
            f"defer={arr[:, 1].mean():.4f}",
            f"reject={arr[:, 2].mean():.4f}",
        )
        print(
            "  q10/q50/q90 accept:",
            [round(float(v), 4) for v in np.quantile(arr[:, 0], [0.1, 0.5, 0.9])],
        )
        print(
            "  q10/q50/q90 reject:",
            [round(float(v), 4) for v in np.quantile(arr[:, 2], [0.1, 0.5, 0.9])],
        )


if __name__ == "__main__":
    main()
