#!/usr/bin/env python3
"""Split hm3d_val_main100 into fixed-size shard manifests for parallel eval."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-manifest", default="eval_manifests/hm3d_val_main100.json")
    parser.add_argument("--output-dir", default="eval_manifests/learned_main100")
    parser.add_argument("--prefix", default="hm3d_val_learned_main100")
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--episodes-per-shard", type=int, default=25)
    return parser.parse_args()


def load_json_gz(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def dump_json_gz(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    parent_path = Path(args.parent_manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    root = parent_path.parent.parent if parent_path.parent.name == "eval_manifests" else parent_path.parent
    subset_path = (root / parent["dataset_subset_path"]).resolve()
    if not subset_path.exists():
        subset_path = (Path.cwd() / parent["dataset_subset_path"]).resolve()
    subset_payload = load_json_gz(subset_path)
    episodes_by_order = sorted(parent["episodes"], key=lambda row: int(row["order"]))
    total = args.num_shards * args.episodes_per_shard
    if len(episodes_by_order) < total:
        raise ValueError(f"Need {total} episodes, parent has {len(episodes_by_order)}")

    for shard_idx in range(args.num_shards):
        start = shard_idx * args.episodes_per_shard
        end = start + args.episodes_per_shard
        shard_meta = episodes_by_order[start:end]
        shard_episodes = [deepcopy(subset_payload["episodes"][int(row["order"])]) for row in shard_meta]
        for local_order, episode in enumerate(shard_episodes):
            episode["episode_id"] = local_order

        shard_name = f"{args.prefix}_scene{shard_idx:02d}"
        subset_out = output_dir / "datasets" / f"{shard_name}.json.gz"
        manifest_out = output_dir / f"{shard_name}.json"
        shard_payload = {
            "episodes": shard_episodes,
            "goals_by_category": deepcopy(subset_payload.get("goals_by_category", {})),
            "category_to_task_category_id": deepcopy(subset_payload["category_to_task_category_id"]),
            "category_to_scene_annotation_category_id": deepcopy(
                subset_payload["category_to_scene_annotation_category_id"]
            ),
        }
        dump_json_gz(subset_out, shard_payload)
        subset_sha = sha256_file(subset_out)
        try:
            subset_ref = str(subset_out.relative_to(Path.cwd()))
        except ValueError:
            subset_ref = str(subset_out)

        manifest_episodes = []
        for local_order, row in enumerate(shard_meta):
            manifest_episodes.append(
                {
                    **row,
                    "order": local_order,
                    "run_episode_id": str(local_order),
                    "original_order": int(row["order"]),
                    "shard_start_order": start,
                }
            )

        manifest = {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "parent_manifest": str(parent_path.relative_to(Path.cwd()) if parent_path.is_relative_to(Path.cwd()) else parent_path),
            "shard_index": shard_idx,
            "shard_start_order": start,
            "dataset_subset_path": subset_ref,
            "dataset_subset_sha256": subset_sha,
            "num_episodes": len(manifest_episodes),
            "episodes": manifest_episodes,
        }
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        sha_path = manifest_out.with_suffix(".json.sha256")
        manifest_sha = sha256_file(manifest_out)
        sha_path.write_text(f"{manifest_sha}  {manifest_out.name}\n", encoding="utf-8")
        print(f"{shard_name}: n={manifest['num_episodes']} dataset_sha256={subset_sha}")


if __name__ == "__main__":
    main()
