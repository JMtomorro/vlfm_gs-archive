#!/usr/bin/env python3
"""Build multi-scene manifests for candidate-admission training data collection."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True, help="HM3D v1 split dir, e.g. .../hm3d/v1/train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest-prefix", default="hm3d_train_ca")
    parser.add_argument("--num-scenes", type=int, default=4)
    parser.add_argument("--episodes-per-scene", type=int, default=25)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--scene-token", action="append", default=[])
    parser.add_argument("--skip-combined", action="store_true", default=False)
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
    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    rng = random.Random(args.seed)
    scene_paths = sorted((dataset_dir / "content").glob("*.json.gz"))
    available = {path.stem.split(".")[0]: path for path in scene_paths}
    if args.scene_token:
        selected_tokens = list(args.scene_token)
    else:
        eligible = []
        for token, path in available.items():
            payload = load_json_gz(path)
            if len(payload.get("episodes", [])) >= args.episodes_per_scene:
                eligible.append(token)
        if len(eligible) < args.num_scenes:
            raise ValueError(
                f"Need {args.num_scenes} scenes with at least {args.episodes_per_scene} episodes, got {len(eligible)}"
            )
        rng.shuffle(eligible)
        selected_tokens = sorted(eligible[: args.num_scenes])

    dataset_root_name = f"{dataset_dir.name}.json.gz"
    dataset_root = load_json_gz(dataset_dir / dataset_root_name)
    manifest_records: List[Dict[str, Any]] = []
    selected_scene_records: Dict[str, List[Dict[str, Any]]] = {}
    for token in selected_tokens:
        scene_path = available[token]
        payload = load_json_gz(scene_path)
        records: List[Dict[str, Any]] = []
        for source_index, episode in enumerate(payload["episodes"][: args.episodes_per_scene]):
            records.append(
                {
                    "scene_token": token,
                    "episode": episode,
                    "source_index": source_index,
                    "source_dataset_path": str(scene_path),
                }
            )
        selected_scene_records[token] = records
        manifest_records.extend(records)

    combined_name = f"{args.manifest_prefix}_s{len(selected_tokens)}_e{args.episodes_per_scene}"
    if not args.skip_combined:
        _write_manifest(
            dataset_dir=dataset_dir,
            dataset_root_payload=dataset_root,
            records=manifest_records,
            manifest_path=output_dir / f"{combined_name}.json",
            subset_dataset_path=output_dir / "datasets" / f"{combined_name}.json.gz",
            manifest_label=combined_name,
        )
    for idx, token in enumerate(selected_tokens):
        shard_name = f"{combined_name}_scene{idx:02d}_{token}"
        _write_manifest(
            dataset_dir=dataset_dir,
            dataset_root_payload=dataset_root,
            records=selected_scene_records[token],
            manifest_path=output_dir / f"{shard_name}.json",
            subset_dataset_path=output_dir / "datasets" / f"{shard_name}.json.gz",
            manifest_label=shard_name,
        )
    summary = {
        "dataset_dir": str(dataset_dir),
        "selected_scenes": selected_tokens,
        "episodes_per_scene": args.episodes_per_scene,
        "combined_manifest": None if args.skip_combined else f"{combined_name}.json",
        "num_episodes": len(manifest_records),
        "skip_combined": bool(args.skip_combined),
    }
    (output_dir / f"{combined_name}.summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _build_subset_payload(dataset_root_payload: Dict[str, Any], records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    goals_by_category: Dict[str, Any] = {}
    loaded_scene_payloads: Dict[Path, Dict[str, Any]] = {}
    for record in records:
        source_path = Path(record["source_dataset_path"])
        if source_path not in loaded_scene_payloads:
            loaded_scene_payloads[source_path] = load_json_gz(source_path)
        scene_payload = loaded_scene_payloads[source_path]
        for key, value in scene_payload.get("goals_by_category", {}).items():
            goals_by_category.setdefault(key, value)
    return {
        "episodes": [record["episode"] for record in records],
        "goals_by_category": goals_by_category,
        "category_to_task_category_id": dataset_root_payload["category_to_task_category_id"],
        "category_to_scene_annotation_category_id": dataset_root_payload["category_to_scene_annotation_category_id"],
    }


def _write_manifest(
    *,
    dataset_dir: Path,
    dataset_root_payload: Dict[str, Any],
    records: Sequence[Dict[str, Any]],
    manifest_path: Path,
    subset_dataset_path: Path,
    manifest_label: str,
) -> None:
    subset_payload = _build_subset_payload(dataset_root_payload, records)
    dump_json_gz(subset_dataset_path, subset_payload)
    subset_sha = sha256_file(subset_dataset_path)
    try:
        subset_ref = str(subset_dataset_path.relative_to(Path.cwd()))
    except ValueError:
        subset_ref = str(subset_dataset_path)

    manifest_rows = []
    for order, record in enumerate(records):
        episode = record["episode"]
        manifest_rows.append(
            {
                "order": order,
                "run_episode_id": str(order),
                "scene_id": episode["scene_id"],
                "scene_token": record["scene_token"],
                "episode_id": str(record["source_index"]),
                "stored_episode_id": str(episode.get("episode_id")),
                "source_dataset_path": record["source_dataset_path"],
                "source_index": record["source_index"],
                "object_category": episode.get("object_category"),
            }
        )

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_log": f"generated:{manifest_label}",
        "source_dataset_dir": str(dataset_dir),
        "dataset_subset_path": subset_ref,
        "dataset_subset_sha256": subset_sha,
        "num_episodes": len(records),
        "episodes": manifest_rows,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_sha = sha256_file(manifest_path)
    manifest_path.with_suffix(".json.sha256").write_text(
        f"{manifest_sha}  {manifest_path.name}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
