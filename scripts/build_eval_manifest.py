#!/usr/bin/env python3
"""Build fixed ordered eval manifests and subset dataset files for diagnosis runs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


LOG_PATTERN = re.compile(
    r"Logging episode\s+(?P<episode_id>\d+)\s+to\s+.+?/json/\d+_(?P<scene>[A-Za-z0-9]+)\.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-log",
        required=True,
        help="Route A run log used to recover the fixed episode order.",
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="HM3D val dataset directory that contains val.json.gz and content/*.json.gz.",
    )
    parser.add_argument(
        "--output-dir",
        default="eval_manifests",
        help="Output directory for manifest JSON files and subset dataset gz files.",
    )
    parser.add_argument("--main-count", type=int, default=100)
    parser.add_argument("--debug-count", type=int, default=20)
    parser.add_argument("--smoke-count", type=int, default=6)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json_gz(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def dump_json_gz(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(payload, f)


def parse_episode_order(log_path: Path) -> List[Tuple[str, str]]:
    ordered: List[Tuple[str, str]] = []
    seen = set()
    with log_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = LOG_PATTERN.search(line)
            if not match:
                continue
            episode_id = str(int(match.group("episode_id")))
            scene = match.group("scene")
            key = (scene, episode_id)
            if key in seen:
                continue
            seen.add(key)
            ordered.append(key)
    return ordered


def load_source_episode(
    dataset_dir: Path,
    scene_token: str,
    episode_id: str,
) -> Tuple[Dict[str, Any], int, Path]:
    scene_path = dataset_dir / "content" / f"{scene_token}.json.gz"
    payload = load_json_gz(scene_path)
    source_index = int(episode_id)
    if source_index < 0 or source_index >= len(payload["episodes"]):
        raise KeyError(f"Episode index {episode_id} out of range for {scene_path}")
    return deepcopy(payload["episodes"][source_index]), source_index, scene_path


def build_subset_payload(
    dataset_root_payload: Dict[str, Any],
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    goals_by_category: Dict[str, Any] = {}
    loaded_scene_payloads: Dict[Path, Dict[str, Any]] = {}
    for record in records:
        source_path = Path(record["source_dataset_path"])
        if source_path not in loaded_scene_payloads:
            loaded_scene_payloads[source_path] = load_json_gz(source_path)
        scene_payload = loaded_scene_payloads[source_path]
        for key, value in scene_payload.get("goals_by_category", {}).items():
            goals_by_category.setdefault(key, deepcopy(value))

    payload: Dict[str, Any] = {
        "episodes": [deepcopy(r["episode"]) for r in records],
        "goals_by_category": goals_by_category,
        "category_to_task_category_id": deepcopy(dataset_root_payload["category_to_task_category_id"]),
        "category_to_scene_annotation_category_id": deepcopy(
            dataset_root_payload["category_to_scene_annotation_category_id"]
        ),
    }
    return payload


def write_manifest(
    *,
    manifest_path: Path,
    subset_dataset_path: Path,
    source_log: Path,
    dataset_dir: Path,
    records: Sequence[Dict[str, Any]],
    dataset_root_payload: Dict[str, Any],
) -> Dict[str, Any]:
    subset_payload = build_subset_payload(dataset_root_payload, records)
    dump_json_gz(subset_dataset_path, subset_payload)
    subset_sha = sha256_file(subset_dataset_path)
    try:
        subset_dataset_ref = str(subset_dataset_path.relative_to(Path.cwd()))
    except ValueError:
        subset_dataset_ref = str(subset_dataset_path)

    manifest_records = []
    for order_idx, record in enumerate(records):
        episode = record["episode"]
        manifest_records.append(
            {
                "order": order_idx,
                "run_episode_id": str(order_idx),
                "scene_id": episode["scene_id"],
                "scene_token": record["scene_token"],
                "episode_id": str(record["source_index"]),
                "stored_episode_id": str(episode.get("episode_id")),
                "source_dataset_path": str(record["source_dataset_path"]),
                "source_index": record["source_index"],
                "object_category": episode.get("object_category"),
            }
        )

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_log": str(source_log),
        "source_dataset_dir": str(dataset_dir),
        "dataset_subset_path": subset_dataset_ref,
        "dataset_subset_sha256": subset_sha,
        "num_episodes": len(records),
        "episodes": manifest_records,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    manifest_sha = sha256_file(manifest_path)
    sha_path = manifest_path.with_suffix(manifest_path.suffix + ".sha256")
    sha_path.write_text(f"{manifest_sha}  {manifest_path.name}\n", encoding="utf-8")
    return manifest


def ensure_prefix(longer: Sequence[Tuple[str, str]], shorter: Sequence[Tuple[str, str]], name: str) -> None:
    if list(longer[: len(shorter)]) != list(shorter):
        raise ValueError(f"{name} is not a strict prefix of the longer manifest")


def main() -> None:
    args = parse_args()
    source_log = Path(args.source_log).resolve()
    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    ordered = parse_episode_order(source_log)
    if len(ordered) < args.main_count:
        raise ValueError(
            f"Recovered only {len(ordered)} ordered episodes from {source_log}, expected at least {args.main_count}"
        )

    main_keys = ordered[: args.main_count]
    debug_keys = main_keys[: args.debug_count]
    smoke_keys = main_keys[: args.smoke_count]
    ensure_prefix(main_keys, debug_keys, "debug")
    ensure_prefix(debug_keys, smoke_keys, "smoke")

    dataset_root_payload = load_json_gz(dataset_dir / "val.json.gz")
    all_records: List[Dict[str, Any]] = []
    for scene_token, episode_id in main_keys:
        episode, source_index, source_dataset_path = load_source_episode(dataset_dir, scene_token, episode_id)
        all_records.append(
            {
                "scene_token": scene_token,
                "episode": episode,
                "source_index": source_index,
                "source_dataset_path": source_dataset_path,
            }
        )

    lookup = {(r["scene_token"], str(r["source_index"])): r for r in all_records}

    manifests = {
        "hm3d_val_smoke6": smoke_keys,
        "hm3d_val_debug20": debug_keys,
        "hm3d_val_main100": main_keys,
    }

    for manifest_name, keys in manifests.items():
        records = [lookup[key] for key in keys]
        manifest_path = output_dir / f"{manifest_name}.json"
        subset_path = output_dir / "datasets" / f"{manifest_name}.json.gz"
        manifest = write_manifest(
            manifest_path=manifest_path,
            subset_dataset_path=subset_path,
            source_log=source_log,
            dataset_dir=dataset_dir,
            records=records,
            dataset_root_payload=dataset_root_payload,
        )
        print(
            f"{manifest_name}: n={manifest['num_episodes']} "
            f"manifest_sha256={sha256_file(manifest_path)} "
            f"dataset_sha256={manifest['dataset_subset_sha256']}"
        )


if __name__ == "__main__":
    main()
