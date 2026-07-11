#!/usr/bin/env python3
"""Validate configs/manifests before launching diagnosis runs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_json_gz(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    manifest_path = Path(args.manifest).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    manifest = load_json(manifest_path)
    dataset_subset_path = Path(manifest["dataset_subset_path"])
    if not dataset_subset_path.is_absolute():
        dataset_subset_path = (manifest_path.parent.parent.parent / dataset_subset_path).resolve()
        if not dataset_subset_path.exists():
            dataset_subset_path = (Path.cwd() / manifest["dataset_subset_path"]).resolve()
    if not dataset_subset_path.exists():
        raise FileNotFoundError(f"Dataset subset not found: {dataset_subset_path}")

    dataset_subset = load_json_gz(dataset_subset_path)
    if len(dataset_subset.get("episodes", [])) != int(manifest["num_episodes"]):
        raise ValueError(
            f"Subset episode count mismatch: manifest={manifest['num_episodes']} dataset={len(dataset_subset.get('episodes', []))}"
        )

    actual_subset_sha = sha256_file(dataset_subset_path)
    if actual_subset_sha != manifest["dataset_subset_sha256"]:
        raise ValueError(
            f"Subset sha mismatch: manifest={manifest['dataset_subset_sha256']} actual={actual_subset_sha}"
        )

    manifest_sha_path = manifest_path.with_suffix(manifest_path.suffix + ".sha256")
    if manifest_sha_path.exists():
        recorded_manifest_sha = manifest_sha_path.read_text(encoding="utf-8").split()[0]
        actual_manifest_sha = sha256_file(manifest_path)
        if recorded_manifest_sha != actual_manifest_sha:
            raise ValueError(
                f"Manifest sha mismatch: recorded={recorded_manifest_sha} actual={actual_manifest_sha}"
            )

    dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
    if dirty and not args.allow_dirty:
        print("[validate_run_inputs] worktree is dirty; proceeding because diagnosis runs record diff artifacts.")

    print(
        json.dumps(
            {
                "config": str(config_path),
                "manifest": str(manifest_path),
                "manifest_sha256": sha256_file(manifest_path),
                "dataset_subset": str(dataset_subset_path),
                "dataset_subset_sha256": actual_subset_sha,
                "num_episodes": manifest["num_episodes"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
