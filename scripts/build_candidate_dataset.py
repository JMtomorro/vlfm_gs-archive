#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlfm.candidate_admission.dataset_writer import (
    build_prefix_dataset_rows,
    load_jsonl,
    merge_source_metadata,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", action="append", default=[])
    parser.add_argument("--tracks-jsonl", action="append", default=[])
    parser.add_argument("--observations-jsonl", action="append", default=[])
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--output-meta", required=True)
    parser.add_argument("--drop-ambiguous", action="store_true", default=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dirs = [Path(path).resolve() for path in args.input_dir]
    track_paths = [Path(path).resolve() for path in args.tracks_jsonl]
    observation_paths = [Path(path).resolve() for path in args.observations_jsonl]
    for directory in input_dirs:
        track_paths.append((directory / "candidate_tracks.jsonl").resolve())
        observation_paths.append((directory / "candidate_observations.jsonl").resolve())

    if not track_paths or not observation_paths:
        raise SystemExit("Need at least one track jsonl and one observation jsonl source")

    output_jsonl = Path(args.output_jsonl).resolve()
    output_meta = Path(args.output_meta).resolve()
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_meta.parent.mkdir(parents=True, exist_ok=True)

    track_rows = []
    for path in track_paths:
        track_rows.extend(load_jsonl(path))
    observation_rows = []
    for path in observation_paths:
        observation_rows.extend(load_jsonl(path))

    dataset_rows, meta = build_prefix_dataset_rows(
        track_rows=track_rows,
        observation_rows=observation_rows,
        drop_ambiguous=args.drop_ambiguous,
    )

    with output_jsonl.open("w", encoding="utf-8") as f:
        for row in dataset_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    meta["sources"] = merge_source_metadata(
        input_dirs=input_dirs,
        track_paths=track_paths,
        observation_paths=observation_paths,
        dataset_rows=dataset_rows,
        dataset_path=output_jsonl,
    )
    output_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
