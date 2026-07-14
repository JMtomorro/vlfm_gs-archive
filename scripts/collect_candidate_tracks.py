#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def label_from_overlaps(overlaps: List[float]) -> str:
    if not overlaps:
        return "unknown"
    if max(overlaps) >= 0.15 or sum(v >= 0.05 for v in overlaps) >= 2:
        return "positive"
    if all(v < 0.01 for v in overlaps):
        return "negative"
    return "ambiguous"


def summarize_track(obs_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    obs_rows = sorted(obs_rows, key=lambda row: (int(row.get("step", 0)), int(row.get("event_id", 0))))
    overlaps = [
        float(row["gt_semantic_overlap"])
        for row in obs_rows
        if row.get("gt_semantic_overlap") is not None
    ]
    dets = [float(row.get("detector_confidence", 0.0)) for row in obs_rows]
    areas = [float(row.get("mask_area", 0.0) or 0.0) for row in obs_rows]
    depths = [float(row.get("depth_valid_ratio", 0.0) or 0.0) for row in obs_rows]
    points = [int(row.get("point_count", 0) or 0) for row in obs_rows]
    yaws = [float(row.get("camera_yaw", 0.0) or 0.0) for row in obs_rows]
    drifts = [float(row.get("centroid_drift", 0.0) or 0.0) for row in obs_rows]
    extents = [row.get("extent_xyz") or [0.0, 0.0, 0.0] for row in obs_rows]

    def _mean(values: List[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def _std(values: List[float]) -> float:
        if len(values) <= 1:
            return 0.0
        mean_v = _mean(values)
        return (sum((v - mean_v) ** 2 for v in values) / len(values)) ** 0.5

    yaw_bins = len({int((yaw * 180.0 / 3.141592653589793) // 30) for yaw in yaws})
    extent_means = [_mean([float(ext[i]) for ext in extents]) for i in range(3)]
    extent_var = _mean(
        [
            _std([float(ext[0]) for ext in extents]),
            _std([float(ext[1]) for ext in extents]),
            _std([float(ext[2]) for ext in extents]),
        ]
    )

    return {
        "feature_vector": {
            "detector_mean": _mean(dets),
            "detector_std": _std(dets),
            "detector_max": max(dets) if dets else 0.0,
            "mask_area_mean": _mean(areas),
            "mask_area_std": _std(areas),
            "depth_valid_mean": _mean(depths),
            "point_count_mean": _mean([float(v) for v in points]),
            "centroid_drift_mean": _mean(drifts),
            "centroid_drift_max": max(drifts) if drifts else 0.0,
            "extent_x_mean": extent_means[0],
            "extent_y_mean": extent_means[1],
            "extent_z_mean": extent_means[2],
            "extent_variance": extent_var,
            "distinct_yaw_bins": yaw_bins,
            "track_lifespan": int(obs_rows[-1].get("step", 0)) - int(obs_rows[0].get("step", 0)),
        },
        "oracle": {
            "max_overlap": max(overlaps) if overlaps else None,
            "positive_frame_count": sum(v >= 0.05 for v in overlaps),
            "negative_frame_count": sum(v < 0.01 for v in overlaps),
            "label": label_from_overlaps(overlaps),
        },
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    events = load_jsonl(run_dir / "events.jsonl")
    episodes = load_jsonl(run_dir / "episodes.jsonl")
    episode_lookup = {
        (str(ep.get("scene_id")), str(ep.get("episode_id"))): ep for ep in episodes
    }

    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in events:
        if row.get("event") != "target_candidate":
            continue
        track_id = row.get("track_id")
        if not track_id:
            continue
        key = (str(row.get("scene_id")), str(row.get("episode_id")), str(track_id))
        grouped[key].append(row)

    obs_path = out_dir / "candidate_observations.jsonl"
    track_path = out_dir / "candidate_tracks.jsonl"
    with obs_path.open("w", encoding="utf-8") as obs_f, track_path.open("w", encoding="utf-8") as track_f:
        for (scene_id, episode_id, track_id), rows in sorted(grouped.items()):
            for row in rows:
                payload = {
                    "schema_version": 1,
                    "scene_id": scene_id,
                    "episode_id": episode_id,
                    "track_id": track_id,
                    "step": row.get("step"),
                    "target_class": row.get("target_category"),
                    "detector_confidence": row.get("detector_confidence"),
                    "bbox_xyxy": row.get("bbox_xyxy"),
                    "mask_area_ratio": row.get("mask_area"),
                    "depth_valid_ratio": row.get("depth_valid_ratio"),
                    "centroid_xyz": row.get("estimated_centroid"),
                    "extent_xyz": row.get("extent_xyz"),
                    "point_count": row.get("point_count"),
                    "camera_distance": row.get("camera_distance"),
                    "camera_yaw": row.get("camera_yaw"),
                    "oracle_overlap": row.get("gt_semantic_overlap"),
                    "track_state": row.get("track_state"),
                    "verdict": row.get("verdict"),
                }
                obs_f.write(json.dumps(payload, ensure_ascii=False) + "\n")

            summary = summarize_track(rows)
            ep = episode_lookup.get((scene_id, episode_id), {})
            track_payload = {
                "schema_version": 1,
                "scene_id": scene_id,
                "episode_id": episode_id,
                "track_id": track_id,
                "target_class": rows[0].get("target_category"),
                "first_seen_step": rows[0].get("step"),
                "last_seen_step": rows[-1].get("step"),
                "observation_count": len(rows),
                "feature_vector": summary["feature_vector"],
                "oracle": summary["oracle"],
                "outcome": {
                    "was_accepted": any(row.get("verdict") == "accept" for row in rows),
                    "triggered_navigation": any(row.get("candidate_committed") for row in rows),
                    "was_revoked": any(row.get("candidate_revoked") for row in rows),
                    "episode_success": bool(ep.get("success", False)),
                },
            }
            track_f.write(json.dumps(track_payload, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
