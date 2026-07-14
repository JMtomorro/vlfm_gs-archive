from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from .feature_extractor import CandidateFeatureExtractor, FEATURE_NAMES, build_temporal_feature_names


DATASET_TEMPORAL_WINDOW_SIZE = 3
DATASET_TEMPORAL_FEATURE_NAMES = build_temporal_feature_names(DATASET_TEMPORAL_WINDOW_SIZE)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_prefix_dataset_rows(
    *,
    track_rows: Sequence[Mapping[str, Any]],
    observation_rows: Sequence[Mapping[str, Any]],
    drop_ambiguous: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    extractor = CandidateFeatureExtractor()
    obs_by_track: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in observation_rows:
        key = _track_key(row)
        obs_by_track[key].append(row)

    dataset_rows: list[dict[str, Any]] = []
    label_counts: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()
    outcome_counts: Counter[str] = Counter()
    tracks_without_obs = 0

    for track_row in track_rows:
        label = str(((track_row.get("oracle") or {}).get("label")) or "unknown")
        if drop_ambiguous and label == "ambiguous":
            continue
        key = _track_key(track_row)
        grouped_rows = sorted(obs_by_track.get(key, []), key=lambda row: int(row.get("step", 0)))
        if not grouped_rows:
            tracks_without_obs += 1
            continue
        label_counts[label] += 1
        scene_id = str(track_row.get("scene_id", ""))
        scene_counts[scene_id] += 1
        outcome_label = derive_outcome_label(track_row, grouped_rows, label)
        outcome_counts[outcome_label] += 1
        total_obs = len(grouped_rows)
        for prefix_len in range(1, total_obs + 1):
            prefix_rows = grouped_rows[:prefix_len]
            feature_map = extractor.feature_dict_from_observation_rows(prefix_rows)
            temporal_feature_map = extractor.feature_dict_from_observation_rows(prefix_rows)
            record = {
                "schema_version": 2,
                "scene_id": scene_id,
                "episode_id": str(track_row.get("episode_id", "")),
                "track_id": str(track_row.get("track_id", "")),
                "target_class": str(track_row.get("target_class", "")),
                "label": label,
                "label_binary": 1 if label == "positive" else 0,
                "outcome_label": outcome_label,
                "prefix_observation_count": prefix_len,
                "track_total_observations": total_obs,
                "is_final_prefix": prefix_len == total_obs,
                "oracle_max_overlap": ((track_row.get("oracle") or {}).get("max_overlap")),
                "episode_success": bool(((track_row.get("outcome") or {}).get("episode_success", False))),
                "was_accepted": bool(((track_row.get("outcome") or {}).get("was_accepted", False))),
                "triggered_navigation": bool(((track_row.get("outcome") or {}).get("triggered_navigation", False))),
            }
            prefix_oracle_label = derive_prefix_oracle_label(prefix_rows)
            record["oracle_prefix_label"] = prefix_oracle_label
            record["oracle_prefix_label_index"] = {"accept": 0, "defer": 1, "reject": 2}[prefix_oracle_label]
            for name in FEATURE_NAMES:
                record[name] = float(feature_map[name])
            for name in DATASET_TEMPORAL_FEATURE_NAMES:
                record[name] = float(temporal_feature_map.get(name, 0.0))
            dataset_rows.append(record)

    meta = {
        "schema_version": 2,
        "num_prefix_rows": len(dataset_rows),
        "num_tracks": int(sum(label_counts.values())),
        "label_counts": dict(label_counts),
        "scene_track_counts": dict(scene_counts),
        "outcome_counts": dict(outcome_counts),
        "tracks_without_observations": tracks_without_obs,
        "feature_names": list(FEATURE_NAMES),
        "temporal_feature_names": list(DATASET_TEMPORAL_FEATURE_NAMES),
    }
    return dataset_rows, meta


def derive_outcome_label(
    track_row: Mapping[str, Any],
    observation_rows: Sequence[Mapping[str, Any]],
    label: str,
) -> str:
    if label == "ambiguous":
        return "ambiguous"
    outcome = track_row.get("outcome") or {}
    was_accepted = bool(outcome.get("was_accepted", False))
    triggered_navigation = bool(outcome.get("triggered_navigation", False))
    episode_success = bool(outcome.get("episode_success", False))
    if label == "positive":
        return "positive"
    accept_step = _first_accept_step(observation_rows)
    if was_accepted and triggered_navigation and accept_step is not None:
        first_step = int(observation_rows[0].get("step", 0) or 0)
        if accept_step - first_step <= 5:
            return "poisoning_negative"
    if (not was_accepted) and episode_success:
        return "recoverable_negative"
    return "negative"


def derive_prefix_oracle_label(
    observation_rows: Sequence[Mapping[str, Any]],
    *,
    positive_overlap_threshold: float = 0.15,
    positive_frame_overlap_threshold: float = 0.05,
    negative_overlap_threshold: float = 0.01,
    min_observations_for_reject: int = 2,
) -> str:
    overlaps = [
        float(
            row.get("oracle_overlap", row.get("gt_semantic_overlap", 0.0))
            if row.get("oracle_overlap", row.get("gt_semantic_overlap")) is not None
            else 0.0
        )
        for row in observation_rows
    ]
    if not overlaps:
        return "defer"
    if max(overlaps) >= positive_overlap_threshold or sum(v >= positive_frame_overlap_threshold for v in overlaps) >= 2:
        return "accept"
    if len(overlaps) >= min_observations_for_reject and all(v < negative_overlap_threshold for v in overlaps):
        return "reject"
    return "defer"


def merge_source_metadata(
    *,
    input_dirs: Sequence[Path],
    track_paths: Sequence[Path],
    observation_paths: Sequence[Path],
    dataset_rows: Sequence[Mapping[str, Any]],
    dataset_path: Path,
) -> dict[str, Any]:
    return {
        "input_dirs": [str(path) for path in input_dirs],
        "track_jsonl_files": [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in track_paths
        ],
        "observation_jsonl_files": [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in observation_paths
        ],
        "output_jsonl": str(dataset_path),
        "output_sha256": sha256_file(dataset_path),
        "num_unique_tracks": len(
            {
                (str(row.get("scene_id")), str(row.get("episode_id")), str(row.get("track_id")))
                for row in dataset_rows
            }
        ),
    }


def _track_key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(row.get("scene_id", "")),
        str(row.get("episode_id", "")),
        str(row.get("track_id", "")),
    )


def _first_accept_step(observation_rows: Sequence[Mapping[str, Any]]) -> int | None:
    for row in observation_rows:
        if str(row.get("verdict", "")) == "accept":
            return int(row.get("step", 0) or 0)
    return None
