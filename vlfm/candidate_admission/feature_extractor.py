from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Dict, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from .types import CandidateTrack


FEATURE_NAMES = [
    "detector_mean",
    "detector_std",
    "detector_max",
    "detector_last",
    "detector_delta",
    "mask_area_mean",
    "mask_area_std",
    "mask_area_last",
    "mask_area_delta",
    "depth_valid_mean",
    "depth_valid_min",
    "point_count_mean",
    "point_count_min",
    "point_count_last",
    "point_count_delta",
    "camera_distance_mean",
    "camera_distance_last",
    "camera_distance_delta",
    "centroid_drift_mean",
    "centroid_drift_max",
    "centroid_drift_last",
    "extent_x_mean",
    "extent_y_mean",
    "extent_z_mean",
    "extent_variance",
    "extent_volume_last",
    "observation_count",
    "track_lifespan",
    "distinct_yaw_bins",
]

TEMPORAL_OBSERVATION_FIELDS = [
    "detector_confidence",
    "mask_area_ratio",
    "depth_valid_ratio",
    "point_count",
    "camera_distance",
    "centroid_x",
    "centroid_y",
    "extent_x",
    "extent_y",
    "extent_z",
    "camera_yaw",
]

_TEMPORAL_FEATURE_RE = re.compile(r"^recent(?P<idx>\d+)_(?P<field>[a-z0-9_]+)$")
TEMPORAL_DEFAULT_WINDOW_SIZE = 3


def build_temporal_feature_names(window_size: int) -> list[str]:
    if window_size <= 0:
        return []
    names: list[str] = []
    for idx in range(window_size):
        for field in TEMPORAL_OBSERVATION_FIELDS:
            names.append(f"recent{idx}_{field}")
    return names


class CandidateFeatureExtractor:
    def extract(self, track: "CandidateTrack", feature_names: Sequence[str] | None = None) -> np.ndarray:
        feature_map = self.feature_dict(track, feature_names=feature_names)
        names = feature_names or FEATURE_NAMES
        return np.asarray([feature_map.get(name, 0.0) for name in names], dtype=np.float32)

    def feature_dict(self, track: "CandidateTrack", feature_names: Sequence[str] | None = None) -> Dict[str, float]:
        point_counts = [float(obs.prepared_cloud.point_count) for obs in track.observations]
        camera_distances = [float(obs.prepared_cloud.camera_distance) for obs in track.observations]
        feature_map = _feature_dict_from_arrays(
            detector_values=track.detector_history,
            mask_area_values=track.mask_area_history,
            depth_valid_values=track.depth_valid_history,
            point_count_values=point_counts,
            camera_distance_values=camera_distances,
            centroid_values=track.centroid_history,
            extent_values=track.extent_history,
            yaw_values=track.yaw_history,
            observation_count=track.observation_count,
            track_lifespan=max(int(track.last_seen_step) - int(track.first_seen_step), 0),
        )
        if feature_names:
            observation_dicts = [
                {
                    "detector_confidence": float(obs.detector_confidence),
                    "mask_area_ratio": float(np.mean(obs.object_mask)) if obs.object_mask is not None else 0.0,
                    "depth_valid_ratio": float(obs.prepared_cloud.depth_valid_ratio),
                    "point_count": float(obs.prepared_cloud.point_count),
                    "camera_distance": float(obs.prepared_cloud.camera_distance),
                    "centroid_xyz": np.asarray(obs.prepared_cloud.centroid_xyz, dtype=np.float64).tolist(),
                    "extent_xyz": np.asarray(obs.prepared_cloud.extent_xyz, dtype=np.float64).tolist(),
                    "camera_yaw": float(obs.camera_yaw),
                }
                for obs in track.observations
            ]
            feature_map.update(_temporal_feature_map_from_observation_rows(observation_dicts, feature_names))
        return feature_map

    def extract_from_observation_rows(
        self,
        rows: Sequence[Mapping[str, Any]],
        feature_names: Sequence[str] | None = None,
    ) -> np.ndarray:
        feature_map = self.feature_dict_from_observation_rows(rows)
        names = feature_names or FEATURE_NAMES
        return np.asarray([feature_map.get(name, 0.0) for name in names], dtype=np.float32)

    def feature_dict_from_observation_rows(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
        sorted_rows = sorted(rows, key=lambda row: int(row.get("step", 0)))
        detector_values = [float(row.get("detector_confidence", 0.0) or 0.0) for row in sorted_rows]
        mask_area_values = [
            float(
                row.get("mask_area_ratio", row.get("mask_area", 0.0))
                or 0.0
            )
            for row in sorted_rows
        ]
        depth_valid_values = [float(row.get("depth_valid_ratio", 0.0) or 0.0) for row in sorted_rows]
        point_count_values = [float(row.get("point_count", 0.0) or 0.0) for row in sorted_rows]
        camera_distance_values = [float(row.get("camera_distance", 0.0) or 0.0) for row in sorted_rows]
        centroid_values = [_as_xyz(row.get("centroid_xyz")) for row in sorted_rows]
        extent_values = [_as_xyz(row.get("extent_xyz")) for row in sorted_rows]
        yaw_values = [float(row.get("camera_yaw", 0.0) or 0.0) for row in sorted_rows]
        steps = [int(row.get("step", 0) or 0) for row in sorted_rows]
        track_lifespan = max(steps[-1] - steps[0], 0) if steps else 0
        feature_map = _feature_dict_from_arrays(
            detector_values=detector_values,
            mask_area_values=mask_area_values,
            depth_valid_values=depth_valid_values,
            point_count_values=point_count_values,
            camera_distance_values=camera_distance_values,
            centroid_values=centroid_values,
            extent_values=extent_values,
            yaw_values=yaw_values,
            observation_count=len(sorted_rows),
            track_lifespan=track_lifespan,
        )
        feature_map.update(
            _temporal_feature_map_from_observation_rows(
                sorted_rows,
                build_temporal_feature_names(TEMPORAL_DEFAULT_WINDOW_SIZE),
            )
        )
        return feature_map


def _feature_dict_from_arrays(
    *,
    detector_values: Sequence[float],
    mask_area_values: Sequence[float],
    depth_valid_values: Sequence[float],
    point_count_values: Sequence[float],
    camera_distance_values: Sequence[float],
    centroid_values: Sequence[np.ndarray],
    extent_values: Sequence[np.ndarray],
    yaw_values: Sequence[float],
    observation_count: int,
    track_lifespan: int,
) -> Dict[str, float]:
    drift_values = _drift_from_centroids(centroid_values)
    extent_array = (
        np.asarray(extent_values, dtype=np.float64)
        if extent_values
        else np.zeros((0, 3), dtype=np.float64)
    )
    extent_means = extent_array.mean(axis=0) if extent_array.size else np.zeros(3, dtype=np.float64)
    extent_variance = float(extent_array.var(axis=0).mean()) if extent_array.size else 0.0
    extent_volumes = [float(np.prod(np.maximum(np.asarray(ext, dtype=np.float64), 0.0))) for ext in extent_values]
    yaw_bins = _count_yaw_bins(yaw_values)
    feature_map = {
        "detector_mean": _safe_mean(detector_values),
        "detector_std": _safe_std(detector_values),
        "detector_max": _safe_max(detector_values),
        "detector_last": _safe_last(detector_values),
        "detector_delta": _safe_delta(detector_values),
        "mask_area_mean": _safe_mean(mask_area_values),
        "mask_area_std": _safe_std(mask_area_values),
        "mask_area_last": _safe_last(mask_area_values),
        "mask_area_delta": _safe_delta(mask_area_values),
        "depth_valid_mean": _safe_mean(depth_valid_values),
        "depth_valid_min": _safe_min(depth_valid_values),
        "point_count_mean": _safe_mean(point_count_values),
        "point_count_min": _safe_min(point_count_values),
        "point_count_last": _safe_last(point_count_values),
        "point_count_delta": _safe_delta(point_count_values),
        "camera_distance_mean": _safe_mean(camera_distance_values),
        "camera_distance_last": _safe_last(camera_distance_values),
        "camera_distance_delta": _safe_delta(camera_distance_values),
        "centroid_drift_mean": _safe_mean(drift_values),
        "centroid_drift_max": _safe_max(drift_values),
        "centroid_drift_last": _safe_last(drift_values),
        "extent_x_mean": float(extent_means[0]),
        "extent_y_mean": float(extent_means[1]),
        "extent_z_mean": float(extent_means[2]),
        "extent_variance": extent_variance,
        "extent_volume_last": _safe_last(extent_volumes),
        "observation_count": float(observation_count),
        "track_lifespan": float(track_lifespan),
        "distinct_yaw_bins": float(yaw_bins),
    }
    return feature_map


def _temporal_feature_map_from_observation_rows(
    rows: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
) -> Dict[str, float]:
    requested = [name for name in feature_names if _TEMPORAL_FEATURE_RE.match(name)]
    if not requested:
        return {}
    sorted_rows = list(rows)
    if rows and "step" in rows[0]:
        sorted_rows = sorted(rows, key=lambda row: int(row.get("step", 0)))
    recent_rows = list(sorted_rows)[::-1]
    feature_map: Dict[str, float] = {}
    for name in requested:
        match = _TEMPORAL_FEATURE_RE.match(name)
        if match is None:
            continue
        idx = int(match.group("idx"))
        field = match.group("field")
        row = recent_rows[idx] if idx < len(recent_rows) else None
        feature_map[name] = _temporal_field_value(row, field)
    return feature_map


def _temporal_field_value(row: Mapping[str, Any] | None, field: str) -> float:
    if row is None:
        return 0.0
    if field == "detector_confidence":
        return float(row.get("detector_confidence", 0.0) or 0.0)
    if field == "mask_area_ratio":
        return float(row.get("mask_area_ratio", row.get("mask_area", 0.0)) or 0.0)
    if field == "depth_valid_ratio":
        return float(row.get("depth_valid_ratio", 0.0) or 0.0)
    if field == "point_count":
        return float(row.get("point_count", 0.0) or 0.0)
    if field == "camera_distance":
        return float(row.get("camera_distance", 0.0) or 0.0)
    if field == "camera_yaw":
        return float(row.get("camera_yaw", 0.0) or 0.0)
    if field == "centroid_x":
        return float(_as_xyz(row.get("centroid_xyz"))[0])
    if field == "centroid_y":
        return float(_as_xyz(row.get("centroid_xyz"))[1])
    if field == "extent_x":
        return float(_as_xyz(row.get("extent_xyz"))[0])
    if field == "extent_y":
        return float(_as_xyz(row.get("extent_xyz"))[1])
    if field == "extent_z":
        return float(_as_xyz(row.get("extent_xyz"))[2])
    return 0.0


def _as_xyz(value: Any) -> np.ndarray:
    if value is None:
        return np.zeros(3, dtype=np.float64)
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size >= 3:
        return arr[:3].astype(np.float64)
    out = np.zeros(3, dtype=np.float64)
    out[: arr.size] = arr
    return out


def _drift_from_centroids(values: Sequence[np.ndarray]) -> list[float]:
    if not values:
        return []
    base = np.asarray(values[0], dtype=np.float64)
    out: list[float] = []
    for value in values:
        arr = np.asarray(value, dtype=np.float64)
        out.append(float(np.linalg.norm(arr[:2] - base[:2])))
    return out


def _count_yaw_bins(values: Sequence[float]) -> int:
    bins = {
        int(np.floor((np.rad2deg(float(yaw)) % 360.0) / 30.0))
        for yaw in values
    }
    return len(bins)


def _safe_mean(values: Sequence[float]) -> float:
    return float(np.mean(np.asarray(list(values), dtype=np.float64))) if values else 0.0


def _safe_std(values: Sequence[float]) -> float:
    return float(np.std(np.asarray(list(values), dtype=np.float64))) if values else 0.0


def _safe_max(values: Sequence[float]) -> float:
    return float(max(values)) if values else 0.0


def _safe_min(values: Sequence[float]) -> float:
    return float(min(values)) if values else 0.0


def _safe_last(values: Sequence[float]) -> float:
    return float(values[-1]) if values else 0.0


def _safe_delta(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(values[-1] - values[0])
