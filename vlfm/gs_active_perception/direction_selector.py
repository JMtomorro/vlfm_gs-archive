"""Select low-opacity angular directions from an opacity panorama."""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class DirectionSelection:
    target_yaw_delta_deg: float
    target_pitch_delta_deg: float
    confidence: float
    cluster_size: int
    label: int


class DirectionSelector:
    def __init__(
        self,
        dbscan_eps_deg: float = 8.0,
        dbscan_min_samples: int = 10,
        min_low_opacity_cluster_area: int = 50,
    ) -> None:
        self.dbscan_eps_deg = float(dbscan_eps_deg)
        self.dbscan_min_samples = int(dbscan_min_samples)
        self.min_low_opacity_cluster_area = int(min_low_opacity_cluster_area)

    def select(
        self,
        opacity_grid: np.ndarray,
        low_opacity_mask: np.ndarray,
        yaw_grid: np.ndarray,
        pitch_grid: np.ndarray,
    ) -> Optional[DirectionSelection]:
        low_mask = np.asarray(low_opacity_mask, dtype=bool)
        if not np.any(low_mask):
            return None
        yaw = np.asarray(yaw_grid, dtype=np.float32)[low_mask]
        pitch = np.asarray(pitch_grid, dtype=np.float32)[low_mask]
        opacity = np.asarray(opacity_grid, dtype=np.float32)[low_mask]
        points = np.stack([yaw, pitch], axis=1)
        labels = _dbscan_angular(points, self.dbscan_eps_deg, self.dbscan_min_samples)
        valid_labels = [label for label in sorted(set(labels.tolist())) if label != -1]
        if not valid_labels:
            return None

        best_label = max(valid_labels, key=lambda label: int(np.sum(labels == label)))
        cluster_mask = labels == best_label
        cluster = points[cluster_mask]
        cluster_opacity = opacity[cluster_mask]
        cluster_size = int(cluster.shape[0])
        if cluster_size < self.min_low_opacity_cluster_area:
            return None

        angular_distance = np.sqrt(np.square(_wrap_deg(cluster[:, 0])) + np.square(cluster[:, 1]))
        representative_idx = np.lexsort((-angular_distance, cluster_opacity))[0]
        target_yaw = float(_wrap_deg(cluster[representative_idx, 0]))
        target_pitch = float(cluster[representative_idx, 1])
        confidence = float(cluster_size / max(1, int(np.asarray(opacity_grid).size)))
        return DirectionSelection(
            target_yaw_delta_deg=target_yaw,
            target_pitch_delta_deg=target_pitch,
            confidence=confidence,
            cluster_size=cluster_size,
            label=int(best_label),
        )


def _dbscan_angular(points: np.ndarray, eps_deg: float, min_samples: int) -> np.ndarray:
    n_points = int(points.shape[0])
    labels = np.full((n_points,), -99, dtype=np.int32)
    cluster_id = 0
    for point_idx in range(n_points):
        if labels[point_idx] != -99:
            continue
        neighbors = _region_query(points, point_idx, eps_deg)
        if neighbors.size < min_samples:
            labels[point_idx] = -1
            continue
        labels[point_idx] = cluster_id
        seeds = [int(i) for i in neighbors.tolist() if int(i) != point_idx]
        while seeds:
            neighbor_idx = seeds.pop(0)
            if labels[neighbor_idx] == -1:
                labels[neighbor_idx] = cluster_id
            if labels[neighbor_idx] != -99:
                continue
            labels[neighbor_idx] = cluster_id
            neighbor_neighbors = _region_query(points, neighbor_idx, eps_deg)
            if neighbor_neighbors.size >= min_samples:
                for candidate in neighbor_neighbors.tolist():
                    candidate_idx = int(candidate)
                    if labels[candidate_idx] in {-99, -1} and candidate_idx not in seeds:
                        seeds.append(candidate_idx)
        cluster_id += 1
    labels[labels == -99] = -1
    return labels


def _region_query(points: np.ndarray, point_idx: int, eps_deg: float) -> np.ndarray:
    yaw_diff = _wrap_deg(points[:, 0] - points[point_idx, 0])
    pitch_diff = points[:, 1] - points[point_idx, 1]
    distances = np.sqrt(yaw_diff * yaw_diff + pitch_diff * pitch_diff)
    return np.nonzero(distances <= eps_deg)[0]


def _wrap_deg(angle_deg: np.ndarray) -> np.ndarray:
    return (angle_deg + 180.0) % 360.0 - 180.0
