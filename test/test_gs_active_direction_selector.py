import numpy as np

from vlfm.gs_active_perception.direction_selector import DirectionSelector


def _angular_grid() -> tuple[np.ndarray, np.ndarray]:
    yaw_values = np.asarray([-180, -170, -30, -20, -10, 0, 10, 160, 170], dtype=np.float32)
    pitch_values = np.asarray([-10, 0, 10], dtype=np.float32)
    yaw_grid = np.tile(yaw_values[None, :], (pitch_values.size, 1))
    pitch_grid = np.tile(pitch_values[:, None], (1, yaw_values.size))
    return yaw_grid, pitch_grid


def test_no_low_opacity_returns_none() -> None:
    yaw_grid, pitch_grid = _angular_grid()
    opacity = np.ones_like(yaw_grid, dtype=np.float32)
    selector = DirectionSelector(dbscan_eps_deg=8, dbscan_min_samples=2, min_low_opacity_cluster_area=2)

    selection = selector.select(opacity, opacity < 0.3, yaw_grid, pitch_grid)

    assert selection is None


def test_selects_largest_valid_cluster() -> None:
    yaw_grid, pitch_grid = _angular_grid()
    opacity = np.ones_like(yaw_grid, dtype=np.float32)
    low_mask = np.zeros_like(opacity, dtype=bool)
    low_mask[:, 2:6] = True
    low_mask[1, 7:9] = True
    selector = DirectionSelector(dbscan_eps_deg=15, dbscan_min_samples=2, min_low_opacity_cluster_area=4)

    selection = selector.select(opacity, low_mask, yaw_grid, pitch_grid)

    assert selection is not None
    assert selection.cluster_size == 12
    assert -25 <= selection.target_yaw_delta_deg <= -5
    assert -1 <= selection.target_pitch_delta_deg <= 1


def test_filters_noise_and_too_small_clusters() -> None:
    yaw_grid, pitch_grid = _angular_grid()
    opacity = np.ones_like(yaw_grid, dtype=np.float32)
    low_mask = np.zeros_like(opacity, dtype=bool)
    low_mask[0, 0] = True
    low_mask[2, 8] = True
    selector = DirectionSelector(dbscan_eps_deg=5, dbscan_min_samples=2, min_low_opacity_cluster_area=2)

    selection = selector.select(opacity, low_mask, yaw_grid, pitch_grid)

    assert selection is None


def test_clusters_across_yaw_wraparound() -> None:
    yaw_values = np.asarray([-180, -170, 170, 180], dtype=np.float32)
    pitch_values = np.asarray([-5, 5], dtype=np.float32)
    yaw_grid = np.tile(yaw_values[None, :], (pitch_values.size, 1))
    pitch_grid = np.tile(pitch_values[:, None], (1, yaw_values.size))
    opacity = np.ones_like(yaw_grid, dtype=np.float32)
    low_mask = np.ones_like(opacity, dtype=bool)
    selector = DirectionSelector(dbscan_eps_deg=16, dbscan_min_samples=2, min_low_opacity_cluster_area=4)

    selection = selector.select(opacity, low_mask, yaw_grid, pitch_grid)

    assert selection is not None
    assert selection.cluster_size == 8
    assert abs(abs(selection.target_yaw_delta_deg) - 180) < 5
