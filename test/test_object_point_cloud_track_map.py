from __future__ import annotations

import numpy as np

from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap, PreparedObjectCloud


def _prepared(
    xy: tuple[float, float] = (2.0, 0.0),
    z: float = 0.5,
    width: float = 0.2,
    range_value: float = 1.0,
) -> PreparedObjectCloud:
    points = np.array(
        [
            [xy[0], xy[1], z, range_value],
            [xy[0] + width, xy[1], z, range_value],
            [xy[0], xy[1] + width, z, range_value],
        ],
        dtype=np.float64,
    )
    xyz = points[:, :3]
    return PreparedObjectCloud(
        points=points,
        centroid_xyz=np.median(xyz, axis=0),
        extent_xyz=np.max(xyz, axis=0) - np.min(xyz, axis=0),
        point_count=len(points),
        camera_distance=float(np.linalg.norm(points[0, :3])),
        depth_valid_ratio=1.0,
        within_range_ratio=float(np.mean(points[:, -1] == 1.0)),
        is_too_offset=False,
    )


def test_prepare_does_not_mutate_map(monkeypatch):
    object_map = ObjectPointCloudMap(erosion_size=1.0)
    local_cloud = np.array([[1.5, 0.0, 0.5], [1.7, 0.1, 0.5]], dtype=np.float64)
    monkeypatch.setattr(object_map, "_extract_object_cloud", lambda *args, **kwargs: local_cloud.copy())
    monkeypatch.setattr("vlfm.mapping.object_point_cloud_map.too_offset", lambda mask: False)

    prepared = object_map.prepare_observation(
        depth_img=np.ones((4, 4), dtype=np.float32),
        object_mask=np.ones((4, 4), dtype=np.uint8),
        tf_camera_to_episodic=np.eye(4, dtype=np.float64),
        min_depth=0.0,
        max_depth=5.0,
        fx=1.0,
        fy=1.0,
    )

    assert prepared is not None
    assert object_map.clouds == {}
    assert object_map.get_track_ids("chair") == []


def test_commit_creates_object_and_track():
    object_map = ObjectPointCloudMap(erosion_size=1.0)
    prepared = _prepared()

    object_map.commit_observation("chair", "track_a", prepared)

    assert object_map.has_object("chair")
    assert object_map.has_track("chair", "track_a")
    np.testing.assert_allclose(object_map.clouds["chair"], prepared.points)


def test_second_commit_appends_same_track():
    object_map = ObjectPointCloudMap(erosion_size=1.0)
    first = _prepared((2.0, 0.0))
    second = _prepared((2.5, 0.1))

    object_map.commit_observation("chair", "track_a", first)
    object_map.commit_observation("chair", "track_a", second)

    assert object_map.get_track_cloud("chair", "track_a").shape[0] == first.points.shape[0] + second.points.shape[0]


def test_two_tracks_same_class_are_separate():
    object_map = ObjectPointCloudMap(erosion_size=1.0)
    first = _prepared((2.0, 0.0))
    second = _prepared((4.0, 0.0))

    object_map.commit_observation("chair", "track_a", first)
    object_map.commit_observation("chair", "track_b", second)

    assert set(object_map.get_track_ids("chair")) == {"track_a", "track_b"}
    np.testing.assert_allclose(object_map.get_track_cloud("chair", "track_a"), first.points)
    np.testing.assert_allclose(object_map.get_track_cloud("chair", "track_b"), second.points)


def test_remove_one_track_preserves_other():
    object_map = ObjectPointCloudMap(erosion_size=1.0)
    first = _prepared((2.0, 0.0))
    second = _prepared((4.0, 0.0))
    object_map.commit_observation("chair", "track_a", first)
    object_map.commit_observation("chair", "track_b", second)

    removed = object_map.remove_track("chair", "track_a")

    assert removed is True
    assert object_map.has_track("chair", "track_b")
    assert not object_map.has_track("chair", "track_a")
    np.testing.assert_allclose(object_map.clouds["chair"], second.points)


def test_remove_last_track_clears_object():
    object_map = ObjectPointCloudMap(erosion_size=1.0)
    object_map.commit_observation("chair", "track_a", _prepared())

    removed = object_map.remove_track("chair", "track_a")

    assert removed is True
    assert not object_map.has_object("chair")
    assert object_map.get_track_ids("chair") == []


def test_reset_clears_all_track_state():
    object_map = ObjectPointCloudMap(erosion_size=1.0)
    object_map.commit_observation("chair", "track_a", _prepared())
    object_map.get_best_track_object("chair", "track_a", np.array([0.0, 0.0]))

    object_map.reset()

    assert object_map.clouds == {}
    assert object_map.get_track_ids("chair") == []
    assert object_map.last_target_coord is None


def test_legacy_update_map_matches_prepare_commit(monkeypatch):
    local_cloud = np.array([[1.5, 0.0, 0.5], [1.7, 0.1, 0.5]], dtype=np.float64)

    def run_via_update_map():
        object_map = ObjectPointCloudMap(erosion_size=1.0)
        monkeypatch.setattr(object_map, "_extract_object_cloud", lambda *args, **kwargs: local_cloud.copy())
        monkeypatch.setattr("vlfm.mapping.object_point_cloud_map.too_offset", lambda mask: False)
        np.random.seed(0)
        object_map.update_map(
            "chair",
            depth_img=np.ones((4, 4), dtype=np.float32),
            object_mask=np.ones((4, 4), dtype=np.uint8),
            tf_camera_to_episodic=np.eye(4, dtype=np.float64),
            min_depth=0.0,
            max_depth=5.0,
            fx=1.0,
            fy=1.0,
        )
        return object_map.clouds["chair"].copy()

    def run_via_prepare_commit():
        object_map = ObjectPointCloudMap(erosion_size=1.0)
        monkeypatch.setattr(object_map, "_extract_object_cloud", lambda *args, **kwargs: local_cloud.copy())
        monkeypatch.setattr("vlfm.mapping.object_point_cloud_map.too_offset", lambda mask: False)
        np.random.seed(0)
        prepared = object_map.prepare_observation(
            depth_img=np.ones((4, 4), dtype=np.float32),
            object_mask=np.ones((4, 4), dtype=np.uint8),
            tf_camera_to_episodic=np.eye(4, dtype=np.float64),
            min_depth=0.0,
            max_depth=5.0,
            fx=1.0,
            fy=1.0,
        )
        assert prepared is not None
        object_map.commit_observation("chair", "legacy", prepared)
        return object_map.clouds["chair"].copy()

    np.testing.assert_allclose(run_via_update_map(), run_via_prepare_commit())


def test_get_best_track_object_is_track_scoped():
    object_map = ObjectPointCloudMap(erosion_size=1.0)
    near_track = _prepared((2.0, 0.0))
    far_track = _prepared((5.0, 0.0))
    object_map.commit_observation("chair", "near", near_track)
    object_map.commit_observation("chair", "far", far_track)

    near_goal = object_map.get_best_track_object("chair", "near", np.array([0.0, 0.0]))
    far_goal = object_map.get_best_track_object("chair", "far", np.array([0.0, 0.0]))

    assert near_goal[0] < far_goal[0]
