from __future__ import annotations

import numpy as np

from vlfm.candidate_admission.feature_extractor import CandidateFeatureExtractor, FEATURE_NAMES
from vlfm.candidate_admission.types import CandidateObservation, CandidateTrack, CandidateTrackState
from vlfm.mapping.object_point_cloud_map import PreparedObjectCloud


def _prepared(x: float, y: float, distance: float, depth_valid: float, point_count: int) -> PreparedObjectCloud:
    points = np.array(
        [
            [x, y, 0.5, 1.0],
            [x + 0.2, y, 0.5, 1.0],
            [x, y + 0.1, 0.5, 1.0],
        ]
    )
    xyz = points[:, :3]
    return PreparedObjectCloud(
        points=points,
        centroid_xyz=np.median(xyz, axis=0),
        extent_xyz=np.max(xyz, axis=0) - np.min(xyz, axis=0),
        point_count=point_count,
        camera_distance=distance,
        depth_valid_ratio=depth_valid,
        within_range_ratio=1.0,
        is_too_offset=False,
    )


def _observation(step_id: int, x: float, y: float, conf: float, distance: float, depth_valid: float, yaw: float) -> CandidateObservation:
    return CandidateObservation(
        step_id=step_id,
        target_class="chair",
        bbox_xyxy=np.array([0.0, 0.0, 1.0, 1.0]),
        detector_confidence=conf,
        detector_phrase="chair",
        object_mask=np.ones((4, 4), dtype=np.uint8),
        rgb_crop=None,
        prepared_cloud=_prepared(x, y, distance, depth_valid, 3 + step_id),
        robot_xy=np.zeros(2),
        camera_yaw=yaw,
    )


def test_feature_order_and_shape():
    extractor = CandidateFeatureExtractor()
    track = CandidateTrack(
        track_id="track_00001",
        target_class="chair",
        state=CandidateTrackState.PROVISIONAL,
        first_seen_step=0,
        last_seen_step=2,
    )
    observations = [
        _observation(0, 1.0, 1.0, 0.4, 2.0, 0.8, 0.0),
        _observation(1, 1.1, 1.0, 0.8, 2.5, 0.9, np.deg2rad(35.0)),
    ]
    for obs in observations:
        track.observation_count += 1
        track.last_seen_step = obs.step_id
        track.centroid_history.append(obs.prepared_cloud.centroid_xyz.copy())
        track.extent_history.append(obs.prepared_cloud.extent_xyz.copy())
        track.detector_history.append(float(obs.detector_confidence))
        track.mask_area_history.append(float(np.mean(obs.object_mask > 0)))
        track.depth_valid_history.append(obs.prepared_cloud.depth_valid_ratio)
        track.yaw_history.append(obs.camera_yaw)
        track.observations.append(obs)

    vector = extractor.extract(track)
    assert vector.shape == (len(FEATURE_NAMES),)
    feature_map = extractor.feature_dict(track)
    assert set(feature_map) == set(FEATURE_NAMES)
    assert np.isclose(feature_map["detector_mean"], 0.6)
    assert np.isclose(feature_map["detector_last"], 0.8)
    assert np.isclose(feature_map["detector_delta"], 0.4)
    assert np.isclose(feature_map["depth_valid_min"], 0.8)
    assert np.isclose(feature_map["camera_distance_last"], 2.5)
    assert np.isclose(feature_map["camera_distance_delta"], 0.5)
    assert np.isclose(feature_map["observation_count"], 2.0)


def test_extract_from_observation_rows_matches_runtime_track():
    extractor = CandidateFeatureExtractor()
    rows = [
        {
            "step": 0,
            "detector_confidence": 0.4,
            "mask_area_ratio": 1.0,
            "depth_valid_ratio": 0.8,
            "point_count": 3,
            "camera_distance": 2.0,
            "centroid_xyz": [1.0, 1.0, 0.5],
            "extent_xyz": [0.2, 0.1, 0.0],
            "camera_yaw": 0.0,
        },
        {
            "step": 1,
            "detector_confidence": 0.8,
            "mask_area_ratio": 1.0,
            "depth_valid_ratio": 0.9,
            "point_count": 4,
            "camera_distance": 2.5,
            "centroid_xyz": [1.1, 1.0, 0.5],
            "extent_xyz": [0.2, 0.1, 0.0],
            "camera_yaw": np.deg2rad(35.0),
        },
    ]
    feature_map = extractor.feature_dict_from_observation_rows(rows)
    assert np.isclose(feature_map["point_count_min"], 3.0)
    assert np.isclose(feature_map["point_count_last"], 4.0)
    assert np.isclose(feature_map["point_count_delta"], 1.0)
    assert np.isclose(feature_map["camera_distance_mean"], 2.25)
    assert np.isclose(feature_map["mask_area_delta"], 0.0)
    assert np.isclose(feature_map["distinct_yaw_bins"], 2.0)
