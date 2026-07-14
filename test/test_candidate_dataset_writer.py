from __future__ import annotations

from vlfm.candidate_admission.dataset_writer import build_prefix_dataset_rows, derive_prefix_oracle_label


def test_build_prefix_dataset_rows_creates_prefixes_and_outcomes():
    track_rows = [
        {
            "scene_id": "scene_a",
            "episode_id": "1",
            "track_id": "track_00001",
            "target_class": "chair",
            "oracle": {"label": "positive", "max_overlap": 0.2},
            "outcome": {"was_accepted": True, "triggered_navigation": True, "episode_success": True},
        },
        {
            "scene_id": "scene_b",
            "episode_id": "2",
            "track_id": "track_00002",
            "target_class": "chair",
            "oracle": {"label": "negative", "max_overlap": 0.0},
            "outcome": {"was_accepted": False, "triggered_navigation": False, "episode_success": True},
        },
    ]
    observation_rows = [
        {
            "scene_id": "scene_a",
            "episode_id": "1",
            "track_id": "track_00001",
            "step": 0,
            "oracle_overlap": 0.06,
            "detector_confidence": 0.9,
            "mask_area_ratio": 0.2,
            "depth_valid_ratio": 0.8,
            "point_count": 12,
            "camera_distance": 2.0,
            "centroid_xyz": [1.0, 0.0, 0.5],
            "extent_xyz": [0.2, 0.1, 0.1],
            "camera_yaw": 0.0,
            "verdict": "defer",
        },
        {
            "scene_id": "scene_a",
            "episode_id": "1",
            "track_id": "track_00001",
            "step": 1,
            "oracle_overlap": 0.06,
            "detector_confidence": 0.95,
            "mask_area_ratio": 0.25,
            "depth_valid_ratio": 0.85,
            "point_count": 15,
            "camera_distance": 1.8,
            "centroid_xyz": [1.1, 0.0, 0.5],
            "extent_xyz": [0.2, 0.1, 0.1],
            "camera_yaw": 0.2,
            "verdict": "accept",
        },
        {
            "scene_id": "scene_b",
            "episode_id": "2",
            "track_id": "track_00002",
            "step": 0,
            "oracle_overlap": 0.0,
            "detector_confidence": 0.1,
            "mask_area_ratio": 0.05,
            "depth_valid_ratio": 0.1,
            "point_count": 2,
            "camera_distance": 3.0,
            "centroid_xyz": [0.0, 1.0, 0.5],
            "extent_xyz": [0.1, 0.1, 0.1],
            "camera_yaw": 0.0,
            "verdict": "defer",
        },
    ]
    rows, meta = build_prefix_dataset_rows(track_rows=track_rows, observation_rows=observation_rows)
    assert len(rows) == 3
    assert meta["num_tracks"] == 2
    assert meta["label_counts"] == {"positive": 1, "negative": 1}
    positive_final = [row for row in rows if row["track_id"] == "track_00001" and row["is_final_prefix"]]
    assert len(positive_final) == 1
    assert positive_final[0]["prefix_observation_count"] == 2
    assert positive_final[0]["oracle_prefix_label"] == "accept"
    negative = [row for row in rows if row["track_id"] == "track_00002"][0]
    assert negative["outcome_label"] == "recoverable_negative"
    assert negative["oracle_prefix_label"] == "defer"


def test_derive_prefix_oracle_label_matches_oracle_track_policy():
    assert derive_prefix_oracle_label([{"oracle_overlap": 0.0}]) == "defer"
    assert derive_prefix_oracle_label([{"oracle_overlap": 0.0}, {"oracle_overlap": 0.0}]) == "reject"
    assert derive_prefix_oracle_label([{"oracle_overlap": 0.06}, {"oracle_overlap": 0.06}]) == "accept"
