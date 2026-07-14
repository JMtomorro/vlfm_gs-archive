from __future__ import annotations

import numpy as np

from vlfm.candidate_admission.config import CandidateTrackingConfig
from vlfm.candidate_admission.track_manager import CandidateTrackManager
from vlfm.candidate_admission.types import CandidateObservation, CandidateTrackState
from vlfm.mapping.object_point_cloud_map import PreparedObjectCloud


def _obs(
    step_id: int,
    xy: tuple[float, float],
    yaw: float = 0.0,
    conf: float = 0.5,
    target_class: str = "chair",
) -> CandidateObservation:
    points = np.array(
        [
            [xy[0], xy[1], 0.5, 1.0],
            [xy[0] + 0.1, xy[1], 0.5, 1.0],
            [xy[0], xy[1] + 0.1, 0.5, 1.0],
        ]
    )
    xyz = points[:, :3]
    prepared = PreparedObjectCloud(
        points=points,
        centroid_xyz=np.median(xyz, axis=0),
        extent_xyz=np.max(xyz, axis=0) - np.min(xyz, axis=0),
        point_count=len(points),
        camera_distance=2.0,
        depth_valid_ratio=1.0,
        within_range_ratio=1.0,
        is_too_offset=False,
    )
    return CandidateObservation(
        step_id=step_id,
        target_class=target_class,
        bbox_xyxy=np.array([0.0, 0.0, 1.0, 1.0]),
        detector_confidence=conf,
        detector_phrase=target_class,
        object_mask=np.ones((4, 4), dtype=np.uint8),
        rgb_crop=None,
        prepared_cloud=prepared,
        robot_xy=np.zeros(2),
        camera_yaw=yaw,
    )


def test_first_observation_creates_track():
    mgr = CandidateTrackManager(CandidateTrackingConfig())
    track, created = mgr.associate_or_create(_obs(0, (1.0, 1.0)))
    assert created is True
    assert track.track_id.startswith("track_")


def test_nearby_observation_matches_track():
    mgr = CandidateTrackManager(CandidateTrackingConfig())
    first, _ = mgr.associate_or_create(_obs(0, (1.0, 1.0)))
    mgr.update_track(first, _obs(0, (1.0, 1.0)))
    second, created = mgr.associate_or_create(_obs(1, (1.1, 1.0)))
    assert created is False
    assert second.track_id == first.track_id


def test_far_observation_creates_new_track():
    mgr = CandidateTrackManager(CandidateTrackingConfig())
    first, _ = mgr.associate_or_create(_obs(0, (1.0, 1.0)))
    mgr.update_track(first, _obs(0, (1.0, 1.0)))
    second, created = mgr.associate_or_create(_obs(1, (4.0, 4.0)))
    assert created is True
    assert second.track_id != first.track_id


def test_stale_track_not_matched():
    mgr = CandidateTrackManager(CandidateTrackingConfig(max_track_age_steps=1))
    first, _ = mgr.associate_or_create(_obs(0, (1.0, 1.0)))
    mgr.update_track(first, _obs(0, (1.0, 1.0)))
    mgr.expire_stale(3)
    second, created = mgr.associate_or_create(_obs(3, (1.0, 1.0)))
    assert created is True
    assert second.track_id != first.track_id


def test_same_step_one_to_one_matching():
    mgr = CandidateTrackManager(CandidateTrackingConfig())
    first, _ = mgr.associate_or_create(_obs(0, (1.0, 1.0)))
    mgr.update_track(first, _obs(0, (1.0, 1.0)))
    second, created = mgr.associate_or_create(_obs(1, (1.05, 1.0)))
    mgr.update_track(second, _obs(1, (1.05, 1.0)))
    third, created2 = mgr.associate_or_create(_obs(1, (1.08, 1.0)))
    assert created is False
    assert created2 is True
    assert third.track_id != first.track_id


def test_rejected_region_blocks_repeat():
    mgr = CandidateTrackManager(CandidateTrackingConfig())
    track, _ = mgr.associate_or_create(_obs(0, (1.0, 1.0), conf=0.5))
    mgr.update_track(track, _obs(0, (1.0, 1.0), conf=0.5))
    mgr.mark_rejected(track, 0)
    blocked, created = mgr.associate_or_create(_obs(1, (1.1, 1.0), conf=0.5))
    assert created is True
    assert "blocked_region:rejected" in blocked.reason_codes


def test_large_view_change_reopens_candidate():
    mgr = CandidateTrackManager(CandidateTrackingConfig(reopen_yaw_delta_deg=10.0))
    track, _ = mgr.associate_or_create(_obs(0, (1.0, 1.0), yaw=0.0, conf=0.5))
    mgr.update_track(track, _obs(0, (1.0, 1.0), yaw=0.0, conf=0.5))
    mgr.mark_rejected(track, 0)
    reopened, created = mgr.associate_or_create(_obs(1, (1.1, 1.0), yaw=np.deg2rad(25.0), conf=0.5))
    assert created is True
    assert reopened.reason_codes == []


def test_reset_clears_tracks_and_regions():
    mgr = CandidateTrackManager(CandidateTrackingConfig())
    track, _ = mgr.associate_or_create(_obs(0, (1.0, 1.0)))
    mgr.update_track(track, _obs(0, (1.0, 1.0)))
    mgr.mark_rejected(track, 0)
    mgr.reset()
    assert mgr.all_tracks() == []
