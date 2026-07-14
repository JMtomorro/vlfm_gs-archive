from __future__ import annotations

import numpy as np

from vlfm.candidate_admission.config import CandidateVerifierConfig
from vlfm.candidate_admission.types import AdmissionVerdict, CandidateObservation, CandidateTrack, CandidateTrackState
from vlfm.candidate_admission.verifiers.oracle import OracleVerifier
from vlfm.mapping.object_point_cloud_map import PreparedObjectCloud


def _obs(overlap):
    points = np.array([[2.0, 0.0, 0.5, 1.0], [2.1, 0.0, 0.5, 1.0], [2.0, 0.1, 0.5, 1.0]])
    xyz = points[:, :3]
    return CandidateObservation(
        step_id=0,
        target_class="chair",
        bbox_xyxy=np.array([0.0, 0.0, 1.0, 1.0]),
        detector_confidence=0.8,
        detector_phrase="chair",
        object_mask=np.ones((4, 4), dtype=np.uint8),
        rgb_crop=None,
        prepared_cloud=PreparedObjectCloud(
            points=points,
            centroid_xyz=np.median(xyz, axis=0),
            extent_xyz=np.max(xyz, axis=0) - np.min(xyz, axis=0),
            point_count=3,
            camera_distance=2.0,
            depth_valid_ratio=1.0,
            within_range_ratio=1.0,
            is_too_offset=False,
        ),
        robot_xy=np.zeros(2),
        camera_yaw=0.0,
        oracle_overlap=overlap,
    )


def _track():
    return CandidateTrack(
        track_id="track_1",
        target_class="chair",
        state=CandidateTrackState.PROVISIONAL,
        first_seen_step=0,
        last_seen_step=0,
    )


def test_oracle_frame_accepts_positive_overlap():
    verifier = OracleVerifier("oracle_frame", CandidateVerifierConfig())
    result = verifier.predict(_track(), _obs(0.2))
    assert result.verdict == AdmissionVerdict.ACCEPT


def test_oracle_frame_rejects_negative_overlap():
    verifier = OracleVerifier("oracle_frame", CandidateVerifierConfig())
    result = verifier.predict(_track(), _obs(0.0))
    assert result.verdict == AdmissionVerdict.REJECT


def test_oracle_track_defers_before_enough_observations():
    verifier = OracleVerifier("oracle_track", CandidateVerifierConfig(oracle_min_observations=2))
    track = _track()
    track.observations.append(_obs(0.0))
    result = verifier.predict(track, _obs(0.0))
    assert result.verdict == AdmissionVerdict.DEFER


def test_oracle_track_accepts_any_positive():
    verifier = OracleVerifier("oracle_track", CandidateVerifierConfig(oracle_min_observations=2))
    track = _track()
    track.observations.append(_obs(0.0))
    track.observations.append(_obs(0.02))
    result = verifier.predict(track, _obs(0.02))
    assert result.verdict == AdmissionVerdict.ACCEPT
