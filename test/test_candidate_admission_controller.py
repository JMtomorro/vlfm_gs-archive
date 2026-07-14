from __future__ import annotations

import numpy as np

from vlfm.candidate_admission.config import CandidateAdmissionConfig
from vlfm.candidate_admission.offline_eval import simulate_track_decisions, simulate_tristate_track_decisions
from vlfm.candidate_admission.controller import CandidateAdmissionController
from vlfm.candidate_admission.types import AdmissionVerdict, CandidateObservation
from vlfm.candidate_admission.verifiers.base import CandidateVerifier, VerifierOutput
from vlfm.mapping.object_point_cloud_map import PreparedObjectCloud


def _observation(step_id: int, overlap: float | None = None) -> CandidateObservation:
    points = np.array([[2.0, 0.0, 0.5, 1.0], [2.1, 0.0, 0.5, 1.0], [2.0, 0.1, 0.5, 1.0]])
    xyz = points[:, :3]
    return CandidateObservation(
        step_id=step_id,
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


class _StaticVerifier(CandidateVerifier):
    def __init__(self, verdict: AdmissionVerdict) -> None:
        self.verdict = verdict

    def predict(self, track, observation):
        return VerifierOutput(0.7, self.verdict, [self.verdict.value])


def test_accept_commits_buffered_clouds():
    controller = CandidateAdmissionController(CandidateAdmissionConfig.from_config({"enabled": True}), _StaticVerifier(AdmissionVerdict.ACCEPT))
    decision = controller.observe(_observation(0))
    assert decision.verdict == AdmissionVerdict.ACCEPT
    assert len(decision.clouds_to_commit) == 1


def test_defer_then_timeout_accepts():
    cfg = CandidateAdmissionConfig.from_config({"enabled": True, "tracking": {"max_defer_steps": 2}})
    controller = CandidateAdmissionController(cfg, _StaticVerifier(AdmissionVerdict.DEFER))
    first = controller.observe(_observation(0))
    second = controller.observe(_observation(1))
    assert first.verdict == AdmissionVerdict.DEFER
    assert second.verdict == AdmissionVerdict.ACCEPT


def test_revoke_clears_active_track():
    acceptor = _StaticVerifier(AdmissionVerdict.ACCEPT)
    controller = CandidateAdmissionController(CandidateAdmissionConfig.from_config({"enabled": True}), acceptor)
    accepted = controller.observe(_observation(0))
    assert accepted.verdict == AdmissionVerdict.ACCEPT
    controller.verifier = _StaticVerifier(AdmissionVerdict.REVOKE)
    revoked = controller.observe(_observation(1))
    assert revoked.verdict == AdmissionVerdict.REVOKE
    assert controller.active_track_id is None


def test_simulate_track_decisions_respects_min_observations_for_accept():
    rows = [
        {
            "scene_id": "scene",
            "episode_id": "0",
            "track_id": "track_1",
            "label": "negative",
            "label_binary": 0,
            "prefix_observation_count": 1,
            "track_total_observations": 2,
        },
        {
            "scene_id": "scene",
            "episode_id": "0",
            "track_id": "track_1",
            "label": "negative",
            "label_binary": 0,
            "prefix_observation_count": 2,
            "track_total_observations": 2,
        },
    ]
    probs = [0.8, 0.04]
    decisions = simulate_track_decisions(
        rows,
        probs,
        accept_threshold=0.5,
        reject_threshold=0.05,
        min_observations_for_accept=2,
        min_observations_for_reject=2,
    )
    assert len(decisions) == 1
    assert decisions[0]["decision"] == "reject"
    assert decisions[0]["decision_observation_count"] == 2


def test_simulate_tristate_track_decisions_respects_min_observations_for_accept():
    rows = [
        {
            "scene_id": "scene",
            "episode_id": "0",
            "track_id": "track_1",
            "label": "negative",
            "label_binary": 0,
            "prefix_observation_count": 1,
            "track_total_observations": 2,
        },
        {
            "scene_id": "scene",
            "episode_id": "0",
            "track_id": "track_1",
            "label": "negative",
            "label_binary": 0,
            "prefix_observation_count": 2,
            "track_total_observations": 2,
        },
    ]
    probs = [
        [0.8, 0.1, 0.1],
        [0.1, 0.1, 0.8],
    ]
    decisions = simulate_tristate_track_decisions(
        rows,
        probs,
        min_observations_for_accept=2,
        min_observations_for_reject=2,
    )
    assert len(decisions) == 1
    assert decisions[0]["decision"] == "reject"
    assert decisions[0]["decision_observation_count"] == 2
