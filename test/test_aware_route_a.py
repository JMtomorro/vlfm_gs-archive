"""Unit tests for AWARE-VLFM Route A target commitment."""

from __future__ import annotations

import numpy as np

from vlfm.aware.evidence_workers.target_verification_worker import (
    TargetVerificationWorker,
    evaluate_geometry,
)
from vlfm.aware.hard_constraints import HardSafetyConstraints
from vlfm.aware.patch_arbitrator import TCPArbitrator
from vlfm.aware.patches import TargetCommitmentPatch, TCPTransition
from vlfm.aware.target_commitment_policy import TargetCommitmentPolicy
from vlfm.aware.target_hypothesis_memory import (
    HypothesisState,
    TargetHypothesisConfig,
    TargetHypothesisMemory,
)


def _plausible_cloud(n: int = 80) -> np.ndarray:
    rng = np.random.RandomState(0)
    xy = rng.randn(n, 2) * 0.2
    z = rng.uniform(0.2, 1.0, size=(n, 1))
    flag = np.ones((n, 1))
    return np.concatenate([xy, z, flag], axis=1)


def test_single_detection_stays_pending_no_navigate():
    cfg = TargetHypothesisConfig(enabled=True, min_detections_for_soft_commit=2)
    mem = TargetHypothesisMemory(cfg)
    policy = TargetCommitmentPolicy(mem)
    policy.on_detection(
        target_class="tv",
        centroid_xy=np.array([1.0, 2.0]),
        step_id=10,
        detector_confidence=0.8,
        geometry_confidence=0.7,
    )
    goal, info = policy.get_nav_goal(
        target_class="tv",
        robot_xy=np.array([0.0, 0.0]),
        legacy_goal=np.array([1.0, 2.0]),
        step_id=10,
    )
    assert goal is None
    assert info["blocked_false_positive_candidate"] is True
    hyp = mem.get_active("tv")
    assert hyp is not None
    assert hyp.state in (HypothesisState.PENDING, HypothesisState.WEAK_HINT, HypothesisState.SOFT_COMMIT)


def test_multi_frame_soft_commit_allows_navigate_blocks_stop():
    cfg = TargetHypothesisConfig(
        enabled=True,
        min_detections_for_soft_commit=2,
        min_confidence_for_navigate=0.4,
        min_confidence_for_stop=0.9,
        soft_commit_stop_radius_scale=0.5,
    )
    mem = TargetHypothesisMemory(cfg)
    policy = TargetCommitmentPolicy(mem)
    for step in (10, 11, 12):
        policy.on_detection(
            target_class="chair",
            centroid_xy=np.array([1.0, 0.0]),
            step_id=step,
            detector_confidence=0.85,
            geometry_confidence=0.8,
        )
        cloud = _plausible_cloud()
        policy.verify_and_arbitrate(
            target_class="chair",
            cloud=cloud,
            step_id=step,
            robot_xy=np.array([0.0, 0.0]),
            currently_visible=True,
            strong_visual_positive=True,
        )
    goal, info = policy.get_nav_goal(
        target_class="chair",
        robot_xy=np.array([0.0, 0.0]),
        legacy_goal=np.array([1.0, 0.0]),
        step_id=12,
    )
    assert goal is not None
    assert info["navigate_allowed"] is True
    # Soft/verified navigate ok, but STOP at large rho should fail high bar
    assert policy.allow_stop("chair", rho=0.8, stop_radius=0.9) is False


def test_bad_geometry_rejects_or_blocks():
    cfg = TargetHypothesisConfig(enabled=True, geometry_min_points=30)
    mem = TargetHypothesisMemory(cfg)
    policy = TargetCommitmentPolicy(mem)
    policy.on_detection(
        target_class="bed",
        centroid_xy=np.array([2.0, 2.0]),
        step_id=5,
        detector_confidence=0.5,
        geometry_confidence=0.1,
    )
    # Tiny degenerate cloud
    cloud = np.array([[2.0, 2.0, 0.01, 0.3]] * 5, dtype=np.float64)
    patch = policy.verify_and_arbitrate(
        target_class="bed",
        cloud=cloud,
        step_id=5,
        robot_xy=np.array([0.0, 0.0]),
        currently_visible=False,
        strong_visual_positive=False,
    )
    assert patch is not None
    hyp = mem.get_active("bed")
    # Either rejected or still not navigable
    goal, _ = policy.get_nav_goal(
        target_class="bed",
        robot_xy=np.array([0.0, 0.0]),
        legacy_goal=np.array([2.0, 2.0]),
        step_id=5,
    )
    assert goal is None
    if hyp is not None:
        assert hyp.state != HypothesisState.VERIFIED


def test_hard_constraints_block_stop_payload():
    hard = HardSafetyConstraints()
    patch = TargetCommitmentPatch(
        patch_id="tcp_x",
        source_step=1,
        created_step=1,
        hypothesis_id="h1",
        transition=TCPTransition.VERIFY,
        payload={"trigger_stop": True},
    )
    result = hard.check(patch, current_step=1)
    assert result.ok is False
    assert "patch_cannot_trigger_stop_or_action" in result.reasons


def test_stale_patch_weak_merge_or_reject():
    cfg = TargetHypothesisConfig(enabled=True, tcp_ttl_steps=5)
    mem = TargetHypothesisMemory(cfg)
    mem.observe_detection(
        target_class="tv",
        centroid_xy=np.array([1.0, 1.0]),
        step_id=1,
        detector_confidence=0.7,
        geometry_confidence=0.7,
    )
    hyp = mem.get_active("tv")
    assert hyp is not None
    arb = TCPArbitrator(mem)
    patch = TargetCommitmentPatch(
        patch_id="tcp_old",
        source_step=1,
        created_step=1,
        valid_until_step=6,
        hypothesis_id=hyp.hypothesis_id,
        transition=TCPTransition.VERIFY,
        verification_confidence=0.9,
        quality=0.9,
        source_pose=[1.0, 1.0],
    )
    decision = arb.arbitrate(patch, current_step=20, robot_xy=np.array([1.0, 1.0]))
    assert decision.result.value in ("reject", "weak_merge")


def test_evaluate_geometry_scores_plausible_cloud():
    cfg = TargetHypothesisConfig()
    geom = evaluate_geometry(_plausible_cloud(100), cfg)
    assert geom.score >= 0.5
    assert geom.num_points == 100


def test_pending_timeout_rejects():
    cfg = TargetHypothesisConfig(enabled=True, max_pending_steps=3)
    mem = TargetHypothesisMemory(cfg)
    mem.observe_detection(
        target_class="toilet",
        centroid_xy=np.array([0.5, 0.5]),
        step_id=1,
        detector_confidence=0.5,
        geometry_confidence=0.5,
    )
    for step in range(2, 8):
        mem.tick(step)
    hyp = mem.get_active("toilet")
    # Active may still point to rejected hyp; state should be rejected
    assert hyp is not None
    assert hyp.state == HypothesisState.REJECTED


def test_worker_builds_verify_on_strong_evidence():
    cfg = TargetHypothesisConfig(
        enabled=True,
        min_detections_for_soft_commit=2,
        min_confidence_for_verify=0.55,
        min_confidence_for_navigate=0.4,
    )
    mem = TargetHypothesisMemory(cfg)
    for step in (1, 2, 3):
        mem.observe_detection(
            target_class="couch",
            centroid_xy=np.array([1.0, 0.0]),
            step_id=step,
            detector_confidence=0.9,
            geometry_confidence=0.85,
        )
    hyp = mem.get_active("couch")
    assert hyp is not None
    worker = TargetVerificationWorker(cfg)
    patch = worker.build_patch(
        hyp,
        cloud=_plausible_cloud(120),
        step_id=3,
        robot_xy=np.array([0.0, 0.0]),
        currently_visible=True,
    )
    assert patch.transition in (TCPTransition.VERIFY, TCPTransition.SOFT_COMMIT)
    assert patch.verification_confidence >= 0.4
