#!/usr/bin/env python3
"""Standalone Route A checks (no pytest dependency)."""

from typing import Optional

import numpy as np

from vlfm.aware.evidence_workers.rgb_semantic_worker import RGBSemanticWorker
from vlfm.aware.evidence_workers.target_verification_worker import (
    TargetVerificationWorker,
    evaluate_geometry,
)
from vlfm.aware.hard_constraints import HardSafetyConstraints
from vlfm.aware.patch_arbitrator import TCPArbitrator
from vlfm.aware.patches import TargetCommitmentPatch, TCPTransition
from vlfm.aware.rgb_history_buffer import RGBHistoryBuffer, crop_from_bbox
from vlfm.aware.slow_queue import SlowEvidenceQueue
from vlfm.aware.target_commitment_policy import TargetCommitmentPolicy
from vlfm.aware.target_hypothesis_memory import (
    HypothesisState,
    TargetHypothesis,
    TargetHypothesisConfig,
    TargetHypothesisMemory,
)


class FakeITM:
    """Deterministic ITM stub: returns fixed cosine for prompt matching."""

    def __init__(self, score: float = 0.35) -> None:
        self.score = score
        self.calls = 0

    def cosine(self, image: np.ndarray, prompt: str) -> float:
        self.calls += 1
        _ = image, prompt
        return float(self.score)


def plausible(n: int = 80) -> np.ndarray:
    rng = np.random.RandomState(0)
    xy = rng.randn(n, 2) * 0.2
    z = rng.uniform(0.2, 1.0, size=(n, 1))
    flag = np.ones((n, 1))
    return np.concatenate([xy, z, flag], axis=1)


def _policy(cfg: TargetHypothesisConfig, **kwargs: object) -> TargetCommitmentPolicy:
    mem = TargetHypothesisMemory(cfg)
    # Unit tests default to immediate delivery unless delay is under test.
    kwargs.setdefault("delay_steps", 0)
    kwargs.setdefault("use_semantic", False)
    return TargetCommitmentPolicy(mem, **kwargs)  # type: ignore[arg-type]


def t_single_pending() -> None:
    cfg = TargetHypothesisConfig(enabled=True, min_detections_for_soft_commit=2)
    policy = _policy(cfg)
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
    assert goal is None, goal
    assert info["blocked_false_positive_candidate"] is True


def t_soft_commit_nav() -> None:
    cfg = TargetHypothesisConfig(
        enabled=True,
        min_detections_for_soft_commit=2,
        min_confidence_for_navigate=0.4,
        min_confidence_for_stop=0.9,
        soft_commit_stop_radius_scale=0.5,
    )
    policy = _policy(cfg)
    for step in (10, 11, 12):
        policy.on_detection(
            target_class="chair",
            centroid_xy=np.array([1.0, 0.0]),
            step_id=step,
            detector_confidence=0.85,
            geometry_confidence=0.8,
        )
        policy.verify_and_arbitrate(
            target_class="chair",
            cloud=plausible(),
            step_id=step,
            robot_xy=np.array([0.0, 0.0]),
            currently_visible=True,
            strong_visual_positive=True,
        )
    hyp = policy._memory.get_active("chair")
    assert hyp is not None
    assert hyp.state in (HypothesisState.SOFT_COMMIT, HypothesisState.VERIFIED), hyp.state
    goal, info = policy.get_nav_goal(
        target_class="chair",
        robot_xy=np.array([0.0, 0.0]),
        legacy_goal=np.array([1.0, 0.0]),
        step_id=12,
    )
    assert goal is not None, info
    assert info["navigate_allowed"] is True
    assert policy.allow_stop("chair", rho=0.8, stop_radius=0.9) is False


def t_no_auto_soft_commit() -> None:
    """Detections alone must not unlock navigate; TCP is required."""
    cfg = TargetHypothesisConfig(
        enabled=True,
        min_detections_for_soft_commit=2,
        min_confidence_for_navigate=0.4,
    )
    mem = TargetHypothesisMemory(cfg)
    for step in (1, 2, 3, 4, 5):
        mem.observe_detection(
            target_class="tv",
            centroid_xy=np.array([1.0, 0.0]),
            step_id=step,
            detector_confidence=0.9,
            geometry_confidence=0.9,
        )
    hyp = mem.get_active("tv")
    assert hyp is not None
    assert hyp.state == HypothesisState.PENDING, hyp.state
    assert mem.should_navigate("tv") is False


def t_delayed_semantic_reject() -> None:
    """Low semantic score enqueued now, applied after delay → REJECT."""
    cfg = TargetHypothesisConfig(
        enabled=True,
        min_detections_for_soft_commit=2,
        min_confidence_for_navigate=0.4,
        tcp_ttl_steps=20,
    )
    mem = TargetHypothesisMemory(cfg)
    itm = FakeITM(score=0.05)
    policy = TargetCommitmentPolicy(mem, delay_steps=2, use_semantic=True, itm_client=itm)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[10:50, 10:50] = 180
    for step in (1, 2, 3):
        policy.push_rgb(
            step_id=step,
            rgb=rgb,
            robot_xy=np.array([0.0, 0.0]),
            crop=rgb[10:50, 10:50],
            detector_confidence=0.8,
        )
        policy.on_detection(
            target_class="tv",
            centroid_xy=np.array([1.0, 0.0]),
            step_id=step,
            detector_confidence=0.8,
            geometry_confidence=0.8,
        )
    assert mem.get_active("tv").state == HypothesisState.PENDING  # type: ignore[union-attr]
    policy.enqueue_verification(
        target_class="tv",
        cloud=plausible(100),
        step_id=3,
        robot_xy=np.array([0.0, 0.0]),
        currently_visible=True,
    )
    assert policy._queue.pending_count() >= 1
    applied = policy.drain_and_arbitrate(
        step_id=5,
        robot_xy=np.array([0.0, 0.0]),
        strong_visual_positive=False,
    )
    assert len(applied) >= 1
    assert applied[-1]["transition"] == TCPTransition.REJECT.value
    assert applied[-1]["arbitration_result"] == "accept"
    hyp = mem.get_active("tv")
    assert hyp is not None
    assert hyp.state == HypothesisState.REJECTED, hyp.state
    goal, info = policy.get_nav_goal(
        target_class="tv",
        robot_xy=np.array([0.0, 0.0]),
        legacy_goal=np.array([1.0, 0.0]),
        step_id=5,
    )
    assert goal is None
    assert info["navigate_allowed"] is False


def t_bad_geom() -> None:
    cfg = TargetHypothesisConfig(enabled=True, geometry_min_points=30)
    policy = _policy(cfg)
    policy.on_detection(
        target_class="bed",
        centroid_xy=np.array([2.0, 2.0]),
        step_id=5,
        detector_confidence=0.5,
        geometry_confidence=0.1,
    )
    cloud = np.array([[2.0, 2.0, 0.01, 0.3]] * 5, dtype=np.float64)
    policy.verify_and_arbitrate(
        target_class="bed",
        cloud=cloud,
        step_id=5,
        robot_xy=np.array([0.0, 0.0]),
        currently_visible=False,
        strong_visual_positive=False,
    )
    goal, _ = policy.get_nav_goal(
        target_class="bed",
        robot_xy=np.array([0.0, 0.0]),
        legacy_goal=np.array([2.0, 2.0]),
        step_id=5,
    )
    assert goal is None


def t_hard_stop() -> None:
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


def t_stale() -> None:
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
    assert decision.result.value in ("reject", "weak_merge"), decision


def t_geom_score() -> None:
    geom = evaluate_geometry(plausible(100), TargetHypothesisConfig())
    assert geom.score >= 0.5, geom


def t_timeout() -> None:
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
    assert hyp is not None
    assert hyp.state == HypothesisState.REJECTED, hyp.state


def t_worker_verify() -> None:
    cfg = TargetHypothesisConfig(
        enabled=True,
        min_detections_for_soft_commit=2,
        min_confidence_for_verify=0.55,
        min_confidence_for_navigate=0.4,
        medium_detector_conf=0.45,
    )
    mem = TargetHypothesisMemory(cfg)
    for step in (1, 2, 3, 4):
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
        cloud=plausible(120),
        step_id=4,
        robot_xy=np.array([0.0, 0.0]),
        currently_visible=True,
    )
    assert patch.transition in (TCPTransition.VERIFY, TCPTransition.SOFT_COMMIT), patch.transition
    patch2 = worker.build_patch(
        hyp,
        cloud=plausible(120),
        step_id=4,
        robot_xy=np.array([0.0, 0.0]),
        currently_visible=False,
    )
    assert patch2.transition != TCPTransition.VERIFY, patch2.transition


def t_semantic_reject() -> None:
    """Low ITM score should produce REJECT even with decent geometry."""
    cfg = TargetHypothesisConfig(enabled=True, min_detections_for_soft_commit=2)
    mem = TargetHypothesisMemory(cfg)
    for step in (1, 2):
        mem.observe_detection(
            target_class="tv",
            centroid_xy=np.array([1.0, 0.0]),
            step_id=step,
            detector_confidence=0.8,
            geometry_confidence=0.8,
        )
    hyp = mem.get_active("tv")
    assert hyp is not None
    worker = TargetVerificationWorker(cfg)
    patch = worker.build_patch(
        hyp,
        cloud=plausible(100),
        step_id=2,
        robot_xy=np.array([0.0, 0.0]),
        currently_visible=True,
        semantic_score=0.05,
        semantic_reasons=["semantic_reject"],
        semantic_consistency=0.8,
    )
    assert patch.transition == TCPTransition.REJECT, patch.transition
    assert "semantic_reject_tcp" in patch.reason_codes


def t_rgb_semantic_worker() -> None:
    buf = RGBHistoryBuffer(maxlen=5)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    rgb[16:48, 16:48] = 200
    crop = crop_from_bbox(rgb, np.array([16, 16, 48, 48]))
    for step in range(3):
        buf.push(step_id=step, rgb=rgb, robot_xy=np.array([0.0, 0.0]), crop=crop, detector_confidence=0.7)
    itm = FakeITM(score=0.05)
    worker = RGBSemanticWorker(itm, reject_below=0.12)
    ev = worker.evaluate(buf, "tv", max_frames=3)
    assert itm.calls == 3
    assert "semantic_reject" in ev.reasons
    assert ev.score < 0.15


def t_delayed_tcp() -> None:
    """TCP is built at step 10 but only applied after delay_steps."""
    cfg = TargetHypothesisConfig(
        enabled=True,
        min_detections_for_soft_commit=2,
        min_confidence_for_navigate=0.4,
        tcp_ttl_steps=20,
    )
    mem = TargetHypothesisMemory(cfg)
    policy = TargetCommitmentPolicy(mem, delay_steps=3, use_semantic=False)
    for step in (8, 9, 10):
        policy.on_detection(
            target_class="chair",
            centroid_xy=np.array([1.0, 0.0]),
            step_id=step,
            detector_confidence=0.9,
            geometry_confidence=0.85,
        )
    # Enqueue at step 10; should not apply yet.
    info = policy.verify_and_arbitrate(
        target_class="chair",
        cloud=plausible(100),
        step_id=10,
        robot_xy=np.array([0.0, 0.0]),
        currently_visible=True,
        strong_visual_positive=True,
    )
    assert info is not None
    assert info.get("queued") is True
    # Not yet delivered: no arbitration_result on the enqueue response.
    assert not info.get("arbitration_result")
    assert policy._queue.pending_count() >= 1
    # Observation path may already soft_commit; delay only gates TCP arbitration.
    assert mem.get_active("chair") is not None

    # Not ready before deliver_step.
    early = policy.drain_and_arbitrate(
        step_id=12,
        robot_xy=np.array([0.0, 0.0]),
        strong_visual_positive=True,
    )
    assert early == []

    # Drain at step 13 (=10+3).
    applied = policy.drain_and_arbitrate(
        step_id=13,
        robot_xy=np.array([0.0, 0.0]),
        strong_visual_positive=True,
    )
    assert len(applied) >= 1, applied
    assert applied[-1].get("arbitration_result") == "accept"
    assert applied[-1].get("delay_age") == 3
    assert applied[-1].get("applied") is True
    hyp2 = mem.get_active("chair")
    assert hyp2 is not None
    assert hyp2.state in (HypothesisState.SOFT_COMMIT, HypothesisState.VERIFIED), hyp2.state
    assert policy._queue.summary()["delivered"] >= 1


def _soft_commit_hyp(
    mem: TargetHypothesisMemory,
    *,
    target: str = "bed",
    confidence: float = 0.80,
    semantic: Optional[float] = 0.35,
) -> TargetHypothesis:
    mem.observe_detection(
        target_class=target,
        centroid_xy=np.array([1.0, 0.0]),
        step_id=1,
        detector_confidence=0.9,
        geometry_confidence=0.85,
    )
    hyp = mem.get_active(target)
    assert hyp is not None
    hyp.state = HypothesisState.SOFT_COMMIT
    hyp.confidence = confidence
    hyp.verification_score = 0.65
    if semantic is not None:
        hyp.metadata["semantic_score"] = semantic
    return hyp


def t_soft_stop_near() -> None:
    """soft_commit at rho=0.25 with good conf should allow formal STOP."""
    cfg = TargetHypothesisConfig(
        enabled=True,
        min_confidence_for_navigate=0.55,
        min_confidence_for_stop=0.75,
        soft_commit_force_stop_rho=0.30,
    )
    mem = TargetHypothesisMemory(cfg)
    _soft_commit_hyp(mem, confidence=0.80, semantic=0.35)
    assert mem.allow_stop("bed", rho=0.25, stop_radius=0.9) is True


def t_soft_stop_far() -> None:
    cfg = TargetHypothesisConfig(enabled=True, min_confidence_for_stop=0.75)
    mem = TargetHypothesisMemory(cfg)
    _soft_commit_hyp(mem, confidence=0.80)
    assert mem.allow_stop("bed", rho=0.80, stop_radius=0.9) is False


def t_soft_stop_pending() -> None:
    cfg = TargetHypothesisConfig(enabled=True)
    mem = TargetHypothesisMemory(cfg)
    mem.observe_detection(
        target_class="bed",
        centroid_xy=np.array([1.0, 0.0]),
        step_id=1,
        detector_confidence=0.9,
        geometry_confidence=0.85,
    )
    hyp = mem.get_active("bed")
    assert hyp is not None
    hyp.state = HypothesisState.PENDING
    hyp.confidence = 0.9
    assert mem.allow_stop("bed", rho=0.20, stop_radius=0.9) is False


def t_soft_stop_semantic_block() -> None:
    """Low semantic score blocks soft_commit STOP even when very close."""
    cfg = TargetHypothesisConfig(enabled=True, soft_commit_force_stop_rho=0.30)
    mem = TargetHypothesisMemory(cfg)
    _soft_commit_hyp(mem, confidence=0.80, semantic=0.10)
    assert mem.allow_stop("bed", rho=0.20, stop_radius=0.9) is False


def t_soft_stop_force_rho() -> None:
    """Force-stop branch: rho < 0.30 and conf >= navigate threshold."""
    cfg = TargetHypothesisConfig(
        enabled=True,
        min_confidence_for_navigate=0.55,
        min_confidence_for_stop=0.90,
        soft_commit_force_stop_rho=0.30,
    )
    mem = TargetHypothesisMemory(cfg)
    _soft_commit_hyp(mem, confidence=0.60, semantic=0.25)
    # conf below stop bar but above navigate; rho in force zone.
    assert mem.allow_stop("bed", rho=0.25, stop_radius=0.9) is True


def t_slow_queue_unit() -> None:
    q = SlowEvidenceQueue(delay_steps=2)
    patch = TargetCommitmentPatch(
        patch_id="p1",
        source_step=1,
        created_step=1,
        hypothesis_id="h",
        transition=TCPTransition.SOFT_COMMIT,
    )
    q.enqueue(patch, current_step=5)
    assert q.pop_ready(5) == []
    assert q.pop_ready(6) == []
    ready = q.pop_ready(7)
    assert len(ready) == 1 and ready[0].patch_id == "p1"


def main() -> None:
    tests = [
        ("single_pending", t_single_pending),
        ("soft_commit_nav", t_soft_commit_nav),
        ("no_auto_soft_commit", t_no_auto_soft_commit),
        ("bad_geom", t_bad_geom),
        ("hard_stop", t_hard_stop),
        ("stale", t_stale),
        ("geom_score", t_geom_score),
        ("timeout", t_timeout),
        ("worker_verify", t_worker_verify),
        ("semantic_reject", t_semantic_reject),
        ("rgb_semantic_worker", t_rgb_semantic_worker),
        ("delayed_tcp", t_delayed_tcp),
        ("delayed_semantic_reject", t_delayed_semantic_reject),
        ("soft_stop_near", t_soft_stop_near),
        ("soft_stop_far", t_soft_stop_far),
        ("soft_stop_pending", t_soft_stop_pending),
        ("soft_stop_semantic_block", t_soft_stop_semantic_block),
        ("soft_stop_force_rho", t_soft_stop_force_rho),
        ("slow_queue_unit", t_slow_queue_unit),
    ]
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:
            failures.append(name)
            print(f"FAIL {name}: {exc}")
            traceback.print_exc()
    print(f"TOTAL_FAIL {len(failures)}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
