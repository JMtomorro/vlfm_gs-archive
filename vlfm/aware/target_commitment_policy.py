"""Graded target commitment policy for AWARE-VLFM Route A."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from vlfm.aware.decision_impact_logger import DecisionImpactLogger
from vlfm.aware.evidence_workers.rgb_semantic_worker import RGBSemanticWorker, SemanticEvidence
from vlfm.aware.evidence_workers.target_verification_worker import TargetVerificationWorker
from vlfm.aware.patch_arbitrator import TCPArbitrator
from vlfm.aware.rgb_history_buffer import RGBHistoryBuffer
from vlfm.aware.slow_queue import SlowEvidenceQueue
from vlfm.aware.target_hypothesis_memory import TargetHypothesisMemory


class TargetCommitmentPolicy:
    """Decides whether ObjectNav should enter navigate / STOP under Route A."""

    def __init__(
        self,
        memory: TargetHypothesisMemory,
        *,
        itm_client: Any = None,
        delay_steps: int = 3,
        use_semantic: bool = True,
    ) -> None:
        self._memory = memory
        self._worker = TargetVerificationWorker(memory.cfg)
        self._arbitrator = TCPArbitrator(memory)
        self._impact = DecisionImpactLogger()
        self._rgb_buffer = RGBHistoryBuffer(maxlen=12)
        self._semantic = RGBSemanticWorker(itm_client)
        self._queue = SlowEvidenceQueue(delay_steps=delay_steps)
        self._use_semantic = use_semantic
        self._last_patch: Optional[Dict[str, Any]] = None
        self._last_semantic: Optional[Dict[str, Any]] = None
        self._applied_this_step: List[Dict[str, Any]] = []

    def set_itm(self, itm_client: Any) -> None:
        self._semantic.set_itm(itm_client)

    def reset(self) -> None:
        self._arbitrator.reset()
        self._impact.reset()
        self._rgb_buffer.reset()
        self._queue.reset()
        self._last_patch = None
        self._last_semantic = None
        self._applied_this_step = []

    def push_rgb(
        self,
        *,
        step_id: int,
        rgb: np.ndarray,
        robot_xy: np.ndarray,
        crop: Optional[np.ndarray] = None,
        detector_confidence: float = 0.0,
    ) -> None:
        self._rgb_buffer.push(
            step_id=step_id,
            rgb=rgb,
            robot_xy=robot_xy,
            crop=crop,
            detector_confidence=detector_confidence,
        )

    def on_detection(
        self,
        *,
        target_class: str,
        centroid_xy: np.ndarray,
        step_id: int,
        detector_confidence: float,
        geometry_confidence: float = 0.5,
    ) -> None:
        self._memory.observe_detection(
            target_class=target_class,
            centroid_xy=centroid_xy,
            step_id=step_id,
            detector_confidence=detector_confidence,
            geometry_confidence=geometry_confidence,
        )

    def enqueue_verification(
        self,
        *,
        target_class: str,
        cloud: Optional[np.ndarray],
        step_id: int,
        robot_xy: np.ndarray,
        currently_visible: bool,
    ) -> Optional[Dict[str, Any]]:
        """Build TCP now, but deliver after simulated delay."""
        hyp = self._memory.get_active(target_class)
        if hyp is None:
            return None

        semantic: Optional[SemanticEvidence] = None
        if self._use_semantic and len(self._rgb_buffer) > 0:
            semantic = self._semantic.evaluate(self._rgb_buffer, target_class, max_frames=3)
            self._last_semantic = {
                "score": semantic.score,
                "frame_scores": semantic.frame_scores,
                "consistency": semantic.consistency,
                "reasons": semantic.reasons,
            }
            # Store on hypothesis for confidence composition.
            hyp.metadata["semantic_score"] = semantic.score
            if "semantic_reject" in semantic.reasons:
                self._memory.add_negative_evidence(
                    hyp.hypothesis_id,
                    score=max(0.45, 1.0 - semantic.score),
                    reason="semantic_reject",
                )

        patch = self._worker.build_patch(
            hyp,
            cloud=cloud,
            step_id=step_id,
            robot_xy=robot_xy,
            currently_visible=currently_visible,
            semantic_score=None if semantic is None else semantic.score,
            semantic_reasons=None if semantic is None else semantic.reasons,
            semantic_consistency=None if semantic is None else semantic.consistency,
        )
        # Stamp creation time for stale checks; delivery happens later.
        patch.created_step = step_id
        patch.source_step = hyp.last_seen_step
        patch.valid_until_step = step_id + self._memory.cfg.tcp_ttl_steps

        self._queue.enqueue(
            patch,
            current_step=step_id,
            meta={
                "hypothesis_id": hyp.hypothesis_id,
                "semantic_score": None if semantic is None else semantic.score,
            },
        )
        info = {
            **patch.to_dict(),
            "queued": True,
            "deliver_in": self._queue.delay_steps,
            "semantic": self._last_semantic,
        }
        self._last_patch = info
        return info

    def drain_and_arbitrate(
        self,
        *,
        step_id: int,
        robot_xy: np.ndarray,
        strong_visual_positive: bool,
    ) -> List[Dict[str, Any]]:
        """Pop ready delayed patches and run stale-safe arbitration."""
        ready = self._queue.pop_ready(step_id)
        applied: List[Dict[str, Any]] = []
        for patch in ready:
            decision = self._arbitrator.arbitrate(
                patch,
                current_step=step_id,
                robot_xy=robot_xy,
                strong_visual_positive=strong_visual_positive,
            )
            record = {
                **patch.to_dict(),
                "arbitration_result": decision.result.value,
                "arbitration_reasons": decision.reasons,
                "applied": decision.applied,
                "delivered_at_step": step_id,
                "delay_age": step_id - patch.created_step,
            }
            applied.append(record)
            self._last_patch = record
        self._applied_this_step = applied
        return applied

    def verify_and_arbitrate(
        self,
        *,
        target_class: str,
        cloud: Optional[np.ndarray],
        step_id: int,
        robot_xy: np.ndarray,
        currently_visible: bool,
        strong_visual_positive: bool,
    ) -> Optional[Dict[str, Any]]:
        """Enqueue verification then drain any ready delayed patches."""
        queued = self.enqueue_verification(
            target_class=target_class,
            cloud=cloud,
            step_id=step_id,
            robot_xy=robot_xy,
            currently_visible=currently_visible,
        )
        applied = self.drain_and_arbitrate(
            step_id=step_id,
            robot_xy=robot_xy,
            strong_visual_positive=strong_visual_positive,
        )
        if applied:
            return applied[-1]
        return queued

    def get_nav_goal(
        self,
        *,
        target_class: str,
        robot_xy: np.ndarray,
        legacy_goal: Optional[np.ndarray],
        step_id: int,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        legacy_would_nav = legacy_goal is not None
        if not self._memory.cfg.enabled:
            return legacy_goal, {"route_a": False}

        self._memory.tick(step_id)
        graded_goal = self._memory.get_nav_goal(target_class, robot_xy)
        navigate_allowed = graded_goal is not None
        hyp = self._memory.get_active(target_class)
        self._impact.log(
            step_id=step_id,
            event="nav_gate",
            would_navigate_legacy=legacy_would_nav,
            navigate_allowed=navigate_allowed,
            hypothesis_state=hyp.state.value if hyp else None,
            patch_id=(self._last_patch or {}).get("patch_id"),
        )
        info = {
            "route_a": True,
            "navigate_allowed": navigate_allowed,
            "legacy_would_navigate": legacy_would_nav,
            "blocked_false_positive_candidate": legacy_would_nav and not navigate_allowed,
            "hypothesis_state": hyp.state.value if hyp else None,
            "hypothesis_confidence": hyp.confidence if hyp else None,
            "queue_pending": self._queue.pending_count(),
            "semantic_score": None if self._last_semantic is None else self._last_semantic.get("score"),
        }
        if graded_goal is not None:
            return graded_goal, info
        return None, info

    def allow_stop(self, target_class: str, rho: float, stop_radius: float) -> bool:
        return self._memory.allow_stop(target_class, rho, stop_radius)

    def summary(self) -> Dict[str, Any]:
        return {
            "memory": self._memory.summary(),
            "arbitration": self._arbitrator.summary(),
            "impact": self._impact.summary(),
            "queue": self._queue.summary(),
            "last_patch": self._last_patch,
            "last_semantic": self._last_semantic,
            "applied_this_step": self._applied_this_step,
            "rgb_buffer_len": len(self._rgb_buffer),
        }
