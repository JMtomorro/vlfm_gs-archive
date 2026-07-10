"""Target hypothesis state machine for AWARE-VLFM Route A."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid

import numpy as np


class HypothesisState(str, Enum):
    WEAK_HINT = "weak_hint"
    PENDING = "pending"
    SOFT_COMMIT = "soft_commit"
    VERIFIED = "verified"
    REJECTED = "rejected"


@dataclass
class TargetHypothesis:
    hypothesis_id: str
    target_class: str
    centroid_xy: np.ndarray
    created_step: int
    state: HypothesisState = HypothesisState.PENDING
    confidence: float = 0.0
    detector_confidence: float = 0.0
    geometry_confidence: float = 0.0
    temporal_consistency: float = 0.0
    verification_score: float = 0.0
    negative_score: float = 0.0
    detection_count: int = 1
    last_seen_step: int = 0
    pending_steps: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "target_class": self.target_class,
            "centroid_xy": self.centroid_xy.tolist(),
            "created_step": self.created_step,
            "state": self.state.value,
            "confidence": float(self.confidence),
            "detector_confidence": float(self.detector_confidence),
            "geometry_confidence": float(self.geometry_confidence),
            "temporal_consistency": float(self.temporal_consistency),
            "verification_score": float(self.verification_score),
            "negative_score": float(self.negative_score),
            "detection_count": int(self.detection_count),
            "last_seen_step": int(self.last_seen_step),
            "pending_steps": int(self.pending_steps),
            "metadata": dict(self.metadata),
        }


@dataclass
class TargetHypothesisConfig:
    enabled: bool = False
    min_detections_for_soft_commit: int = 2
    min_confidence_for_navigate: float = 0.55
    min_confidence_for_verify: float = 0.62
    min_confidence_for_stop: float = 0.75
    soft_commit_stop_radius_scale: float = 0.65
    soft_commit_force_stop_rho: float = 0.30
    soft_commit_min_semantic_for_stop: float = 0.16
    reject_after_frames: int = 3
    match_distance_m: float = 1.0
    max_pending_steps: int = 40
    high_detector_conf: float = 0.75
    medium_detector_conf: float = 0.45
    geometry_min_points: int = 30
    geometry_min_height_m: float = 0.15
    geometry_max_height_m: float = 2.5
    geometry_max_span_m: float = 4.0
    temporal_decay: float = 0.85
    negative_decay: float = 0.9
    tcp_ttl_steps: int = 15

    @classmethod
    def from_config(cls, config: Any) -> "TargetHypothesisConfig":
        if config is None:
            return cls()
        if isinstance(config, dict):
            data = dict(config)
        else:
            try:
                from omegaconf import OmegaConf

                data = OmegaConf.to_container(config, resolve=True)  # type: ignore[arg-type]
            except Exception:
                data = {}
        allowed = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in allowed})


class TargetHypothesisMemory:
    """Tracks target proposals with graded commitment states."""

    def __init__(self, config: Optional[TargetHypothesisConfig] = None) -> None:
        self._cfg = config or TargetHypothesisConfig()
        self._hypotheses: Dict[str, TargetHypothesis] = {}
        self._active_id: Optional[str] = None
        self._event_log: List[Dict[str, Any]] = []

    @property
    def cfg(self) -> TargetHypothesisConfig:
        return self._cfg

    def reset(self) -> None:
        self._hypotheses.clear()
        self._active_id = None
        self._event_log.clear()

    def observe_detection(
        self,
        *,
        target_class: str,
        centroid_xy: np.ndarray,
        step_id: int,
        detector_confidence: float = 0.5,
        geometry_confidence: float = 0.5,
    ) -> TargetHypothesis:
        matched = self._match_existing(centroid_xy, target_class)
        if matched is not None:
            hyp = self._hypotheses[matched]
            gap = max(step_id - hyp.last_seen_step, 0)
            hyp.detection_count += 1
            hyp.detector_confidence = max(hyp.detector_confidence, float(detector_confidence))
            hyp.geometry_confidence = 0.6 * hyp.geometry_confidence + 0.4 * float(geometry_confidence)
            # Temporal consistency rises with repeated nearby detections.
            boost = 0.25 if gap <= 5 else 0.1
            hyp.temporal_consistency = min(1.0, hyp.temporal_consistency * self._cfg.temporal_decay + boost)
            hyp.centroid_xy = 0.7 * hyp.centroid_xy + 0.3 * np.asarray(centroid_xy, dtype=np.float64)
            hyp.negative_score *= self._cfg.negative_decay
            hyp.last_seen_step = step_id
            hyp.pending_steps = 0
            hyp.confidence = self._compose_confidence(hyp)
            self._maybe_promote_from_observations(hyp)
            self._active_id = hyp.hypothesis_id
            return hyp

        initial_state = HypothesisState.PENDING
        if detector_confidence < self._cfg.medium_detector_conf:
            initial_state = HypothesisState.WEAK_HINT

        hyp = TargetHypothesis(
            hypothesis_id=f"hyp_{uuid.uuid4().hex[:8]}",
            target_class=target_class,
            centroid_xy=centroid_xy.copy(),
            created_step=step_id,
            last_seen_step=step_id,
            state=initial_state,
            detector_confidence=float(detector_confidence),
            geometry_confidence=float(geometry_confidence),
            temporal_consistency=0.2,
            confidence=0.0,
        )
        hyp.confidence = self._compose_confidence(hyp)
        self._hypotheses[hyp.hypothesis_id] = hyp
        self._active_id = hyp.hypothesis_id
        self._log_event("create", hyp)
        return hyp

    def tick(self, step_id: int) -> None:
        """Advance pending counters and expire stale pending hypotheses."""
        for hyp in list(self._hypotheses.values()):
            if hyp.state in (HypothesisState.PENDING, HypothesisState.WEAK_HINT):
                if step_id - hyp.last_seen_step > 0:
                    hyp.pending_steps += 1
                    hyp.temporal_consistency *= self._cfg.temporal_decay
                    hyp.confidence = self._compose_confidence(hyp)
                if hyp.pending_steps >= self._cfg.max_pending_steps:
                    hyp.state = HypothesisState.REJECTED
                    hyp.metadata["reject_reason"] = "pending_timeout"
                    self._log_event("pending_timeout", hyp)
            elif hyp.state == HypothesisState.SOFT_COMMIT:
                # Soft commit without recent re-observation slowly decays.
                if step_id - hyp.last_seen_step > self._cfg.reject_after_frames * 3:
                    hyp.state = HypothesisState.PENDING
                    hyp.metadata["downgrade_reason"] = "soft_commit_stale"
                    self._log_event("downgrade_stale", hyp)

    def should_navigate(self, target_class: str) -> bool:
        if not self._cfg.enabled:
            return True
        hyp = self.get_active(target_class)
        if hyp is None:
            return False
        if hyp.state == HypothesisState.REJECTED:
            return False
        if hyp.state == HypothesisState.WEAK_HINT:
            return False
        if hyp.state == HypothesisState.PENDING:
            # Medium pending: do not navigate yet (continue explore).
            return False
        if hyp.state in (HypothesisState.VERIFIED, HypothesisState.SOFT_COMMIT):
            return hyp.confidence >= self._cfg.min_confidence_for_navigate
        return False

    def allow_stop(self, target_class: str, rho: float, stop_radius: float) -> bool:
        """STOP is stricter than navigate (scheme §7.6)."""
        if not self._cfg.enabled:
            return True
        hyp = self.get_active(target_class)
        if hyp is None:
            return False
        if hyp.state == HypothesisState.VERIFIED:
            return (
                rho < stop_radius
                and hyp.confidence >= self._cfg.min_confidence_for_stop
                and hyp.negative_score < 0.55
            )
        if hyp.state == HypothesisState.SOFT_COMMIT:
            if hyp.negative_score >= 0.4:
                return False
            if not self._semantic_ok_for_soft_stop(hyp):
                return False
            # Near-distance branch: closer than navigate, high conf, no second verify bar.
            near_stop = (
                rho < stop_radius * self._cfg.soft_commit_stop_radius_scale
                and hyp.confidence >= self._cfg.min_confidence_for_stop
            )
            # Very-close fallback: avoid doorstep wandering when verified is unreachable.
            force_stop = (
                rho < self._cfg.soft_commit_force_stop_rho
                and hyp.confidence >= self._cfg.min_confidence_for_navigate
            )
            return near_stop or force_stop
        return False

    def _semantic_ok_for_soft_stop(self, hyp: TargetHypothesis) -> bool:
        """If semantic score exists, it must not be in reject range."""
        sem = hyp.metadata.get("semantic_score")
        if sem is None:
            return True
        return float(sem) >= self._cfg.soft_commit_min_semantic_for_stop

    def get_nav_goal(self, target_class: str, robot_xy: np.ndarray) -> Optional[np.ndarray]:
        hyp = self.get_active(target_class)
        if hyp is None:
            return None
        if not self.should_navigate(target_class):
            return None
        return hyp.centroid_xy.copy()

    def get_active(self, target_class: str) -> Optional[TargetHypothesis]:
        if self._active_id is None:
            return None
        hyp = self._hypotheses.get(self._active_id)
        if hyp is None:
            return None
        # Allow synonym classes joined by |
        classes = set(target_class.split("|"))
        if hyp.target_class not in classes and hyp.target_class != target_class:
            # Also accept if target_class contains hyp class
            if hyp.target_class not in target_class:
                return None
        return hyp

    def apply_tcp(
        self,
        hypothesis_id: str,
        transition: str,
        *,
        verification_confidence: float = 0.0,
        reason_codes: Optional[List[str]] = None,
    ) -> Optional[TargetHypothesis]:
        hyp = self._hypotheses.get(hypothesis_id)
        if hyp is None:
            return None
        prev = hyp.state
        if transition in ("pending_to_verified", "verify", "verified"):
            if hyp.state != HypothesisState.REJECTED:
                hyp.state = HypothesisState.VERIFIED
                hyp.verification_score = max(hyp.verification_score, verification_confidence)
        elif transition in ("pending_to_soft_commit", "soft_commit"):
            if hyp.state in (HypothesisState.PENDING, HypothesisState.WEAK_HINT, HypothesisState.SOFT_COMMIT):
                hyp.state = HypothesisState.SOFT_COMMIT
                hyp.verification_score = max(hyp.verification_score, verification_confidence)
        elif transition in ("pending_to_rejected", "reject", "rejected"):
            hyp.state = HypothesisState.REJECTED
            hyp.negative_score = max(hyp.negative_score, verification_confidence)
            hyp.metadata["reject_reason"] = ",".join(reason_codes or ["tcp_reject"])
        elif transition == "downgrade":
            if hyp.state == HypothesisState.VERIFIED:
                hyp.state = HypothesisState.SOFT_COMMIT
            elif hyp.state == HypothesisState.SOFT_COMMIT:
                hyp.state = HypothesisState.PENDING
        elif transition == "weak_hint":
            if hyp.state == HypothesisState.PENDING and hyp.detection_count <= 1:
                hyp.state = HypothesisState.WEAK_HINT
        elif transition == "clear_negative":
            hyp.negative_score = 0.0

        if verification_confidence > 0:
            hyp.confidence = max(hyp.confidence, verification_confidence)
            hyp.confidence = self._compose_confidence(hyp)
        if reason_codes:
            hyp.metadata["last_tcp_reasons"] = list(reason_codes)
        self._log_event(f"tcp:{prev.value}->{hyp.state.value}", hyp)
        return hyp

    def add_negative_evidence(self, hypothesis_id: str, score: float, reason: str) -> None:
        hyp = self._hypotheses.get(hypothesis_id)
        if hyp is None:
            return
        # Negative cannot fully override strong current positive (scheme §7.6 / §11).
        if hyp.detector_confidence >= self._cfg.high_detector_conf and hyp.temporal_consistency >= 0.6:
            score *= 0.3
            reason = reason + "|damped_by_strong_positive"
        hyp.negative_score = min(1.0, max(hyp.negative_score, score))
        hyp.confidence = self._compose_confidence(hyp)
        hyp.metadata["last_negative_reason"] = reason
        if hyp.negative_score >= 0.7 and hyp.state in (HypothesisState.PENDING, HypothesisState.WEAK_HINT):
            hyp.state = HypothesisState.REJECTED
            self._log_event("reject_by_negative", hyp)

    def summary(self) -> Dict[str, Any]:
        return {
            "active_id": self._active_id,
            "count": len(self._hypotheses),
            "hypotheses": [h.to_dict() for h in self._hypotheses.values()],
            "recent_events": self._event_log[-10:],
        }

    def _compose_confidence(self, hyp: TargetHypothesis) -> float:
        conf = (
            0.35 * hyp.detector_confidence
            + 0.25 * hyp.geometry_confidence
            + 0.25 * hyp.temporal_consistency
            + 0.15 * hyp.verification_score
        )
        conf *= max(0.0, 1.0 - 0.6 * hyp.negative_score)
        return float(np.clip(conf, 0.0, 1.0))

    def _maybe_promote_from_observations(self, hyp: TargetHypothesis) -> None:
        """Observation path may lift weak_hint→pending only.

        Soft_commit / verified must come from TCP arbitration so delayed
        semantic evidence can veto before navigate is unlocked.
        """
        if hyp.state == HypothesisState.REJECTED:
            return
        if hyp.state == HypothesisState.WEAK_HINT and hyp.detection_count >= 2:
            hyp.state = HypothesisState.PENDING
            self._log_event("promote_to_pending", hyp)

    def _match_existing(self, centroid_xy: np.ndarray, target_class: str) -> Optional[str]:
        best_id: Optional[str] = None
        best_dist = self._cfg.match_distance_m
        for hid, hyp in self._hypotheses.items():
            if hyp.state == HypothesisState.REJECTED:
                continue
            if hyp.target_class != target_class and hyp.target_class not in target_class:
                continue
            dist = float(np.linalg.norm(hyp.centroid_xy - centroid_xy))
            if dist < best_dist:
                best_dist = dist
                best_id = hid
        return best_id

    def _log_event(self, event: str, hyp: TargetHypothesis) -> None:
        self._event_log.append(
            {
                "event": event,
                "hypothesis_id": hyp.hypothesis_id,
                "state": hyp.state.value,
                "confidence": float(hyp.confidence),
                "step": int(hyp.last_seen_step),
            }
        )
