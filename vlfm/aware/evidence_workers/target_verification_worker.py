"""Evidence workers for Route A target verification (geometry + temporal + semantic)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import uuid

import numpy as np

from vlfm.aware.patches import TargetCommitmentPatch, TCPTransition
from vlfm.aware.target_hypothesis_memory import TargetHypothesis, TargetHypothesisConfig


@dataclass
class GeometryEvidence:
    score: float
    num_points: int
    height_span: float
    xy_span: float
    reasons: List[str]


@dataclass
class TemporalEvidence:
    score: float
    detection_count: int
    reasons: List[str]


def evaluate_geometry(
    cloud: np.ndarray,
    cfg: TargetHypothesisConfig,
) -> GeometryEvidence:
    """Score object point cloud geometric plausibility."""
    reasons: List[str] = []
    if cloud is None or len(cloud) == 0:
        return GeometryEvidence(0.0, 0, 0.0, 0.0, ["empty_cloud"])

    pts = cloud[:, :3] if cloud.shape[1] >= 3 else cloud
    num_points = int(pts.shape[0])
    if num_points < cfg.geometry_min_points:
        reasons.append("too_few_points")

    z = pts[:, 2]
    height_span = float(np.max(z) - np.min(z)) if len(z) else 0.0
    xy_span = float(np.linalg.norm(np.ptp(pts[:, :2], axis=0))) if len(pts) else 0.0

    score = 1.0
    if num_points < cfg.geometry_min_points:
        score *= max(0.1, num_points / max(cfg.geometry_min_points, 1))
    if height_span < cfg.geometry_min_height_m:
        score *= 0.4
        reasons.append("height_too_small")
    if height_span > cfg.geometry_max_height_m:
        score *= 0.5
        reasons.append("height_too_large")
    if xy_span > cfg.geometry_max_span_m:
        score *= 0.4
        reasons.append("span_too_large")
    if xy_span < 0.05 and num_points > 5:
        score *= 0.5
        reasons.append("span_too_small")

    if cloud.shape[1] >= 4:
        in_range = cloud[:, 3]
        in_range_ratio = float(np.mean((in_range == 0) | (in_range == 1)))
        if in_range_ratio < 0.3:
            score *= 0.5
            reasons.append("mostly_out_of_range")
        else:
            score = min(1.0, score + 0.1)

    if not reasons:
        reasons.append("geometry_ok")
    return GeometryEvidence(float(np.clip(score, 0.0, 1.0)), num_points, height_span, xy_span, reasons)


def evaluate_temporal(hyp: TargetHypothesis, cfg: TargetHypothesisConfig) -> TemporalEvidence:
    reasons: List[str] = []
    score = float(hyp.temporal_consistency)
    if hyp.detection_count >= cfg.min_detections_for_soft_commit:
        score = max(score, 0.55)
        reasons.append("multi_frame_ok")
    else:
        reasons.append("insufficient_frames")
        score = min(score, 0.35)
    if hyp.detection_count >= 3 and hyp.temporal_consistency >= 0.5:
        score = max(score, 0.7)
        reasons.append("stable_track")
    return TemporalEvidence(float(np.clip(score, 0.0, 1.0)), hyp.detection_count, reasons)


class TargetVerificationWorker:
    """Build a TCP from geometry + temporal + optional semantic evidence."""

    def __init__(self, cfg: TargetHypothesisConfig) -> None:
        self._cfg = cfg

    def build_patch(
        self,
        hyp: TargetHypothesis,
        *,
        cloud: Optional[np.ndarray],
        step_id: int,
        robot_xy: np.ndarray,
        currently_visible: bool,
        semantic_score: Optional[float] = None,
        semantic_reasons: Optional[List[str]] = None,
        semantic_consistency: Optional[float] = None,
    ) -> TargetCommitmentPatch:
        geom = evaluate_geometry(cloud if cloud is not None else np.zeros((0, 3)), self._cfg)
        temporal = evaluate_temporal(hyp, self._cfg)

        context = 0.7 if currently_visible else 0.35
        negative = 0.0
        reasons: List[str] = []
        reasons.extend(geom.reasons)
        reasons.extend(temporal.reasons)

        has_semantic = semantic_score is not None
        sem = float(semantic_score) if has_semantic else 0.5
        sem_cons = float(semantic_consistency) if semantic_consistency is not None else 0.5
        if semantic_reasons:
            reasons.extend(semantic_reasons)

        if has_semantic:
            # Semantic is the main FP discriminator; geometry/temporal support.
            verification = (
                0.40 * sem
                + 0.25 * geom.score
                + 0.20 * temporal.score
                + 0.10 * context
                + 0.05 * hyp.detector_confidence
            )
            # Penalize semantic-geometry conflict (looks geometric but ITM says no).
            if sem < 0.15 and geom.score >= 0.55:
                verification *= 0.55
                negative = max(negative, 0.55)
                reasons.append("semantic_geometry_conflict")
            if sem >= 0.25 and sem_cons >= 0.5:
                reasons.append("semantic_boost")
        else:
            verification = (
                0.40 * geom.score
                + 0.35 * temporal.score
                + 0.15 * context
                + 0.10 * hyp.detector_confidence
            )
            reasons.append("no_semantic_fallback_geometry")

        verification = float(np.clip(verification - 0.5 * hyp.negative_score, 0.0, 1.0))

        # Decision tree — semantic veto has priority over temporal support.
        if has_semantic and sem <= 0.12:
            transition = TCPTransition.REJECT
            negative = max(0.6, 1.0 - sem)
            reasons.append("semantic_reject_tcp")
        elif geom.score < 0.25 and temporal.score < 0.35 and (not has_semantic or sem < 0.2):
            transition = TCPTransition.REJECT
            negative = max(0.55, 1.0 - geom.score)
            reasons.append("weak_geometry_and_temporal")
        elif (
            currently_visible
            and verification >= self._cfg.min_confidence_for_verify
            and geom.score >= 0.5
            and temporal.score >= 0.55
            and hyp.detection_count >= max(self._cfg.min_detections_for_soft_commit + 1, 3)
            and (not has_semantic or sem >= 0.18)
        ):
            transition = TCPTransition.VERIFY
            reasons.append("verified_by_multi_evidence")
        elif (
            verification >= self._cfg.min_confidence_for_navigate
            and hyp.detection_count >= self._cfg.min_detections_for_soft_commit
            and geom.score >= 0.4
            and (not has_semantic or sem >= 0.16)
        ):
            transition = TCPTransition.SOFT_COMMIT
            reasons.append("soft_commit_by_evidence")
        elif verification < 0.35 or (has_semantic and sem < 0.14):
            transition = TCPTransition.DOWNGRADE
            reasons.append("evidence_weak_downgrade")
        else:
            transition = TCPTransition.WEAK_HINT
            reasons.append("keep_pending")

        if has_semantic:
            quality = float(np.clip(0.4 * sem + 0.3 * geom.score + 0.3 * temporal.score, 0.0, 1.0))
        else:
            quality = float(np.clip(0.5 * geom.score + 0.5 * temporal.score, 0.0, 1.0))

        return TargetCommitmentPatch(
            patch_id=f"tcp_{step_id}_{uuid.uuid4().hex[:6]}",
            source_step=hyp.last_seen_step,
            created_step=step_id,
            valid_until_step=step_id + self._cfg.tcp_ttl_steps,
            hypothesis_id=hyp.hypothesis_id,
            confidence=verification,
            quality=quality,
            source_pose=[float(robot_xy[0]), float(robot_xy[1])],
            reason_codes=reasons,
            transition=transition,
            target_class=hyp.target_class,
            verification_confidence=verification,
            multi_frame_consistency=temporal.score,
            geometry_consistency=geom.score,
            context_consistency=float(sem if has_semantic else context),
            negative_conflict=negative,
        )
