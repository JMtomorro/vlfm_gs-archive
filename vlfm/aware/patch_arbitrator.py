"""Stale-safe arbitration for Target Commitment Patches (AWARE-VLFM Route A)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from vlfm.aware.hard_constraints import HardSafetyConstraints
from vlfm.aware.patches import (
    ArbitrationResult,
    TargetCommitmentPatch,
    TCPTransition,
)
from vlfm.aware.target_hypothesis_memory import HypothesisState, TargetHypothesisMemory


@dataclass
class ArbitrationDecision:
    result: ArbitrationResult
    reasons: List[str]
    applied: bool = False


class TCPArbitrator:
    """Apply TCP patches with hard constraints + stale-safe checks."""

    def __init__(self, memory: TargetHypothesisMemory) -> None:
        self._memory = memory
        self._hard = HardSafetyConstraints()
        self._history: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self._history.clear()

    def arbitrate(
        self,
        patch: TargetCommitmentPatch,
        *,
        current_step: int,
        robot_xy: np.ndarray,
        strong_visual_positive: bool = False,
    ) -> ArbitrationDecision:
        hard = self._hard.check(patch, current_step=current_step)
        if not hard.ok:
            patch.arbitration = ArbitrationResult.REJECT
            patch.reject_reason = ",".join(hard.reasons)
            decision = ArbitrationDecision(ArbitrationResult.REJECT, hard.reasons, applied=False)
            self._record(patch, decision)
            return decision

        reasons: List[str] = []
        hyp = self._memory._hypotheses.get(patch.hypothesis_id or "")
        if hyp is None:
            reasons.append("hypothesis_missing")
            patch.arbitration = ArbitrationResult.REJECT
            patch.reject_reason = "hypothesis_missing"
            decision = ArbitrationDecision(ArbitrationResult.REJECT, reasons, applied=False)
            self._record(patch, decision)
            return decision

        # Stale: age / pose drift / TTL.
        age = current_step - patch.created_step
        ttl = patch.valid_until_step - patch.created_step if patch.valid_until_step else self._memory.cfg.tcp_ttl_steps
        if age > ttl:
            reasons.append("stale_age")
            # Weak merge for mild stale, reject for severe.
            if age > ttl * 2:
                patch.arbitration = ArbitrationResult.REJECT
                patch.reject_reason = "stale_age"
                decision = ArbitrationDecision(ArbitrationResult.REJECT, reasons, applied=False)
                self._record(patch, decision)
                return decision
            patch.arbitration = ArbitrationResult.WEAK_MERGE
            applied = self._apply_weak(patch, hyp.state)
            decision = ArbitrationDecision(ArbitrationResult.WEAK_MERGE, reasons, applied=applied)
            self._record(patch, decision)
            return decision

        if patch.source_pose is not None and len(patch.source_pose) >= 2:
            drift = float(np.linalg.norm(robot_xy - np.asarray(patch.source_pose[:2], dtype=np.float64)))
            if drift > 3.0:
                reasons.append("pose_drift")
                patch.arbitration = ArbitrationResult.WEAK_MERGE
                applied = self._apply_weak(patch, hyp.state)
                decision = ArbitrationDecision(ArbitrationResult.WEAK_MERGE, reasons + [f"drift={drift:.2f}"], applied=applied)
                self._record(patch, decision)
                return decision

        # Negative cannot override strong visual positive.
        if patch.transition == TCPTransition.REJECT and strong_visual_positive:
            reasons.append("negative_blocked_by_strong_positive")
            patch.arbitration = ArbitrationResult.REJECT
            patch.reject_reason = reasons[-1]
            decision = ArbitrationDecision(ArbitrationResult.REJECT, reasons, applied=False)
            self._record(patch, decision)
            return decision

        # Semantic / explicit REJECT must apply even when verification conf is low
        # (low conf is expected for a reject decision).
        if patch.transition == TCPTransition.REJECT:
            applied_hyp = self._memory.apply_tcp(
                patch.hypothesis_id or "",
                patch.transition.value,
                verification_confidence=max(patch.verification_confidence, patch.negative_conflict, 0.55),
                reason_codes=patch.reason_codes,
            )
            patch.arbitration = ArbitrationResult.ACCEPT
            reasons.append("accepted_reject")
            decision = ArbitrationDecision(ArbitrationResult.ACCEPT, reasons, applied=applied_hyp is not None)
            self._record(patch, decision)
            return decision

        # Low quality positive patches → weak merge only.
        if patch.quality < 0.35 or patch.verification_confidence < 0.35:
            reasons.append("low_quality")
            patch.arbitration = ArbitrationResult.WEAK_MERGE
            applied = self._apply_weak(patch, hyp.state)
            decision = ArbitrationDecision(ArbitrationResult.WEAK_MERGE, reasons, applied=applied)
            self._record(patch, decision)
            return decision

        # Accept and apply full transition.
        applied_hyp = self._memory.apply_tcp(
            patch.hypothesis_id or "",
            patch.transition.value,
            verification_confidence=patch.verification_confidence,
            reason_codes=patch.reason_codes,
        )
        patch.arbitration = ArbitrationResult.ACCEPT
        reasons.append("accepted")
        decision = ArbitrationDecision(ArbitrationResult.ACCEPT, reasons, applied=applied_hyp is not None)
        self._record(patch, decision)
        return decision

    def _apply_weak(self, patch: TargetCommitmentPatch, current_state: HypothesisState) -> bool:
        """Weak merge: only nudge confidence / soft_commit, never reject verified."""
        if patch.transition == TCPTransition.REJECT and current_state == HypothesisState.VERIFIED:
            return False
        if patch.transition in (TCPTransition.VERIFY, TCPTransition.SOFT_COMMIT):
            # Downgrade verify → soft_commit under weak merge.
            transition = TCPTransition.SOFT_COMMIT.value
        elif patch.transition == TCPTransition.REJECT:
            # Only add negative score, do not hard reject.
            if patch.hypothesis_id:
                self._memory.add_negative_evidence(
                    patch.hypothesis_id,
                    score=min(0.45, patch.verification_confidence or 0.3),
                    reason="weak_merge_reject",
                )
            return True
        else:
            transition = patch.transition.value
        hyp = self._memory.apply_tcp(
            patch.hypothesis_id or "",
            transition,
            verification_confidence=0.5 * patch.verification_confidence,
            reason_codes=list(patch.reason_codes) + ["weak_merge"],
        )
        return hyp is not None

    def _record(self, patch: TargetCommitmentPatch, decision: ArbitrationDecision) -> None:
        self._history.append(
            {
                "patch_id": patch.patch_id,
                "result": decision.result.value,
                "reasons": decision.reasons,
                "applied": decision.applied,
                "transition": patch.transition.value,
                "hypothesis_id": patch.hypothesis_id,
            }
        )

    def summary(self) -> Dict[str, Any]:
        return {"tcp_arbitration_history": self._history[-20:]}
