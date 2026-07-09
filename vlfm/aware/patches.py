"""Delayed Evidence Patch datatypes for AWARE-VLFM."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class PatchKind(str, Enum):
    BPP = "bounded_priority_patch"
    TCP = "target_commitment_patch"


class TCPTransition(str, Enum):
    VERIFY = "pending_to_verified"
    REJECT = "pending_to_rejected"
    SOFT_COMMIT = "pending_to_soft_commit"
    DOWNGRADE = "downgrade"
    WEAK_HINT = "weak_hint"
    CLEAR_NEGATIVE = "clear_negative"


class ArbitrationResult(str, Enum):
    ACCEPT = "accept"
    WEAK_MERGE = "weak_merge"
    REJECT = "reject"


@dataclass
class DelayedEvidencePatch:
    patch_id: str
    kind: PatchKind
    source_step: int = 0
    created_step: int = 0
    valid_until_step: int = 0
    region_anchor_id: Optional[str] = None
    hypothesis_id: Optional[str] = None
    confidence: float = 0.0
    quality: float = 1.0
    max_influence: float = 0.3
    source_pose: Optional[List[float]] = None
    payload: Dict[str, Any] = field(default_factory=dict)
    reason_codes: List[str] = field(default_factory=list)
    arbitration: Optional[ArbitrationResult] = None
    reject_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "kind": self.kind.value if isinstance(self.kind, Enum) else self.kind,
            "source_step": self.source_step,
            "created_step": self.created_step,
            "valid_until_step": self.valid_until_step,
            "hypothesis_id": self.hypothesis_id,
            "confidence": self.confidence,
            "quality": self.quality,
            "reason_codes": list(self.reason_codes),
            "arbitration": self.arbitration.value if self.arbitration else None,
            "reject_reason": self.reject_reason,
            "payload": dict(self.payload),
        }


@dataclass
class TargetCommitmentPatch(DelayedEvidencePatch):
    kind: PatchKind = PatchKind.TCP
    transition: TCPTransition = TCPTransition.WEAK_HINT
    target_class: str = ""
    verification_confidence: float = 0.0
    multi_frame_consistency: float = 0.0
    geometry_consistency: float = 0.0
    context_consistency: float = 0.0
    negative_conflict: float = 0.0

    def __post_init__(self) -> None:
        self.kind = PatchKind.TCP
        self.payload.update(
            {
                "transition": self.transition.value,
                "target_class": self.target_class,
                "verification_confidence": self.verification_confidence,
                "multi_frame_consistency": self.multi_frame_consistency,
                "geometry_consistency": self.geometry_consistency,
                "context_consistency": self.context_consistency,
                "negative_conflict": self.negative_conflict,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        data = super().to_dict()
        data.update(
            {
                "transition": self.transition.value,
                "target_class": self.target_class,
                "verification_confidence": self.verification_confidence,
                "multi_frame_consistency": self.multi_frame_consistency,
                "geometry_consistency": self.geometry_consistency,
                "context_consistency": self.context_consistency,
                "negative_conflict": self.negative_conflict,
            }
        )
        return data


@dataclass
class BoundedPriorityPatch(DelayedEvidencePatch):
    kind: PatchKind = PatchKind.BPP
    priority_delta: float = 0.0
    region_anchor_id: str = ""

    def __post_init__(self) -> None:
        self.kind = PatchKind.BPP
