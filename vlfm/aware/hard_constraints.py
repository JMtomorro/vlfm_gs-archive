"""Hard safety constraints for Delayed Evidence Patches (AWARE-VLFM §11)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from vlfm.aware.patches import DelayedEvidencePatch, PatchKind, TargetCommitmentPatch


@dataclass
class HardConstraintResult:
    ok: bool
    reasons: List[str]

    @property
    def passed(self) -> bool:
        return self.ok


class HardSafetyConstraints:
    """Reject patches that violate non-negotiable safety rules before arbitration."""

    def check(self, patch: DelayedEvidencePatch, *, current_step: int) -> HardConstraintResult:
        reasons: List[str] = []

        # 1-2: Patch cannot output actions or STOP alone.
        if patch.payload.get("trigger_stop") or patch.payload.get("direct_action") is not None:
            reasons.append("patch_cannot_trigger_stop_or_action")

        # 6/8: Pending cannot block exploration forever — handled by memory TTL,
        # but reject patches that request indefinite block.
        if patch.payload.get("block_explore_indefinitely"):
            reasons.append("cannot_block_explore_indefinitely")

        # TTL: expired patches fail hard check (stale-safe will also catch this).
        if patch.valid_until_step > 0 and current_step > patch.valid_until_step + 5:
            reasons.append("patch_expired_hard")

        if isinstance(patch, TargetCommitmentPatch) or patch.kind == PatchKind.TCP:
            if not patch.hypothesis_id:
                reasons.append("tcp_missing_hypothesis_id")

        return HardConstraintResult(ok=len(reasons) == 0, reasons=reasons)
