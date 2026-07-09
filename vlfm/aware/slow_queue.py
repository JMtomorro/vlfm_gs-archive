"""Simulated-delay queue for Delayed Evidence Patches."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from vlfm.aware.patches import TargetCommitmentPatch


@dataclass
class QueuedPatch:
    patch: TargetCommitmentPatch
    enqueue_step: int
    deliver_step: int
    meta: Dict[str, Any] = field(default_factory=dict)


class SlowEvidenceQueue:
    """Step-based delay queue (scheme §14 / Step 6 simulated delay).

    Patches are enqueued at creation and only become ready after `delay_steps`.
    This exercises stale-safe arbitration without real async threads.
    """

    def __init__(self, delay_steps: int = 3, max_pending: int = 8) -> None:
        self.delay_steps = max(0, int(delay_steps))
        self.max_pending = max_pending
        self._pending: List[QueuedPatch] = []
        self._delivered_count = 0
        self._dropped_count = 0
        self._history: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self._pending.clear()
        self._delivered_count = 0
        self._dropped_count = 0
        self._history.clear()

    def enqueue(
        self,
        patch: TargetCommitmentPatch,
        *,
        current_step: int,
        delay_steps: Optional[int] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> QueuedPatch:
        delay = self.delay_steps if delay_steps is None else max(0, int(delay_steps))
        item = QueuedPatch(
            patch=patch,
            enqueue_step=current_step,
            deliver_step=current_step + delay,
            meta=dict(meta or {}),
        )
        self._pending.append(item)
        # Bound queue size: drop oldest undelivered.
        while len(self._pending) > self.max_pending:
            dropped = self._pending.pop(0)
            self._dropped_count += 1
            self._history.append(
                {
                    "event": "drop_oldest",
                    "patch_id": dropped.patch.patch_id,
                    "enqueue_step": dropped.enqueue_step,
                }
            )
        self._history.append(
            {
                "event": "enqueue",
                "patch_id": patch.patch_id,
                "enqueue_step": current_step,
                "deliver_step": item.deliver_step,
                "delay": delay,
            }
        )
        return item

    def pop_ready(self, current_step: int) -> List[TargetCommitmentPatch]:
        ready: List[TargetCommitmentPatch] = []
        remain: List[QueuedPatch] = []
        for item in self._pending:
            if current_step >= item.deliver_step:
                ready.append(item.patch)
                self._delivered_count += 1
                self._history.append(
                    {
                        "event": "deliver",
                        "patch_id": item.patch.patch_id,
                        "enqueue_step": item.enqueue_step,
                        "deliver_step": current_step,
                        "actual_delay": current_step - item.enqueue_step,
                    }
                )
            else:
                remain.append(item)
        self._pending = remain
        return ready

    def pending_count(self) -> int:
        return len(self._pending)

    def summary(self) -> Dict[str, Any]:
        return {
            "delay_steps": self.delay_steps,
            "pending": len(self._pending),
            "delivered": self._delivered_count,
            "dropped": self._dropped_count,
            "recent": self._history[-15:],
        }
