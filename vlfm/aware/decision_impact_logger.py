"""Decision impact logger for Route A TCP applications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class DecisionImpactLogger:
    """Records whether TCP changed navigate/stop decisions."""

    events: List[Dict[str, Any]] = field(default_factory=list)

    def reset(self) -> None:
        self.events.clear()

    def log(
        self,
        *,
        step_id: int,
        event: str,
        would_navigate_legacy: bool,
        navigate_allowed: bool,
        stop_allowed: Optional[bool] = None,
        hypothesis_state: Optional[str] = None,
        patch_id: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        changed = would_navigate_legacy != navigate_allowed
        self.events.append(
            {
                "step_id": step_id,
                "event": event,
                "would_navigate_legacy": would_navigate_legacy,
                "navigate_allowed": navigate_allowed,
                "decision_changed": changed,
                "stop_allowed": stop_allowed,
                "hypothesis_state": hypothesis_state,
                "patch_id": patch_id,
                **(extra or {}),
            }
        )

    def summary(self) -> Dict[str, Any]:
        if not self.events:
            return {
                "count": 0,
                "decision_change_rate": 0.0,
                "blocked_legacy_navigate": 0,
                "allowed_navigate": 0,
            }
        changes = sum(1 for e in self.events if e.get("decision_changed"))
        blocked = sum(
            1
            for e in self.events
            if e.get("would_navigate_legacy") and not e.get("navigate_allowed")
        )
        allowed = sum(1 for e in self.events if e.get("navigate_allowed"))
        return {
            "count": len(self.events),
            "decision_change_rate": changes / len(self.events),
            "blocked_legacy_navigate": blocked,
            "allowed_navigate": allowed,
            "recent": self.events[-10:],
        }
