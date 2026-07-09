"""Per-episode diagnostic metrics for AWARE-VLFM Phase 0."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class Phase0Config:
    enabled: bool = False
    log_dir: str = "eval_logs/phase0_json"
    record_step_snapshots: bool = False

    @classmethod
    def from_config(cls, config: Any) -> "Phase0Config":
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


class Phase0EpisodeCollector:
    """Accumulates episode-level signals for failure-mode diagnosis."""

    def __init__(self, record_step_snapshots: bool = False) -> None:
        self._record_step_snapshots = record_step_snapshots
        self.reset()

    def reset(self) -> None:
        self.step_count = 0
        self.mode_counts: Dict[str, int] = {"initialize": 0, "explore": 0, "navigate": 0}
        self.frontier_switch_count = 0
        self.sticking_to_last_count = 0
        self.cyclic_suppressed_count = 0
        self.slow_think_rerank_count = 0
        self.navigate_enter_step: Optional[int] = None
        self.stop_called_step: Optional[int] = None
        self.top_margins: List[float] = []
        self.top_values: List[float] = []
        self._last_frontier_xy: Optional[np.ndarray] = None
        self._step_snapshots: List[Dict[str, Any]] = []

    def record_step(
        self,
        *,
        step_id: int,
        nav_mode: str,
        target_detected: bool,
        stop_called: bool,
    ) -> None:
        self.step_count = step_id + 1
        if nav_mode in self.mode_counts:
            self.mode_counts[nav_mode] += 1
        if nav_mode == "navigate" and self.navigate_enter_step is None:
            self.navigate_enter_step = step_id
        if stop_called and self.stop_called_step is None:
            self.stop_called_step = step_id

        if self._record_step_snapshots:
            self._step_snapshots.append(
                {
                    "step_id": step_id,
                    "nav_mode": nav_mode,
                    "target_detected": target_detected,
                    "stop_called": stop_called,
                }
            )

    def record_frontier_selection(
        self,
        *,
        sorted_values: List[float],
        selected_xy: np.ndarray,
        stuck_to_last: bool = False,
        cyclic_suppressed: bool = False,
        slow_think_reranked: bool = False,
    ) -> None:
        if len(sorted_values) >= 2:
            self.top_margins.append(float(sorted_values[0] - sorted_values[1]))
        elif len(sorted_values) == 1:
            self.top_margins.append(float(sorted_values[0]))
        if sorted_values:
            self.top_values.append(float(sorted_values[0]))
        if stuck_to_last:
            self.sticking_to_last_count += 1
        if cyclic_suppressed:
            self.cyclic_suppressed_count += 1
        if slow_think_reranked:
            self.slow_think_rerank_count += 1

        if self._last_frontier_xy is not None and not np.array_equal(selected_xy, self._last_frontier_xy):
            if not np.allclose(selected_xy, self._last_frontier_xy, atol=0.5):
                self.frontier_switch_count += 1
        self._last_frontier_xy = selected_xy.copy()

    def summarize(self) -> Dict[str, Any]:
        margins = self.top_margins
        values = self.top_values
        summary: Dict[str, Any] = {
            "step_count": self.step_count,
            "mode_counts": dict(self.mode_counts),
            "frontier_switch_count": self.frontier_switch_count,
            "sticking_to_last_count": self.sticking_to_last_count,
            "cyclic_suppressed_count": self.cyclic_suppressed_count,
            "slow_think_rerank_count": self.slow_think_rerank_count,
            "navigate_enter_step": self.navigate_enter_step,
            "stop_called_step": self.stop_called_step,
            "mean_top_margin": float(np.mean(margins)) if margins else None,
            "min_top_margin": float(np.min(margins)) if margins else None,
            "mean_top_value": float(np.mean(values)) if values else None,
            "low_margin_step_ratio": float(np.mean([m < 0.05 for m in margins])) if margins else None,
        }
        if self._record_step_snapshots:
            summary["step_snapshots"] = self._step_snapshots
        return summary

    def current_snapshot(self) -> Dict[str, Any]:
        return self.summarize()
