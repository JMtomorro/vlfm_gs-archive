"""Opt-in Phase 0 diagnosis hooks for VLFM policies."""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple, Union

import numpy as np

from vlfm.aware.phase0_collector import Phase0Config, Phase0EpisodeCollector


class Phase0DiagnosisMixin:
    """Collects per-episode diagnostics when phase0_diagnosis.enabled=true."""

    def __init__(self, phase0_config: Any = None, *args: Any, **kwargs: Any) -> None:
        self._phase0_cfg = Phase0Config.from_config(phase0_config)
        self._phase0_collector: Phase0EpisodeCollector | None = None
        self._phase0_last_nav_mode = "unknown"
        self._phase0_last_sorted_values: list[float] = []
        self._phase0_last_frontier_flags: Dict[str, bool] = {}
        if self._phase0_cfg.enabled:
            self._phase0_collector = Phase0EpisodeCollector(
                record_step_snapshots=self._phase0_cfg.record_step_snapshots,
            )
        super().__init__(*args, **kwargs)

    def _reset(self) -> None:
        super()._reset()  # type: ignore[misc]
        if self._phase0_collector is not None:
            self._phase0_collector.reset()
        self._phase0_last_nav_mode = "unknown"
        self._phase0_last_sorted_values = []
        self._phase0_last_frontier_flags = {}

    def act(self, observations: Dict, rnn_hidden_states: Any, prev_actions: Any, masks: Any, deterministic: bool = False) -> Any:
        result = super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)  # type: ignore[misc]
        if self._phase0_collector is not None:
            nav_mode = getattr(self, "_phase0_last_nav_mode", "unknown")
            target_detected = bool(getattr(self, "_policy_info", {}).get("target_detected", False))
            stop_called = bool(getattr(self, "_policy_info", {}).get("stop_called", False))
            step_id = max(getattr(self, "_num_steps", 1) - 1, 0)
            self._phase0_collector.record_step(
                step_id=step_id,
                nav_mode=nav_mode,
                target_detected=target_detected,
                stop_called=stop_called,
            )
            self._policy_info["phase0_diagnosis"] = self._phase0_collector.current_snapshot()
        return result

    def _get_best_frontier(self, observations: Any, frontiers: np.ndarray) -> Tuple[np.ndarray, float]:
        sorted_pts, sorted_values = self._sort_frontiers_by_value(observations, frontiers)  # type: ignore[attr-defined]
        self._phase0_last_sorted_values = [float(v) for v in sorted_values]
        debug_info = os.environ.get("DEBUG_INFO", "")
        self._phase0_last_frontier_flags = {
            "stuck_to_last": "Sticking to last point" in debug_info,
            "cyclic_suppressed": "Suppressed cyclic frontier" in debug_info,
            "slow_think_reranked": "Slow-think reranked" in debug_info,
        }
        best_frontier, best_value = super()._get_best_frontier(observations, frontiers)  # type: ignore[misc]
        if self._phase0_collector is not None:
            self._phase0_collector.record_frontier_selection(
                sorted_values=self._phase0_last_sorted_values,
                selected_xy=best_frontier,
                stuck_to_last=self._phase0_last_frontier_flags.get("stuck_to_last", False),
                cyclic_suppressed=self._phase0_last_frontier_flags.get("cyclic_suppressed", False),
                slow_think_reranked=self._phase0_last_frontier_flags.get("slow_think_reranked", False),
            )
        return best_frontier, best_value

    def _get_policy_info(self, detections: Any) -> Dict[str, Any]:
        info = super()._get_policy_info(detections)  # type: ignore[misc]
        if self._phase0_collector is not None:
            info["phase0_diagnosis"] = self._phase0_collector.current_snapshot()
        return info
