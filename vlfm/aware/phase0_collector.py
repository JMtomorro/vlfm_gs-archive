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
    oracle_mode: str = "off"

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

    def __init__(self, record_step_snapshots: bool = False, oracle_mode: str = "off") -> None:
        self._record_step_snapshots = record_step_snapshots
        self._oracle_mode = oracle_mode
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
        self._last_nav_mode = "unknown"
        self._stop_event_steps: set[int] = set()
        self._step_snapshots: List[Dict[str, Any]] = []
        self._events: List[Dict[str, Any]] = []
        self._next_event_id = 0
        if self._oracle_mode != "off":
            self._append_event(
                {
                    "step": 0,
                    "event": "oracle_event",
                    "oracle_mode": self._oracle_mode,
                    "effect": "noop",
                }
            )

    def _append_event(self, payload: Dict[str, Any]) -> None:
        event = dict(payload)
        event.setdefault("schema_version", 1)
        event.setdefault("event_id", self._next_event_id)
        self._next_event_id += 1
        self._events.append(event)

    def record_target_candidate(
        self,
        *,
        step_id: int,
        target_category: str,
        detector_confidence: float,
        bbox_xyxy: Optional[List[float]],
        gt_semantic_match: bool | None = None,
        gt_semantic_overlap: float | None = None,
        track_id: str | None = None,
        track_state: str | None = None,
        verdict: str | None = None,
        probability_true: float | None = None,
        reason_codes: list[str] | None = None,
        mask_area: float | None = None,
        depth_valid_ratio: float | None = None,
        estimated_centroid: list[float] | None = None,
        extent_xyz: list[float] | None = None,
        point_count: int | None = None,
        camera_distance: float | None = None,
        observation_count: int | None = None,
        centroid_drift: float | None = None,
        detector_mean: float | None = None,
        detector_std: float | None = None,
        distinct_yaw_bins: int | None = None,
        candidate_committed: bool = False,
        candidate_revoked: bool = False,
    ) -> None:
        self._append_event(
            {
                "step": step_id,
                "event": "target_candidate",
                "target_category": target_category,
                "detector_confidence": detector_confidence,
                "bbox_xyxy": bbox_xyxy,
                "track_id": track_id,
                "track_state": track_state,
                "verdict": verdict,
                "probability_true": probability_true,
                "reason_codes": reason_codes,
                "mask_area": mask_area,
                "depth_valid_ratio": depth_valid_ratio,
                "estimated_centroid": estimated_centroid,
                "extent_xyz": extent_xyz,
                "point_count": point_count,
                "camera_distance": camera_distance,
                "observation_count": observation_count,
                "centroid_drift": centroid_drift,
                "detector_mean": detector_mean,
                "detector_std": detector_std,
                "distinct_yaw_bins": distinct_yaw_bins,
                "candidate_committed": candidate_committed,
                "candidate_revoked": candidate_revoked,
                "gt_semantic_match": gt_semantic_match,
                "gt_semantic_overlap": gt_semantic_overlap,
                "gt_instance_id": None,
                "candidate_to_gt_distance": None,
                "candidate_navigable": None,
                "agent_to_candidate_geodesic": None,
            }
        )

    def record_candidate_lifecycle(
        self,
        *,
        step_id: int,
        event_type: str,
        track_id: str,
        target_category: str,
        details: Dict[str, Any],
    ) -> None:
        self._append_event(
            {
                "step": step_id,
                "event": event_type,
                "track_id": track_id,
                "target_category": target_category,
                **details,
            }
        )

    def record_step(
        self,
        *,
        step_id: int,
        nav_mode: str,
        target_detected: bool,
        stop_called: bool,
        target_category: str = "",
    ) -> None:
        self.step_count = step_id + 1
        if nav_mode in self.mode_counts:
            self.mode_counts[nav_mode] += 1
        if nav_mode == "navigate" and self._last_nav_mode != "navigate":
            self._append_event(
                {
                    "step": step_id,
                    "event": "target_navigation_enter",
                    "target_category": target_category,
                    "target_detected": target_detected,
                }
            )
        elif nav_mode != "navigate" and self._last_nav_mode == "navigate":
            self._append_event(
                {
                    "step": step_id,
                    "event": "target_navigation_exit",
                    "target_category": target_category,
                    "target_detected": target_detected,
                }
            )
        if nav_mode == "navigate" and self.navigate_enter_step is None:
            self.navigate_enter_step = step_id
        if stop_called and self.stop_called_step is None:
            self.stop_called_step = step_id
        if stop_called and step_id not in self._stop_event_steps:
            self._append_event(
                {
                    "step": step_id,
                    "event": "stop_attempt",
                    "action_source": "policy_or_pointnav",
                    "commit_state": "none",
                    "success_if_stop_now": None,
                    "distance_to_goal": None,
                    "geodesic_to_goal": None,
                    "target_visible": target_detected,
                    "candidate_semantic_correct": None,
                    "candidate_location_correct": None,
                }
            )
            self._stop_event_steps.add(step_id)
        self._last_nav_mode = nav_mode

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
        frontier_candidate_count: int | None = None,
        selected_frontier_id: str | None = None,
        selected_frontier_rank: int | None = None,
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
        self._append_event(
            {
                "step": max(self.step_count - 1, 0),
                "event": "frontier_selected",
                "selected_xy": selected_xy.astype(float).tolist(),
                "frontier_candidate_count": frontier_candidate_count,
                "selected_frontier_id": selected_frontier_id,
                "selected_frontier_rank": selected_frontier_rank,
                "top_value": float(sorted_values[0]) if sorted_values else None,
                "top_margin": self.top_margins[-1] if self.top_margins else None,
                "stuck_to_last": stuck_to_last,
                "cyclic_suppressed": cyclic_suppressed,
                "slow_think_reranked": slow_think_reranked,
            }
        )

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

    def current_events(self) -> List[Dict[str, Any]]:
        return [dict(event) for event in self._events]

    def record_stop_attempt_details(
        self,
        *,
        step_id: int,
        action_source: str,
        success_if_stop_now: bool,
        distance_to_goal: float | None,
        geodesic_to_goal: float | None,
        target_visible: bool,
        candidate_semantic_correct: bool | None,
        candidate_location_correct: bool | None,
        commit_state: str = "none",
    ) -> None:
        self._append_event(
            {
                "step": step_id,
                "event": "stop_attempt",
                "action_source": action_source,
                "commit_state": commit_state,
                "success_if_stop_now": bool(success_if_stop_now),
                "distance_to_goal": distance_to_goal,
                "geodesic_to_goal": geodesic_to_goal,
                "target_visible": target_visible,
                "candidate_semantic_correct": candidate_semantic_correct,
                "candidate_location_correct": candidate_location_correct,
            }
        )
        self._stop_event_steps.add(step_id)

    def record_oracle_event(self, *, step_id: int, oracle_type: str, event_type: str, details: Dict[str, Any]) -> None:
        payload = {
            "step": step_id,
            "event": "oracle_event",
            "oracle_type": oracle_type,
            "oracle_event_type": event_type,
        }
        payload.update(details)
        self._append_event(payload)
