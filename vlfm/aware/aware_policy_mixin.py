"""AWARE-VLFM policy mixin: Phase 0 diagnosis + Route A graded target commitment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from torch import Tensor

from vlfm.aware.diagnosis_mixin import Phase0DiagnosisMixin
from vlfm.aware.rgb_history_buffer import crop_from_bbox
from vlfm.aware.target_commitment_policy import TargetCommitmentPolicy
from vlfm.aware.target_hypothesis_memory import TargetHypothesisConfig, TargetHypothesisMemory
from vlfm.utils.geometry_utils import rho_theta


@dataclass
class AwareConfig:
    route_a_enabled: bool = False
    verify_every_n_steps: int = 1
    log_tcp_decisions: bool = True
    tcp_delay_steps: int = 3
    use_semantic: bool = True
    rgb_history_maxlen: int = 12

    @classmethod
    def from_config(cls, config: Any) -> "AwareConfig":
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


class AwarePolicyMixin(Phase0DiagnosisMixin):
    """Combines Phase 0 logging with graded target commitment (Route A)."""

    def __init__(
        self,
        aware_config: Any = None,
        target_hypothesis_config: Any = None,
        phase0_config: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._aware_cfg = AwareConfig.from_config(aware_config)
        hyp_cfg = TargetHypothesisConfig.from_config(target_hypothesis_config)
        if self._aware_cfg.route_a_enabled:
            hyp_cfg.enabled = True
        self._target_hypothesis_memory = TargetHypothesisMemory(hyp_cfg)
        self._target_commitment = TargetCommitmentPolicy(
            self._target_hypothesis_memory,
            delay_steps=self._aware_cfg.tcp_delay_steps,
            use_semantic=self._aware_cfg.use_semantic,
        )
        self._route_a_info: Dict[str, Any] = {}
        self._last_detector_confidence: float = 0.0
        self._last_visible_this_step: bool = False
        self._last_detection_boxes: Optional[np.ndarray] = None
        self._last_rgb_for_aware: Optional[np.ndarray] = None
        super().__init__(phase0_config=phase0_config, *args, **kwargs)
        # ITM client is created by ITMPolicy.__init__ further up the MRO.
        if hasattr(self, "_itm"):
            self._target_commitment.set_itm(self._itm)

    def _reset(self) -> None:
        super()._reset()
        self._target_hypothesis_memory.reset()
        self._target_commitment.reset()
        self._route_a_info = {}
        self._last_detector_confidence = 0.0
        self._last_visible_this_step = False
        self._last_detection_boxes = None
        self._last_rgb_for_aware = None

    def act(
        self,
        observations: Dict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Any,
        deterministic: bool = False,
    ) -> Any:
        return super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)

    def _update_object_map(self, *args: Any, **kwargs: Any) -> Any:
        # args: rgb, depth, tf, min_depth, max_depth, fx, fy
        rgb = args[0] if args else kwargs.get("rgb")
        detections = super()._update_object_map(*args, **kwargs)  # type: ignore[misc]
        self._last_visible_this_step = False
        self._last_detector_confidence = 0.0
        self._last_detection_boxes = None
        self._last_rgb_for_aware = None if rgb is None else np.asarray(rgb)
        try:
            if detections is not None and getattr(detections, "num_detections", 0) > 0:
                logits = detections.logits
                if hasattr(logits, "detach"):
                    conf = float(torch.max(logits).item())
                    best_idx = int(torch.argmax(logits).item())
                else:
                    arr = np.asarray(logits)
                    conf = float(np.max(arr))
                    best_idx = int(np.argmax(arr))
                self._last_detector_confidence = conf
                self._last_visible_this_step = True
                boxes = detections.boxes
                if hasattr(boxes, "detach"):
                    boxes_np = boxes.detach().cpu().numpy()
                else:
                    boxes_np = np.asarray(boxes)
                if boxes_np.ndim == 2 and boxes_np.shape[0] > best_idx:
                    self._last_detection_boxes = boxes_np[best_idx]
                if self._phase0_collector is not None:
                    bbox_xyxy = None
                    gt_semantic_match = None
                    gt_semantic_overlap = None
                    if self._last_detection_boxes is not None:
                        box = np.asarray(self._last_detection_boxes, dtype=np.float64).reshape(-1)
                        bbox_xyxy = [float(v) for v in box.tolist()]
                        target_mask = self._observations_cache.get("oracle_target_mask")
                        if target_mask is not None:
                            mask = np.asarray(target_mask)
                            if mask.ndim == 3 and mask.shape[-1] == 1:
                                mask = mask[..., 0]
                            h, w = mask.shape[:2]
                            if float(np.max(box)) <= 1.5:
                                box = box * np.array([w, h, w, h], dtype=np.float64)
                            x1, y1, x2, y2 = box.tolist()
                            x1_i = max(0, min(w, int(np.floor(x1))))
                            y1_i = max(0, min(h, int(np.floor(y1))))
                            x2_i = max(0, min(w, int(np.ceil(x2))))
                            y2_i = max(0, min(h, int(np.ceil(y2))))
                            if x2_i > x1_i and y2_i > y1_i:
                                roi = mask[y1_i:y2_i, x1_i:x2_i]
                                if roi.size > 0:
                                    gt_semantic_overlap = float(np.mean(roi > 0))
                                    gt_semantic_match = bool(gt_semantic_overlap > 0.0)
                    self._phase0_collector.record_target_candidate(
                        step_id=max(getattr(self, "_num_steps", 0), 0),
                        target_category=str(getattr(self, "_target_object", "")).split("|")[0],
                        detector_confidence=conf,
                        bbox_xyxy=bbox_xyxy,
                        gt_semantic_match=gt_semantic_match,
                        gt_semantic_overlap=gt_semantic_overlap,
                    )
        except Exception:
            pass
        return detections

    def _push_rgb_history(self, position: np.ndarray, step_id: int) -> None:
        """Push current RGB / detection crop into semantic history buffer."""
        rgb = self._last_rgb_for_aware
        if rgb is None:
            try:
                rgb = self._observations_cache["object_map_rgbd"][0][0]  # type: ignore[attr-defined]
            except Exception:
                return
        if rgb is None:
            return

        crop = None
        try:
            if self._last_detection_boxes is not None:
                h, w = rgb.shape[:2]
                box = np.asarray(self._last_detection_boxes, dtype=np.float64)
                # GroundingDINO boxes are normalized xyxy in [0,1].
                if float(np.max(box)) <= 1.5:
                    bbox_xyxy = box * np.array([w, h, w, h], dtype=np.float64)
                else:
                    bbox_xyxy = box
                crop = crop_from_bbox(rgb, bbox_xyxy)
        except Exception:
            crop = None

        self._target_commitment.push_rgb(
            step_id=step_id,
            rgb=rgb,
            robot_xy=np.asarray(position[:2], dtype=np.float64),
            crop=crop,
            detector_confidence=self._last_detector_confidence,
        )

    def _get_target_object_location(self, position: np.ndarray) -> Union[None, np.ndarray]:
        legacy_goal = super()._get_target_object_location(position)  # type: ignore[misc]
        if not self._aware_cfg.route_a_enabled:
            return legacy_goal

        step_id = max(getattr(self, "_num_steps", 0), 0)
        self._push_rgb_history(position, step_id)

        cloud = None
        if self._object_map.has_object(self._target_object):  # type: ignore[attr-defined]
            try:
                cloud = self._object_map.get_target_cloud(self._target_object)  # type: ignore[attr-defined]
            except Exception:
                cloud = None

        if legacy_goal is not None:
            from vlfm.aware.evidence_workers.target_verification_worker import evaluate_geometry

            geom = evaluate_geometry(
                cloud if cloud is not None else np.zeros((0, 3)),
                self._target_hypothesis_memory.cfg,
            )
            det_conf = self._last_detector_confidence if self._last_visible_this_step else 0.4
            self._target_commitment.on_detection(
                target_class=self._target_object,
                centroid_xy=np.asarray(legacy_goal[:2], dtype=np.float64),
                step_id=step_id,
                detector_confidence=det_conf,
                geometry_confidence=geom.score,
            )

        hyp = self._target_hypothesis_memory.get_active(self._target_object)
        if hyp is not None and (step_id % max(self._aware_cfg.verify_every_n_steps, 1) == 0):
            strong_pos = self._last_visible_this_step and self._last_detector_confidence >= (
                self._target_hypothesis_memory.cfg.high_detector_conf
            )
            patch_info = self._target_commitment.verify_and_arbitrate(
                target_class=self._target_object,
                cloud=cloud,
                step_id=step_id,
                robot_xy=np.asarray(position[:2], dtype=np.float64),
                currently_visible=self._last_visible_this_step,
                strong_visual_positive=strong_pos,
            )
            if patch_info and self._aware_cfg.log_tcp_decisions:
                sem = patch_info.get("semantic") or {}
                print(
                    f"[RouteA-TCP] step={step_id} transition={patch_info.get('transition')} "
                    f"arb={patch_info.get('arbitration_result')} "
                    f"queued={patch_info.get('queued', False)} "
                    f"delay_age={patch_info.get('delay_age', '-')} "
                    f"conf={patch_info.get('verification_confidence', 0):.2f} "
                    f"sem={sem.get('score', patch_info.get('semantic_score', '-'))} "
                    f"state={hyp.state.value}"
                )

        graded, info = self._target_commitment.get_nav_goal(
            target_class=self._target_object,
            robot_xy=np.asarray(position[:2], dtype=np.float64),
            legacy_goal=None if legacy_goal is None else np.asarray(legacy_goal[:2], dtype=np.float64),
            step_id=step_id,
        )
        self._route_a_info = info
        if info.get("blocked_false_positive_candidate") and self._aware_cfg.log_tcp_decisions:
            print(
                f"[RouteA] blocked navigate at step={step_id} "
                f"state={info.get('hypothesis_state')} conf={info.get('hypothesis_confidence')} "
                f"queue={info.get('queue_pending')} sem={info.get('semantic_score')}"
            )

        if graded is None:
            return None
        z = float(legacy_goal[2]) if legacy_goal is not None and len(legacy_goal) > 2 else 0.0
        return np.array([graded[0], graded[1], z], dtype=np.float64)

    def _is_stop_action(self, action: Tensor) -> bool:
        try:
            val = int(action.detach().cpu().view(-1)[0].item())
            return val == 0
        except Exception:
            return False

    def _pointnav(self, goal: np.ndarray, stop: bool = False) -> Tensor:
        """Gate STOP through Route A allow_stop (stricter than navigate)."""
        if not (self._aware_cfg.route_a_enabled and stop and self._target_hypothesis_memory.cfg.enabled):
            return super()._pointnav(goal, stop=stop)  # type: ignore[misc]

        from vlfm.obs_transformers.utils import image_resize
        from vlfm.policy.habitat_policies import TorchActionIDs

        masks = torch.tensor([self._num_steps != 0], dtype=torch.bool, device=self._device)
        if not np.array_equal(goal, self._last_goal):
            if np.linalg.norm(goal - self._last_goal) > 0.1:
                self._pointnav_policy.reset()
                masks = torch.zeros_like(masks)
            self._last_goal = goal
        robot_xy = self._observations_cache["robot_xy"]
        heading = self._observations_cache["robot_heading"]
        rho, theta = rho_theta(robot_xy, heading, goal)
        rho_theta_tensor = torch.tensor([[rho, theta]], device=self._device, dtype=torch.float32)
        obs_pointnav = {
            "depth": image_resize(
                self._observations_cache["nav_depth"],
                (self._depth_image_shape[0], self._depth_image_shape[1]),
                channels_last=True,
                interpolation_mode="area",
            ),
            "pointgoal_with_gps_compass": rho_theta_tensor,
        }
        self._policy_info["rho_theta"] = np.array([rho, theta])

        near_stop_zone = rho < self._pointnav_stop_radius
        if near_stop_zone:
            if self._target_commitment.allow_stop(self._target_object, rho, self._pointnav_stop_radius):
                self._called_stop = True
                self._route_a_info["stop_allowed"] = True
                if self._aware_cfg.log_tcp_decisions:
                    print(f"[RouteA] STOP allowed rho={rho:.2f}")
                return self._stop_action
            self._route_a_info["stop_allowed"] = False
            if self._aware_cfg.log_tcp_decisions:
                print(f"[RouteA] STOP blocked rho={rho:.2f} (need verified/high conf)")

        action = self._pointnav_policy.act(obs_pointnav, masks, deterministic=True)
        if near_stop_zone and self._is_stop_action(action):
            self._route_a_info["suppressed_pointnav_stop"] = True
            if self._aware_cfg.log_tcp_decisions:
                print(f"[RouteA] suppressed_pointnav_stop rho={rho:.2f}")
            return TorchActionIDs.TURN_LEFT.to(self._device)
        return action

    def _get_policy_info(self, detections: Any) -> dict:
        info = super()._get_policy_info(detections)
        if self._aware_cfg.route_a_enabled:
            summary = self._target_commitment.summary()
            mem = summary.get("memory", {})
            impact = summary.get("impact", {})
            queue = summary.get("queue", {})
            hyp = self._target_hypothesis_memory.get_active(self._target_object)
            info["route_a_enabled"] = 1.0
            info["route_a_navigate_allowed"] = float(bool(self._route_a_info.get("navigate_allowed")))
            info["route_a_blocked_fp_candidate"] = float(
                bool(self._route_a_info.get("blocked_false_positive_candidate"))
            )
            info["route_a_hypothesis_count"] = float(mem.get("count", 0))
            info["route_a_impact_change_rate"] = float(impact.get("decision_change_rate", 0.0))
            info["route_a_blocked_legacy_navigate"] = float(impact.get("blocked_legacy_navigate", 0))
            info["route_a_queue_pending"] = float(queue.get("pending", 0))
            info["route_a_queue_delivered"] = float(queue.get("delivered", 0))
            info["route_a_tcp_delay_steps"] = float(queue.get("delay_steps", self._aware_cfg.tcp_delay_steps))
            sem = summary.get("last_semantic") or {}
            if sem:
                info["route_a_semantic_score"] = float(sem.get("score", 0.0) or 0.0)
                info["route_a_semantic_consistency"] = float(sem.get("consistency", 0.0) or 0.0)
            if hyp is not None:
                info["route_a_hypothesis_confidence"] = float(hyp.confidence)
                info["route_a_hypothesis_state"] = hyp.state.value
                info["route_a_detection_count"] = float(hyp.detection_count)
            last_patch = summary.get("last_patch") or {}
            if last_patch:
                info["route_a_last_tcp_conf"] = float(last_patch.get("verification_confidence", 0.0) or 0.0)
                info["route_a_last_tcp_transition"] = str(last_patch.get("transition", ""))
                info["route_a_last_tcp_arb"] = str(last_patch.get("arbitration_result", ""))
                if last_patch.get("delay_age") is not None:
                    info["route_a_last_tcp_delay_age"] = float(last_patch["delay_age"])
            info["target_hypothesis_summary"] = self._target_hypothesis_memory.summary()
            info["route_a"] = dict(self._route_a_info)
        return info
