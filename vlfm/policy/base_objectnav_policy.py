# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np
import torch
from hydra.core.config_store import ConfigStore
from torch import Tensor

from vlfm.mapping.object_point_cloud_map import ObjectPointCloudMap
from vlfm.candidate_admission.types import AdmissionVerdict
from vlfm.mapping.obstacle_map import ObstacleMap
from vlfm.obs_transformers.utils import image_resize
from vlfm.oracle.oracle_config import OracleConfig
from vlfm.policy.utils.pointnav_policy import WrappedPointNavResNetPolicy
from vlfm.utils.geometry_utils import get_fov, rho_theta
from vlfm.vlm.blip2 import BLIP2Client
from vlfm.vlm.coco_classes import COCO_CLASSES
from vlfm.vlm.grounding_dino import GroundingDINOClient, ObjectDetections
from vlfm.vlm.sam import MobileSAMClient
from vlfm.vlm.yolov7 import YOLOv7Client

try:
    from habitat_baselines.common.tensor_dict import TensorDict

    from vlfm.policy.base_policy import BasePolicy
except Exception:

    class BasePolicy:  # type: ignore
        pass


class BaseObjectNavPolicy(BasePolicy):
    _target_object: str = ""
    _policy_info: Dict[str, Any] = {}
    _object_masks: Union[np.ndarray, Any] = None  # set by ._update_object_map()
    _stop_action: Union[Tensor, Any] = None  # MUST BE SET BY SUBCLASS
    _observations_cache: Dict[str, Any] = {}
    _non_coco_caption = ""
    _load_yolo: bool = True

    def __init__(
        self,
        pointnav_policy_path: str,
        depth_image_shape: Tuple[int, int],
        pointnav_stop_radius: float,
        object_map_erosion_size: float,
        detector_backend: str = "auto",
        visualize: bool = True,
        compute_frontiers: bool = True,
        min_obstacle_height: float = 0.15,
        max_obstacle_height: float = 0.88,
        agent_radius: float = 0.18,
        obstacle_map_area_threshold: float = 1.5,
        hole_area_thresh: int = 100000,
        use_vqa: bool = False,
        vqa_prompt: str = "Is this ",
        coco_threshold: float = 0.8,
        non_coco_threshold: float = 0.4,
        device: Union[str, torch.device, None] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if device is None:
            if torch.cuda.is_available():
                device = torch.device(f"cuda:{torch.cuda.current_device()}")
            else:
                device = torch.device("cpu")
        elif isinstance(device, str):
            device = torch.device(device)
        self._device = device
        self._object_detector = GroundingDINOClient(port=int(os.environ.get("GROUNDING_DINO_PORT", "12181")))
        self._coco_object_detector = YOLOv7Client(port=int(os.environ.get("YOLOV7_PORT", "12184")))
        self._mobile_sam = MobileSAMClient(port=int(os.environ.get("SAM_PORT", "12183")))
        self._use_vqa = use_vqa
        if use_vqa:
            self._vqa = BLIP2Client(port=int(os.environ.get("BLIP2_PORT", "12185")))
        self._pointnav_policy = WrappedPointNavResNetPolicy(pointnav_policy_path, device=self._device)
        self._object_map: ObjectPointCloudMap = ObjectPointCloudMap(erosion_size=object_map_erosion_size)
        self._depth_image_shape = tuple(depth_image_shape)
        self._pointnav_stop_radius = pointnav_stop_radius
        self._detector_backend = detector_backend
        self._visualize = visualize
        self._vqa_prompt = vqa_prompt
        self._coco_threshold = coco_threshold
        self._non_coco_threshold = non_coco_threshold

        self._num_steps = 0
        self._did_reset = False
        self._last_goal = np.zeros(2)
        self._done_initializing = False
        self._called_stop = False
        self._compute_frontiers = compute_frontiers
        self._oracle_cfg = OracleConfig.from_config(kwargs.get("oracle_config"))
        self._oracle_stats: Dict[str, Union[int, float, bool]] = {}
        self._consecutive_blocked_stop = 0
        self._prev_robot_xy: np.ndarray | None = None
        self._oracle_cumulative_path_length = 0.0
        self._oracle_path_length_at_first_block: float | None = None
        if compute_frontiers:
            self._obstacle_map = ObstacleMap(
                min_height=min_obstacle_height,
                max_height=max_obstacle_height,
                area_thresh=obstacle_map_area_threshold,
                agent_radius=agent_radius,
                hole_area_thresh=hole_area_thresh,
            )

    def _reset(self) -> None:
        self._target_object = ""
        self._pointnav_policy.reset()
        self._object_map.reset()
        self._last_goal = np.zeros(2)
        self._num_steps = 0
        self._done_initializing = False
        self._called_stop = False
        self._oracle_stats = {
            "stop_attempt_count": 0,
            "wrong_stop_attempt_count": 0,
            "blocked_wrong_stop_count": 0,
            "episodes_with_wrong_stop": 0,
            "repeated_stop_loop_count": 0,
            "first_block_step": None,
            "steps_after_first_block": 0,
            "path_length_after_first_block": 0.0,
            "remaining_budget_at_first_block": None,
            "candidate_count": 0,
            "true_candidate_passed_count": 0,
            "false_candidate_blocked_count": 0,
            "candidate_gt_unavailable_count": 0,
            "last_meter_triggered": 0,
            "trigger_step": None,
            "distance_at_trigger": None,
        }
        self._consecutive_blocked_stop = 0
        self._prev_robot_xy = None
        self._oracle_cumulative_path_length = 0.0
        self._oracle_path_length_at_first_block = None
        self._phase0_last_nav_mode = "unknown"
        if self._compute_frontiers:
            self._obstacle_map.reset()
        self._did_reset = True

    def act(
        self,
        observations: Dict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Tensor,
        deterministic: bool = False,
    ) -> Any:
        """
        Starts the episode by 'initializing' and allowing robot to get its bearings
        (e.g., spinning in place to get a good view of the scene).
        Then, explores the scene until it finds the target object.
        Once the target object is found, it navigates to the object.
        """
        self._pre_step(observations, masks)

        object_map_rgbd = self._observations_cache["object_map_rgbd"]
        detections = [
            self._update_object_map(rgb, depth, tf, min_depth, max_depth, fx, fy)
            for (rgb, depth, tf, min_depth, max_depth, fx, fy) in object_map_rgbd
        ]
        robot_xy = self._observations_cache["robot_xy"]
        goal = self._get_target_object_location(robot_xy)

        if not self._done_initializing:  # Initialize
            mode = "initialize"
            pointnav_action = self._initialize()
        elif goal is None:  # Haven't found target object yet
            mode = "explore"
            pointnav_action = self._explore(observations)
        else:
            mode = "navigate"
            pointnav_action = self._pointnav(goal[:2], stop=True)

        action_numpy = pointnav_action.detach().cpu().numpy()[0]
        if len(action_numpy) == 1:
            action_numpy = action_numpy[0]
        self._phase0_last_nav_mode = mode
        print(f"Step: {self._num_steps} | Mode: {mode} | Action: {action_numpy}")
        self._policy_info.update(self._get_policy_info(detections[0]))
        self._policy_info["nav_mode"] = mode
        self._policy_info["step_id"] = self._num_steps
        self._num_steps += 1

        self._observations_cache = {}
        self._did_reset = False

        return pointnav_action, rnn_hidden_states

    def _pre_step(self, observations: "TensorDict", masks: Tensor) -> None:
        assert masks.shape[1] == 1, "Currently only supporting one env at a time"
        if not self._did_reset and masks[0] == 0:
            self._reset()
            self._target_object = observations["objectgoal"]
        try:
            self._cache_observations(observations)
            self._update_oracle_path_tracking()
        except IndexError as e:
            print(e)
            print("Reached edge of map, stopping.")
            raise StopIteration
        self._policy_info = {}

    def _update_oracle_path_tracking(self) -> None:
        robot_xy = self._observations_cache.get("robot_xy")
        if robot_xy is None:
            return
        curr_xy = np.asarray(robot_xy, dtype=np.float64).reshape(-1)
        if curr_xy.size < 2:
            return
        curr_xy = curr_xy[:2]
        if self._prev_robot_xy is not None:
            self._oracle_cumulative_path_length += float(np.linalg.norm(curr_xy - self._prev_robot_xy))
        self._prev_robot_xy = curr_xy.copy()
        self._refresh_oracle_progress_stats()

    def _refresh_oracle_progress_stats(self) -> None:
        first_block_step = self._oracle_stats.get("first_block_step")
        if first_block_step is None:
            return
        step_idx = int(self._num_steps)
        self._oracle_stats["steps_after_first_block"] = max(step_idx - int(first_block_step), 0)
        if self._oracle_path_length_at_first_block is not None:
            self._oracle_stats["path_length_after_first_block"] = max(
                self._oracle_cumulative_path_length - self._oracle_path_length_at_first_block,
                0.0,
            )

    def _initialize(self) -> Tensor:
        raise NotImplementedError

    def _explore(self, observations: "TensorDict") -> Tensor:
        raise NotImplementedError

    def _get_target_object_location(self, position: np.ndarray) -> Union[None, np.ndarray]:
        if self._oracle_cfg.enabled and self._oracle_cfg.type == "last_meter":
            oracle_point = self._oracle_last_meter_point()
            if oracle_point is not None:
                return oracle_point
        if self._object_map.has_object(self._target_object):
            if self._oracle_cfg.enabled and self._oracle_cfg.type == "candidate_position":
                oracle_point = self._oracle_candidate_point()
                if oracle_point is not None:
                    if getattr(self, "_phase0_collector", None) is not None:
                        self._phase0_collector.record_oracle_event(
                            step_id=max(self._num_steps, 0),
                            oracle_type="candidate_position",
                            event_type="replace_target_point",
                            details={"oracle_target_point": oracle_point.astype(float).tolist()},
                        )
                    return oracle_point
            return self._object_map.get_best_object(self._target_object, position)
        else:
            return None

    def _get_policy_info(self, detections: ObjectDetections) -> Dict[str, Any]:
        if self._object_map.has_object(self._target_object):
            target_point_cloud = self._object_map.get_target_cloud(self._target_object)
        else:
            target_point_cloud = np.array([])
        policy_info = {
            "target_object": self._target_object.split("|")[0],
            "gps": str(self._observations_cache["robot_xy"] * np.array([1, -1])),
            "yaw": np.rad2deg(self._observations_cache["robot_heading"]),
            "target_detected": self._object_map.has_object(self._target_object),
            "target_point_cloud": target_point_cloud,
            "nav_goal": self._last_goal,
            "stop_called": self._called_stop,
            # don't render these on egocentric images when making videos:
            "render_below_images": [
                "target_object",
            ],
        }
        if self._oracle_cfg.enabled:
            self._refresh_oracle_progress_stats()
            policy_info["oracle"] = dict(self._oracle_stats)
            policy_info["oracle_type"] = self._oracle_cfg.type

        if not self._visualize:
            return policy_info

        annotated_depth = self._observations_cache["object_map_rgbd"][0][1] * 255
        annotated_depth = cv2.cvtColor(annotated_depth.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        if self._object_masks.sum() > 0:
            # If self._object_masks isn't all zero, get the object segmentations and
            # draw them on the rgb and depth images
            contours, _ = cv2.findContours(self._object_masks, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            annotated_rgb = cv2.drawContours(detections.annotated_frame, contours, -1, (255, 0, 0), 2)
            annotated_depth = cv2.drawContours(annotated_depth, contours, -1, (255, 0, 0), 2)
        else:
            annotated_rgb = self._observations_cache["object_map_rgbd"][0][0]
        policy_info["annotated_rgb"] = annotated_rgb
        policy_info["annotated_depth"] = annotated_depth

        if self._compute_frontiers:
            policy_info["obstacle_map"] = cv2.cvtColor(self._obstacle_map.visualize(), cv2.COLOR_BGR2RGB)

        if "DEBUG_INFO" in os.environ:
            policy_info["render_below_images"].append("debug")
            policy_info["debug"] = "debug: " + os.environ["DEBUG_INFO"]

        return policy_info

    def _get_object_detections(self, img: np.ndarray) -> ObjectDetections:
        target_classes = self._target_object.split("|")
        backend = self._detector_backend.strip().lower()
        has_coco = any(c in COCO_CLASSES for c in target_classes) and self._load_yolo
        has_non_coco = any(c not in COCO_CLASSES for c in target_classes)

        if backend == "yolov7":
            detections = self._coco_object_detector.predict(img)
            detections.filter_by_class(target_classes)
            detections.filter_by_conf(self._coco_threshold)
            return detections

        if backend == "grounding_dino":
            caption = self._non_coco_caption or " . ".join(target_classes).replace("|", " . ") + " ."
            detections = self._object_detector.predict(img, caption=caption)
            detections.filter_by_class(target_classes)
            detections.filter_by_conf(self._non_coco_threshold)
            return detections

        if backend != "auto":
            raise ValueError(f"Unsupported detector_backend={backend!r}")

        detections = self._coco_object_detector.predict(img) if has_coco else self._object_detector.predict(
            img, caption=self._non_coco_caption
        )
        detections.filter_by_class(target_classes)
        det_conf_threshold = self._coco_threshold if has_coco else self._non_coco_threshold
        detections.filter_by_conf(det_conf_threshold)

        if has_coco and has_non_coco and detections.num_detections == 0:
            detections = self._object_detector.predict(img, caption=self._non_coco_caption)
            detections.filter_by_class(target_classes)
            detections.filter_by_conf(self._non_coco_threshold)

        return detections

    def _is_stop_action(self, action: Tensor) -> bool:
        try:
            val = int(action.detach().cpu().view(-1)[0].item())
            return val == 0
        except Exception:
            return False

    def _oracle_stop_probe(self) -> tuple[bool, float | None]:
        probe = self._observations_cache.get("oracle_stop_probe")
        if probe is None:
            return False, None
        try:
            arr = np.asarray(probe, dtype=np.float32).reshape(-1)
            return bool(arr[0] >= 0.5), float(arr[1])
        except Exception:
            return False, None

    def _oracle_target_mask(self) -> np.ndarray | None:
        mask = self._observations_cache.get("oracle_target_mask")
        if mask is None:
            return None
        arr = np.asarray(mask)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim != 2:
            return None
        return arr

    def _oracle_candidate_mask_overlap(self, object_mask: np.ndarray) -> float | None:
        target_mask = self._oracle_target_mask()
        if target_mask is None:
            return None
        candidate_pixels = np.asarray(object_mask) > 0
        if candidate_pixels.shape != target_mask.shape or not np.any(candidate_pixels):
            return None
        return float(np.mean(target_mask[candidate_pixels] > 0))

    def _oracle_candidate_point(self) -> np.ndarray | None:
        point = self._observations_cache.get("oracle_candidate_point")
        if point is None:
            return None
        arr = np.asarray(point, dtype=np.float32).reshape(-1)
        if arr.size < 4 or arr[0] < 0.5:
            return None
        return np.asarray(arr[1:4], dtype=np.float64)

    def _oracle_last_meter_point(self) -> np.ndarray | None:
        probe = self._observations_cache.get("oracle_last_meter_probe")
        if probe is None:
            return None
        arr = np.asarray(probe, dtype=np.float32).reshape(-1)
        if arr.size < 6 or arr[0] < 0.5:
            return None
        distance = float(arr[1])
        point = np.asarray(arr[2:5], dtype=np.float64)
        if int(self._oracle_stats.get("last_meter_triggered", 0)) == 0:
            self._oracle_stats["last_meter_triggered"] = 1
            self._oracle_stats["trigger_step"] = max(int(self._num_steps), 0)
            self._oracle_stats["distance_at_trigger"] = distance
        if getattr(self, "_phase0_collector", None) is not None:
            self._phase0_collector.record_oracle_event(
                step_id=max(self._num_steps, 0),
                oracle_type="last_meter",
                event_type="handoff_last_meter",
                details={
                    "distance_at_trigger": distance,
                    "oracle_target_point": point.astype(float).tolist(),
                    "semantic_visible": bool(arr[5] >= 0.5),
                },
            )
        return point

    def _maybe_apply_oracle_candidate_validation(
        self,
        *,
        step_id: int,
        object_mask: np.ndarray,
        detector_confidence: float | None,
        detector_phrase: str | None,
    ) -> bool:
        if not (
            self._oracle_cfg.enabled
            and self._oracle_cfg.type in {"candidate_validate", "candidate_position"}
        ):
            return True

        self._oracle_stats["candidate_count"] = int(self._oracle_stats.get("candidate_count", 0)) + 1
        overlap = self._oracle_candidate_mask_overlap(object_mask)
        if overlap is None:
            self._oracle_stats["candidate_gt_unavailable_count"] = int(
                self._oracle_stats.get("candidate_gt_unavailable_count", 0)
            ) + 1
            if getattr(self, "_phase0_collector", None) is not None:
                self._phase0_collector.record_oracle_event(
                    step_id=step_id,
                    oracle_type=str(self._oracle_cfg.type),
                    event_type="candidate_gt_unavailable",
                    details={
                        "detector_confidence": detector_confidence,
                        "detector_phrase": detector_phrase,
                    },
                )
            return True

        if overlap >= float(self._oracle_cfg.candidate_mask_overlap_threshold):
            self._oracle_stats["true_candidate_passed_count"] = int(
                self._oracle_stats.get("true_candidate_passed_count", 0)
            ) + 1
            if getattr(self, "_phase0_collector", None) is not None:
                self._phase0_collector.record_oracle_event(
                    step_id=step_id,
                    oracle_type=str(self._oracle_cfg.type),
                    event_type="pass_true_candidate",
                    details={
                        "detector_confidence": detector_confidence,
                        "detector_phrase": detector_phrase,
                        "gt_mask_overlap": overlap,
                    },
                )
            return True

        self._oracle_stats["false_candidate_blocked_count"] = int(
            self._oracle_stats.get("false_candidate_blocked_count", 0)
        ) + 1
        if getattr(self, "_phase0_collector", None) is not None:
            self._phase0_collector.record_oracle_event(
                step_id=step_id,
                oracle_type=str(self._oracle_cfg.type),
                event_type="block_false_candidate",
                details={
                    "detector_confidence": detector_confidence,
                    "detector_phrase": detector_phrase,
                    "gt_mask_overlap": overlap,
                },
            )
        return False

    def _resume_action_after_blocked_stop(self) -> Tensor:
        from vlfm.policy.habitat_policies import TorchActionIDs

        action_name = str(self._oracle_cfg.deterministic_resume_action).lower()
        if action_name == "turn_right":
            return TorchActionIDs.TURN_RIGHT.to(self._device)
        if action_name == "move_forward":
            return TorchActionIDs.MOVE_FORWARD.to(self._device)
        return TorchActionIDs.TURN_LEFT.to(self._device)

    def _maybe_apply_oracle_stop(self, action: Tensor, *, action_source: str) -> Tensor:
        if not (self._oracle_cfg.enabled and self._oracle_cfg.type == "stop" and self._is_stop_action(action)):
            return action

        success_if_stop_now, distance_to_goal = self._oracle_stop_probe()
        self._oracle_stats["stop_attempt_count"] = int(self._oracle_stats.get("stop_attempt_count", 0)) + 1
        if getattr(self, "_phase0_collector", None) is not None:
            self._phase0_collector.record_stop_attempt_details(
                step_id=max(self._num_steps, 0),
                action_source=action_source,
                success_if_stop_now=success_if_stop_now,
                distance_to_goal=distance_to_goal,
                geodesic_to_goal=distance_to_goal,
                target_visible=bool(self._policy_info.get("target_detected", False)),
                candidate_semantic_correct=None,
                candidate_location_correct=None,
                commit_state="none",
            )

        if success_if_stop_now:
            self._consecutive_blocked_stop = 0
            return action

        self._oracle_stats["wrong_stop_attempt_count"] = int(self._oracle_stats.get("wrong_stop_attempt_count", 0)) + 1
        self._oracle_stats["blocked_wrong_stop_count"] = int(self._oracle_stats.get("blocked_wrong_stop_count", 0)) + 1
        self._oracle_stats["episodes_with_wrong_stop"] = 1
        if self._oracle_stats.get("first_block_step") is None:
            current_step = max(int(self._num_steps), 0)
            self._oracle_stats["first_block_step"] = current_step
            if self._oracle_cfg.episode_step_budget > 0:
                self._oracle_stats["remaining_budget_at_first_block"] = max(
                    int(self._oracle_cfg.episode_step_budget) - current_step,
                    0,
                )
            self._oracle_path_length_at_first_block = float(self._oracle_cumulative_path_length)
        self._refresh_oracle_progress_stats()
        self._consecutive_blocked_stop += 1
        if self._consecutive_blocked_stop > 1:
            self._oracle_stats["repeated_stop_loop_count"] = int(
                self._oracle_stats.get("repeated_stop_loop_count", 0)
            ) + 1

        replacement = self._resume_action_after_blocked_stop()
        if getattr(self, "_phase0_collector", None) is not None:
            self._phase0_collector.record_oracle_event(
                step_id=max(self._num_steps, 0),
                oracle_type="stop",
                event_type="block_wrong_stop",
                details={
                    "success_if_stop_now": success_if_stop_now,
                    "distance_to_goal": distance_to_goal,
                    "replacement_action": int(replacement.detach().cpu().view(-1)[0].item()),
                    "consecutive_blocked_stop": self._consecutive_blocked_stop,
                    "remaining_budget_at_first_block": self._oracle_stats.get("remaining_budget_at_first_block"),
                    "steps_after_first_block": self._oracle_stats.get("steps_after_first_block"),
                    "path_length_after_first_block": self._oracle_stats.get("path_length_after_first_block"),
                },
            )
        return replacement

    def _pointnav(self, goal: np.ndarray, stop: bool = False) -> Tensor:
        """
        Calculates rho and theta from the robot's current position to the goal using the
        gps and heading sensors within the observations and the given goal, then uses
        it to determine the next action to take using the pre-trained pointnav policy.

        Args:
            goal (np.ndarray): The goal to navigate to as (x, y), where x and y are in
                meters.
            stop (bool): Whether to stop if we are close enough to the goal.

        """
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
        if rho < self._pointnav_stop_radius and stop:
            action = self._maybe_apply_oracle_stop(self._stop_action, action_source="policy_or_pointnav")
            if self._is_stop_action(action):
                self._called_stop = True
            return action
        action = self._pointnav_policy.act(obs_pointnav, masks, deterministic=True)
        action = self._maybe_apply_oracle_stop(action, action_source="policy_or_pointnav")
        if not self._is_stop_action(action):
            self._consecutive_blocked_stop = 0
        return action

    def _update_object_map(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        tf_camera_to_episodic: np.ndarray,
        min_depth: float,
        max_depth: float,
        fx: float,
        fy: float,
    ) -> ObjectDetections:
        """
        Updates the object map with the given rgb and depth images, and the given
        transformation matrix from the camera to the episodic coordinate frame.

        Args:
            rgb (np.ndarray): The rgb image to use for updating the object map. Used for
                object detection and Mobile SAM segmentation to extract better object
                point clouds.
            depth (np.ndarray): The depth image to use for updating the object map. It
                is normalized to the range [0, 1] and has a shape of (height, width).
            tf_camera_to_episodic (np.ndarray): The transformation matrix from the
                camera to the episodic coordinate frame.
            min_depth (float): The minimum depth value (in meters) of the depth image.
            max_depth (float): The maximum depth value (in meters) of the depth image.
            fx (float): The focal length of the camera in the x direction.
            fy (float): The focal length of the camera in the y direction.

        Returns:
            ObjectDetections: The object detections from the object detector.
        """
        detections = self._get_object_detections(rgb)
        height, width = rgb.shape[:2]
        self._object_masks = np.zeros((height, width), dtype=np.uint8)
        if np.array_equal(depth, np.ones_like(depth)) and detections.num_detections > 0:
            depth = self._infer_depth(rgb, min_depth, max_depth)
            obs = list(self._observations_cache["object_map_rgbd"][0])
            obs[1] = depth
            self._observations_cache["object_map_rgbd"][0] = tuple(obs)
        for idx in range(len(detections.logits)):
            scale = torch.tensor([width, height, width, height], dtype=detections.boxes.dtype)
            bbox_denorm = (detections.boxes[idx] * scale).tolist()
            object_mask = self._mobile_sam.segment_bbox(rgb, bbox_denorm)

            detector_confidence = None
            detector_phrase = None
            try:
                detector_confidence = float(detections.logits[idx].item())
            except Exception:
                pass
            try:
                detector_phrase = str(detections.phrases[idx])
            except Exception:
                pass

            # If we are using vqa, then use the BLIP2 model to visually confirm whether
            # the contours are actually correct.

            if self._use_vqa:
                contours, _ = cv2.findContours(object_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                annotated_rgb = cv2.drawContours(rgb.copy(), contours, -1, (255, 0, 0), 2)
                question = f"Question: {self._vqa_prompt}"
                if not detections.phrases[idx].endswith("ing"):
                    question += "a "
                question += detections.phrases[idx] + "? Answer:"
                answer = self._vqa.ask(annotated_rgb, question)
                if not answer.lower().startswith("yes"):
                    continue

            self._object_masks[object_mask > 0] = 1
            target_class = self._target_object
            if self._candidate_admission_is_enabled():
                prepared = self._object_map.prepare_observation(
                    depth,
                    object_mask,
                    tf_camera_to_episodic,
                    min_depth,
                    max_depth,
                    fx,
                    fy,
                )
                if prepared is None:
                    continue
                observation = self._candidate_build_observation(
                    bbox_xyxy=np.asarray(bbox_denorm, dtype=np.float64),
                    detector_confidence=detector_confidence or 0.0,
                    detector_phrase=detector_phrase or "",
                    object_mask=object_mask,
                    prepared=prepared,
                    rgb=rgb,
                )
                decision = self._candidate_process_observation(observation)
                if decision.verdict == AdmissionVerdict.ACCEPT:
                    self._candidate_commit(target_class, decision)
                elif decision.verdict == AdmissionVerdict.REVOKE:
                    self._candidate_revoke(target_class, decision)
                continue

            if not self._maybe_apply_oracle_candidate_validation(
                step_id=max(self._num_steps, 0),
                object_mask=object_mask,
                detector_confidence=detector_confidence,
                detector_phrase=detector_phrase,
            ):
                continue

            self._object_map.update_map(
                target_class,
                depth,
                object_mask,
                tf_camera_to_episodic,
                min_depth,
                max_depth,
                fx,
                fy,
            )

        cone_fov = get_fov(fx, depth.shape[1])
        self._object_map.update_explored(tf_camera_to_episodic, max_depth, cone_fov)

        return detections

    def _cache_observations(self, observations: "TensorDict") -> None:
        """Extracts the rgb, depth, and camera transform from the observations.

        Args:
            observations ("TensorDict"): The observations from the current timestep.
        """
        raise NotImplementedError

    def _candidate_admission_is_enabled(self) -> bool:
        return False

    def _candidate_build_observation(self, **kwargs: Any) -> Any:
        raise NotImplementedError

    def _candidate_process_observation(self, observation: Any) -> Any:
        raise NotImplementedError

    def _candidate_commit(self, target_class: str, decision: Any) -> None:
        raise NotImplementedError

    def _candidate_revoke(self, target_class: str, decision: Any) -> None:
        raise NotImplementedError

    def _infer_depth(self, rgb: np.ndarray, min_depth: float, max_depth: float) -> np.ndarray:
        """Infers the depth image from the rgb image.

        Args:
            rgb (np.ndarray): The rgb image to infer the depth from.

        Returns:
            np.ndarray: The inferred depth image.
        """
        raise NotImplementedError


@dataclass
class VLFMConfig:
    name: str = "HabitatITMPolicy"
    text_prompt: str = "Seems like there is a target_object ahead."
    pointnav_policy_path: str = "data/pointnav_weights.pth"
    depth_image_shape: Tuple[int, int] = (224, 224)
    pointnav_stop_radius: float = 0.9
    use_max_confidence: bool = False
    object_map_erosion_size: int = 5
    detector_backend: str = "auto"
    exploration_thresh: float = 0.0
    obstacle_map_area_threshold: float = 1.5  # in square meters
    min_obstacle_height: float = 0.61
    max_obstacle_height: float = 0.88
    hole_area_thresh: int = 100000
    use_vqa: bool = False
    vqa_prompt: str = "Is this "
    coco_threshold: float = 0.8
    non_coco_threshold: float = 0.4
    agent_radius: float = 0.18

    @classmethod  # type: ignore
    @property
    def kwaarg_names(cls) -> List[str]:
        # This returns all the fields listed above, except the name field
        return [f.name for f in fields(VLFMConfig) if f.name != "name"]


cs = ConfigStore.instance()
cs.store(group="policy", name="vlfm_config_base", node=VLFMConfig())
