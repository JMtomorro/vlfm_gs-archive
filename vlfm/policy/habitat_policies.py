# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union
import os

import numpy as np
import torch
from depth_camera_filtering import filter_depth
from frontier_exploration.base_explorer import BaseExplorer
from habitat.tasks.nav.object_nav_task import ObjectGoalSensor
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.common.tensor_dict import TensorDict
from habitat_baselines.config.default_structured_configs import (
    PolicyConfig,
)
from habitat_baselines.rl.ppo.policy import PolicyActionData
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from vlfm.utils.geometry_utils import xyz_yaw_to_tf_matrix
from vlfm.vlm.grounding_dino import ObjectDetections

from ..aware.aware_policy_mixin import AwarePolicyMixin
from .candidate_admission_policy_mixin import CandidateAdmissionPolicyMixin
from ..gs_active_perception.active_perception_policy_wrapper import GSActivePerceptionMixin
from ..mapping.obstacle_map import ObstacleMap
from .base_objectnav_policy import BaseObjectNavPolicy, VLFMConfig
from .itm_policy import ITMPolicy, ITMPolicyV2, ITMPolicyV3

HM3D_ID_TO_NAME = ["chair", "bed", "potted plant", "toilet", "tv", "couch"]
MP3D_ID_TO_NAME = [
    "chair",
    "table|dining table|coffee table|side table|desk",  # "table",
    "framed photograph",  # "picture",
    "cabinet",
    "pillow",  # "cushion",
    "couch",  # "sofa",
    "bed",
    "nightstand",  # "chest of drawers",
    "potted plant",  # "plant",
    "sink",
    "toilet",
    "stool",
    "towel",
    "tv",  # "tv monitor",
    "shower",
    "bathtub",
    "counter",
    "fireplace",
    "gym equipment",
    "seating",
    "clothes",
]


class TorchActionIDs:
    STOP = torch.tensor([[0]], dtype=torch.long)
    MOVE_FORWARD = torch.tensor([[1]], dtype=torch.long)
    TURN_LEFT = torch.tensor([[2]], dtype=torch.long)
    TURN_RIGHT = torch.tensor([[3]], dtype=torch.long)


class HabitatMixin:
    """This Python mixin only contains code relevant for running a BaseObjectNavPolicy
    explicitly within Habitat (vs. the real world, etc.) and will endow any parent class
    (that is a subclass of BaseObjectNavPolicy) with the necessary methods to run in
    Habitat.
    """

    _stop_action: Tensor = TorchActionIDs.STOP
    _start_yaw: Union[float, None] = None  # must be set by _reset() method
    _observations_cache: Dict[str, Any] = {}
    _policy_info: Dict[str, Any] = {}
    _compute_frontiers: bool = False

    def __init__(
        self,
        camera_height: float,
        min_depth: float,
        max_depth: float,
        camera_fov: float,
        image_width: int,
        dataset_type: str = "hm3d",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._camera_height = camera_height
        self._min_depth = min_depth
        self._max_depth = max_depth
        camera_fov_rad = np.deg2rad(camera_fov)
        self._camera_fov = camera_fov_rad
        self._fx = self._fy = image_width / (2 * np.tan(camera_fov_rad / 2))
        self._dataset_type = dataset_type

    @classmethod
    def from_config(cls, config: DictConfig, *args_unused: Any, **kwargs_unused: Any) -> "HabitatMixin":
        policy_config: VLFMPolicyConfig = config.habitat_baselines.rl.policy
        kwargs = {k: policy_config[k] for k in VLFMPolicyConfig.kwaarg_names}  # type: ignore

        # In habitat, we need the height of the camera to generate the camera transform
        sim_sensors_cfg = config.habitat.simulator.agents.main_agent.sim_sensors
        kwargs["camera_height"] = sim_sensors_cfg.rgb_sensor.position[1]

        # Synchronize the mapping min/max depth values with the habitat config
        kwargs["min_depth"] = sim_sensors_cfg.depth_sensor.min_depth
        kwargs["max_depth"] = sim_sensors_cfg.depth_sensor.max_depth
        kwargs["camera_fov"] = sim_sensors_cfg.depth_sensor.hfov
        kwargs["image_width"] = sim_sensors_cfg.depth_sensor.width

        # Only bother visualizing if we're actually going to save the video
        kwargs["visualize"] = len(config.habitat_baselines.eval.video_option) > 0

        if "hm3d" in config.habitat.dataset.data_path:
            kwargs["dataset_type"] = "hm3d"
        elif "mp3d" in config.habitat.dataset.data_path:
            kwargs["dataset_type"] = "mp3d"
        else:
            raise ValueError("Dataset type could not be inferred from habitat config")

        gpu_id = int(config.habitat_baselines.torch_gpu_id)
        kwargs["device"] = torch.device(
            f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
        )

        kwargs["gs_active_config"] = config.get("gs_active_perception", None)
        kwargs["gs_active_orig_action_space"] = kwargs_unused.get("orig_action_space", kwargs_unused.get("action_space"))
        kwargs["gs_active_action_names"] = _get_action_names_from_config(config)
        kwargs["gs_active_turn_angle_deg"] = _get_turn_angle_deg(config)
        kwargs["gs_active_look_angle_deg"] = _get_look_angle_deg(config)
        kwargs["gs_active_full_config"] = config
        kwargs["phase0_config"] = config.get("phase0_diagnosis", None)
        kwargs["candidate_admission_config"] = config.get("candidate_admission", None)
        kwargs["aware_config"] = config.get("aware", None)
        kwargs["target_hypothesis_config"] = config.get("target_hypothesis", None)
        oracle_cfg = config.get("oracle", None)
        oracle_cfg_dict: Dict[str, Any]
        if oracle_cfg is None:
            oracle_cfg_dict = {}
        else:
            oracle_cfg_dict = OmegaConf.to_container(oracle_cfg, resolve=True)  # type: ignore[assignment]
            if not isinstance(oracle_cfg_dict, dict):
                oracle_cfg_dict = {}
        oracle_cfg_dict["episode_step_budget"] = int(config.habitat.environment.max_episode_steps)
        kwargs["oracle_config"] = oracle_cfg_dict

        return cls(**kwargs)

    def act(
        self: Union["HabitatMixin", BaseObjectNavPolicy],
        observations: TensorDict,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: Tensor,
        deterministic: bool = False,
    ) -> PolicyActionData:
        """Converts object ID to string name, returns action as PolicyActionData"""
        object_id: int = observations[ObjectGoalSensor.cls_uuid][0].item()
        obs_dict = observations.to_tree()
        if self._dataset_type == "hm3d":
            obs_dict[ObjectGoalSensor.cls_uuid] = HM3D_ID_TO_NAME[object_id]
        elif self._dataset_type == "mp3d":
            obs_dict[ObjectGoalSensor.cls_uuid] = MP3D_ID_TO_NAME[object_id]
            self._non_coco_caption = " . ".join(MP3D_ID_TO_NAME).replace("|", " . ") + " ."
        else:
            raise ValueError(f"Dataset type {self._dataset_type} not recognized")
        parent_cls: BaseObjectNavPolicy = super()  # type: ignore
        try:
            action, rnn_hidden_states = parent_cls.act(obs_dict, rnn_hidden_states, prev_actions, masks, deterministic)
        except StopIteration:
            action = self._stop_action
        return PolicyActionData(
            actions=action,
            rnn_hidden_states=rnn_hidden_states,
            policy_info=[self._policy_info],
        )

    def _initialize(self) -> Tensor:
        """Turn left 30 degrees 12 times to get a 360 view at the beginning"""
        self._done_initializing = not self._num_steps < 11  # type: ignore
        return TorchActionIDs.TURN_LEFT

    def _reset(self) -> None:
        parent_cls: BaseObjectNavPolicy = super()  # type: ignore
        parent_cls._reset()
        self._start_yaw = None

    def _get_policy_info(self, detections: ObjectDetections) -> Dict[str, Any]:
        """Get policy info for logging"""
        parent_cls: BaseObjectNavPolicy = super()  # type: ignore
        info = parent_cls._get_policy_info(detections)

        if not self._visualize:  # type: ignore
            return info

        if self._start_yaw is None:
            self._start_yaw = self._observations_cache["habitat_start_yaw"]
        info["start_yaw"] = self._start_yaw
        return info

    def _cache_observations(self: Union["HabitatMixin", BaseObjectNavPolicy], observations: TensorDict) -> None:
        """Caches the rgb, depth, and camera transform from the observations.

        Args:
           observations (TensorDict): The observations from the current timestep.
        """
        if len(self._observations_cache) > 0:
            return
        rgb = observations["rgb"][0].cpu().numpy()
        depth = observations["depth"][0]
        if isinstance(depth, torch.Tensor):
            depth = depth.detach().cpu().numpy()
        depth = np.squeeze(np.ascontiguousarray(depth, dtype=np.float32))
        if depth.ndim != 2:
            depth = depth.reshape(depth.shape[-2], depth.shape[-1])
        x, y = observations["gps"][0].cpu().numpy()
        camera_yaw = observations["compass"][0].cpu().item()
        depth = filter_depth(depth.reshape(depth.shape[:2]), blur_type=None)
        # Habitat GPS makes west negative, so flip y
        camera_position = np.array([x, -y, self._camera_height])
        robot_xy = camera_position[:2]
        tf_camera_to_episodic = xyz_yaw_to_tf_matrix(camera_position, camera_yaw)

        self._obstacle_map: ObstacleMap
        if self._compute_frontiers:
            self._obstacle_map.update_map(
                depth,
                tf_camera_to_episodic,
                self._min_depth,
                self._max_depth,
                self._fx,
                self._fy,
                self._camera_fov,
            )
            frontiers = self._obstacle_map.frontiers
            self._obstacle_map.update_agent_traj(robot_xy, camera_yaw)
        else:
            if "frontier_sensor" in observations:
                frontiers = observations["frontier_sensor"][0].cpu().numpy()
            else:
                frontiers = np.array([])

        self._observations_cache = {
            "frontier_sensor": frontiers,
            "nav_depth": observations["depth"],  # for pointnav
            "robot_xy": robot_xy,
            "robot_heading": camera_yaw,
            "object_map_rgbd": [
                (
                    rgb,
                    depth,
                    tf_camera_to_episodic,
                    self._min_depth,
                    self._max_depth,
                    self._fx,
                    self._fy,
                )
            ],
            "value_map_rgbd": [
                (
                    rgb,
                    depth,
                    tf_camera_to_episodic,
                    self._min_depth,
                    self._max_depth,
                    self._camera_fov,
                )
            ],
            "habitat_start_yaw": observations["heading"][0].item(),
        }
        if "semantic" in observations:
            self._observations_cache["semantic"] = observations["semantic"][0].cpu().numpy()
        if "oracle_stop_probe" in observations:
            self._observations_cache["oracle_stop_probe"] = observations["oracle_stop_probe"][0].cpu().numpy()
        if "oracle_target_mask" in observations:
            self._observations_cache["oracle_target_mask"] = observations["oracle_target_mask"][0].cpu().numpy()
        if "oracle_candidate_point" in observations:
            self._observations_cache["oracle_candidate_point"] = observations["oracle_candidate_point"][0].cpu().numpy()
        if "oracle_last_meter_probe" in observations:
            self._observations_cache["oracle_last_meter_probe"] = observations["oracle_last_meter_probe"][0].cpu().numpy()


@baseline_registry.register_policy
class OracleFBEPolicy(HabitatMixin, BaseObjectNavPolicy):
    def _explore(self, observations: TensorDict) -> Tensor:
        explorer_key = [k for k in observations.keys() if k.endswith("_explorer")][0]
        pointnav_action = observations[explorer_key]
        return pointnav_action


@baseline_registry.register_policy
class SuperOracleFBEPolicy(HabitatMixin, BaseObjectNavPolicy):
    def act(
        self,
        observations: TensorDict,
        rnn_hidden_states: Any,  # can be anything because it is not used
        *args: Any,
        **kwargs: Any,
    ) -> PolicyActionData:
        return PolicyActionData(
            actions=observations[BaseExplorer.cls_uuid],
            rnn_hidden_states=rnn_hidden_states,
            policy_info=[self._policy_info],
        )


@baseline_registry.register_policy
class HabitatITMPolicy(HabitatMixin, ITMPolicy):
    pass


@baseline_registry.register_policy
class HabitatITMPolicyV2(HabitatMixin, ITMPolicyV2):
    def _get_best_frontier(
        self,
        observations: Any,
        frontiers: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        if not (self._oracle_cfg.enabled and self._oracle_cfg.type == "frontier_progress"):
            return super()._get_best_frontier(observations, frontiers)

        oracle_point = self._oracle_candidate_point()
        if oracle_point is None:
            return super()._get_best_frontier(observations, frontiers)

        sorted_pts, sorted_values = self._sort_frontiers_by_value(observations, frontiers)
        if len(sorted_pts) == 0:
            return super()._get_best_frontier(observations, frontiers)

        robot_xy = np.asarray(self._observations_cache["robot_xy"], dtype=np.float64)
        goal_xy = np.asarray(oracle_point[:2], dtype=np.float64)
        d_agent_goal = float(np.linalg.norm(robot_xy - goal_xy))
        lambda_cost = float(self._oracle_cfg.frontier_lambda_cost)
        oracle_scores = []
        for frontier in np.asarray(sorted_pts):
            frontier_xy = np.asarray(frontier[:2], dtype=np.float64)
            d_frontier_goal = float(np.linalg.norm(frontier_xy - goal_xy))
            d_agent_frontier = float(np.linalg.norm(frontier_xy - robot_xy))
            score = (d_agent_goal - d_frontier_goal) - lambda_cost * d_agent_frontier
            oracle_scores.append(score)

        best_idx = int(np.argmax(np.asarray(oracle_scores, dtype=np.float64)))
        best_frontier = np.asarray(sorted_pts[best_idx])
        best_value = float(sorted_values[best_idx])
        self._acyclic_enforcer.add_state_action(robot_xy, best_frontier, tuple(sorted_values[:2]))
        self._last_value = best_value
        self._last_frontier = best_frontier

        if getattr(self, "_phase0_collector", None) is not None:
            self._phase0_collector.record_oracle_event(
                step_id=max(self._num_steps, 0),
                oracle_type="frontier_progress",
                event_type="select_frontier_progress",
                details={
                    "oracle_frontier_id": str(self._frontier_id_for_point(best_frontier)),
                    "oracle_frontier_score": float(oracle_scores[best_idx]),
                    "oracle_changed_selection": bool(best_idx != 0),
                    "original_frontier_id": str(self._frontier_id_for_point(np.asarray(sorted_pts[0]))),
                    "original_frontier_rank": 0,
                    "oracle_frontier_rank": best_idx,
                    "frontier_candidate_count": int(len(sorted_pts)),
                    "oracle_positive_progress": bool(oracle_scores[best_idx] > 0.0),
                    "oracle_goal_xy": goal_xy.astype(float).tolist(),
                },
            )

        return best_frontier, best_value


@baseline_registry.register_policy
class HabitatITMPolicyV2Aware(AwarePolicyMixin, HabitatMixin, ITMPolicyV2):
    pass


@baseline_registry.register_policy
class HabitatITMPolicyV2CandidateAdmission(
    CandidateAdmissionPolicyMixin,
    HabitatMixin,
    ITMPolicyV2,
):
    pass


@baseline_registry.register_policy
class HabitatITMPolicyV2GSActive(GSActivePerceptionMixin, HabitatMixin, ITMPolicyV2):

    def _get_best_frontier(
        self,
        observations: Any,
        frontiers: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Override to inject slow-think panoramic ITM reranking when top frontiers are close."""
        sorted_pts, sorted_values = self._sort_frontiers_by_value(observations, frontiers)
        robot_xy = self._observations_cache["robot_xy"]
        best_frontier_idx = None
        top_two_values = tuple(sorted_values[:2])

        os.environ["DEBUG_INFO"] = ""
        if not np.array_equal(self._last_frontier, np.zeros(2)):
            curr_index = None
            for idx, p in enumerate(sorted_pts):
                if np.array_equal(p, self._last_frontier):
                    curr_index = idx
                    break
            if curr_index is None:
                from vlfm.utils.geometry_utils import closest_point_within_threshold
                closest_index = closest_point_within_threshold(sorted_pts, self._last_frontier, threshold=0.5)
                if closest_index != -1:
                    curr_index = closest_index
            if curr_index is not None:
                curr_value = sorted_values[curr_index]
                if curr_value + 0.01 > self._last_value:
                    print("Sticking to last point.")
                    os.environ["DEBUG_INFO"] += "Sticking to last point. "
                    best_frontier_idx = curr_index

        if best_frontier_idx is None:
            cfg = getattr(self, "_gs_active_cfg", None)
            slow_enabled = cfg is not None and getattr(cfg, "slow_think_enabled", False) and cfg.enabled
            if (
                slow_enabled
                and len(sorted_values) >= 2
                and abs(sorted_values[0] - sorted_values[1]) < cfg.slow_think_threshold
            ):
                reranked_idx = self._slow_think_rerank(sorted_pts, sorted_values, robot_xy)
                if reranked_idx is not None:
                    best_frontier_idx = reranked_idx
                    print(f"Slow-think reranked: frontier {best_frontier_idx}")
                    os.environ["DEBUG_INFO"] += "Slow-think reranked. "

        if best_frontier_idx is None:
            for idx, frontier in enumerate(sorted_pts):
                cyclic = self._acyclic_enforcer.check_cyclic(robot_xy, frontier, top_two_values)
                if cyclic:
                    print("Suppressed cyclic frontier.")
                    continue
                best_frontier_idx = idx
                break

        if best_frontier_idx is None:
            print("All frontiers are cyclic. Just choosing the closest one.")
            os.environ["DEBUG_INFO"] += "All frontiers are cyclic. "
            best_frontier_idx = max(
                range(len(frontiers)),
                key=lambda i: np.linalg.norm(frontiers[i] - robot_xy),
            )

        best_frontier = sorted_pts[best_frontier_idx]
        best_value = sorted_values[best_frontier_idx]
        self._acyclic_enforcer.add_state_action(robot_xy, best_frontier, top_two_values)
        self._last_value = best_value
        self._last_frontier = best_frontier
        os.environ["DEBUG_INFO"] += f" Best value: {best_value*100:.2f}%"
        return best_frontier, best_value

    def _slow_think_rerank(
        self,
        sorted_pts: np.ndarray,
        sorted_values: list,
        robot_xy: np.ndarray,
    ) -> "Optional[int]":
        """Use panoramic context (real RGB center + 3DGS sides) to rerank close frontiers."""
        panoramic = getattr(self, "_gs_last_panoramic_context", None)
        if panoramic is None or panoramic.size == 0:
            return None
        cfg = self._gs_active_cfg
        num_candidates = min(5, len(sorted_pts))
        candidates = sorted_pts[:num_candidates]
        heading = self._observations_cache.get("robot_heading", 0.0)
        panorama_width = panoramic.shape[1]
        panorama_height = panoramic.shape[0]
        crop_width = max(panorama_width // 6, 80)

        scores = []
        for frontier in candidates:
            dx = frontier[0] - robot_xy[0]
            dy = frontier[1] - robot_xy[1]
            angle_to_frontier = float(np.arctan2(-dy, dx) - heading)
            angle_deg = float(np.rad2deg(angle_to_frontier)) % 360.0
            if angle_deg > 180.0:
                angle_deg -= 360.0
            px = int(((angle_deg + 180.0) / 360.0) * panorama_width)
            px = max(crop_width // 2, min(px, panorama_width - crop_width // 2))
            x0 = px - crop_width // 2
            x1 = x0 + crop_width
            crop = panoramic[:, x0:x1, :]
            try:
                prompt = self._text_prompt.replace(
                    "target_object", self._target_object.replace("|", "/")
                )
                score = self._itm.cosine(crop, prompt)
                scores.append(float(score))
            except Exception:
                scores.append(0.0)

        if not scores or max(scores) < 0.01:
            return None
        weight = float(cfg.slow_think_weight)
        combined = []
        for i in range(num_candidates):
            original = float(sorted_values[i])
            slow = scores[i] if i < len(scores) else 0.0
            combined.append((1.0 - weight) * original + weight * slow)
        best_idx = int(np.argmax(combined))
        if best_idx != 0:
            print(f"Slow-think changed top frontier from 0 to {best_idx} "
                  f"(original={sorted_values[0]:.3f}, reranked={combined[best_idx]:.3f})")
        return best_idx


@baseline_registry.register_policy
class HabitatITMPolicyV3(HabitatMixin, ITMPolicyV3):
    pass


def _get_action_names_from_config(config: DictConfig) -> Union[list[str], None]:
    try:
        actions = config.habitat.task.actions
    except (AttributeError, KeyError):
        return None
    try:
        return list(actions.keys())
    except AttributeError:
        return None


def _get_turn_angle_deg(config: DictConfig) -> float:
    for path in (
        ("habitat", "simulator", "turn_angle"),
        ("habitat", "task", "lab_sensors", "base_explorer", "turn_angle"),
    ):
        value = _get_nested_config_value(config, path)
        if value is not None:
            return float(value)
    return 30.0


def _get_look_angle_deg(config: DictConfig) -> float:
    for action_name in ("look_up", "look_down"):
        value = _get_nested_config_value(config, ("habitat", "task", "actions", action_name, "tilt_angle"))
        if value is not None:
            return float(value)
    return 30.0


def _get_nested_config_value(config: DictConfig, path: tuple[str, ...]) -> Union[Any, None]:
    current: Any = config
    for key in path:
        try:
            current = current[key]
        except (AttributeError, KeyError, TypeError):
            return None
    return current


@dataclass
class VLFMPolicyConfig(VLFMConfig, PolicyConfig):
    pass


cs = ConfigStore.instance()
cs.store(group="habitat_baselines/rl/policy", name="vlfm_policy", node=VLFMPolicyConfig)
