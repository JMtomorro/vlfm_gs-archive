"""Policy mixin that inserts optional GS active sensing actions."""

from dataclasses import dataclass, fields
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch
from depth_camera_filtering import filter_depth
from habitat_baselines.rl.ppo.policy import PolicyActionData
from omegaconf import DictConfig, OmegaConf

from vlfm.gs_active_perception.action_adapter import ActionAdapter, SelectedAction
from vlfm.gs_active_perception.debug_writer import DebugWriter
from vlfm.gs_active_perception.direction_selector import DirectionSelector
from vlfm.gs_active_perception.gaussian_memory import CameraIntrinsics, GaussianMemory
from vlfm.gs_active_perception.opacity_panorama import OpacityPanorama, OpacityPanoramaConfig
from vlfm.utils.geometry_utils import xyz_yaw_to_tf_matrix


@dataclass
class GSActiveConfig:
    enabled: bool = False
    backend: str = "gsplat"
    tau_opacity: float = 0.3
    dbscan_eps_deg: float = 8.0
    dbscan_min_samples: int = 10
    panorama_yaw_min_deg: float = -180.0
    panorama_yaw_max_deg: float = 180.0
    panorama_pitch_min_deg: float = -60.0
    panorama_pitch_max_deg: float = 60.0
    panorama_yaw_step_deg: float = 15.0
    panorama_pitch_step_deg: float = 15.0
    render_width: int = 120
    render_height: int = 150
    max_active_actions_per_decision: int = 1
    min_steps_between_active_sensing: int = 5
    min_low_opacity_cluster_area: int = 50
    max_extra_sensing_ratio: float = 0.15
    allow_turn_actions: bool = True
    allow_look_actions: bool = True
    debug: bool = True
    debug_dir: str = "outputs/gs_active_debug"

    @classmethod
    def from_config(cls, config: Any) -> "GSActiveConfig":
        if config is None:
            return cls()
        if isinstance(config, DictConfig):
            data = OmegaConf.to_container(config, resolve=True)
        elif isinstance(config, dict):
            data = dict(config)
        else:
            data = {}
        allowed = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in allowed})


class GSActivePerceptionMixin:
    def __init__(
        self,
        gs_active_config: Any = None,
        gs_active_orig_action_space: object = None,
        gs_active_action_names: Optional[Iterable[str]] = None,
        gs_active_turn_angle_deg: float = 30.0,
        gs_active_look_angle_deg: float = 30.0,
        gs_active_full_config: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._gs_active_cfg = GSActiveConfig.from_config(gs_active_config)
        self._gs_active_full_config = gs_active_full_config
        self._gs_memory: Optional[GaussianMemory] = None
        self._gs_panorama: Optional[OpacityPanorama] = None
        self._gs_selector: Optional[DirectionSelector] = None
        self._gs_debug_writer = DebugWriter(self._gs_active_cfg.debug, self._gs_active_cfg.debug_dir)
        self._gs_action_adapter = ActionAdapter.from_action_space(
            gs_active_orig_action_space,
            action_names=gs_active_action_names,
            turn_angle_deg=gs_active_turn_angle_deg,
            look_angle_deg=gs_active_look_angle_deg,
            allow_turn_actions=self._gs_active_cfg.allow_turn_actions,
            allow_look_actions=self._gs_active_cfg.allow_look_actions,
        )
        self._gs_restore_action: Optional[SelectedAction] = None
        self._gs_extra_action_count = 0
        self._gs_decision_count = 0
        self._gs_last_active_step = -10**9
        self._gs_config_written = False
        if self._gs_active_cfg.enabled:
            self._initialize_gs_active_components()

    def _reset(self) -> None:
        super()._reset()
        self._reset_gs_active_episode()

    def act(
        self,
        observations: Any,
        rnn_hidden_states: Any,
        prev_actions: Any,
        masks: torch.Tensor,
        deterministic: bool = False,
    ) -> PolicyActionData:
        if not self._gs_active_cfg.enabled:
            return super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)

        if masks[0].item() == 0:
            self._gs_restore_action = None

        if self._gs_restore_action is not None and masks[0].item():
            frame = self._extract_gs_frame(observations)
            self._update_gs_memory(frame)
            restore_action = self._gs_restore_action
            self._gs_restore_action = None
            self._record_extra_action(restore_action, None, frame, "restore_level_pitch", original_action=None)
            return PolicyActionData(
                actions=self._action_tensor(restore_action.action_id, prev_actions),
                rnn_hidden_states=rnn_hidden_states,
                policy_info=[self._minimal_policy_info(frame, restore_action.name, "restore_level_pitch")],
            )

        frame = self._extract_gs_frame(observations)
        self._ensure_gs_components()
        self._update_gs_memory(frame)
        pointnav_snapshot = self._snapshot_pointnav_state()
        was_initializing = not bool(getattr(self, "_done_initializing", False))
        action_data = super().act(observations, rnn_hidden_states, prev_actions, masks, deterministic)
        self._gs_decision_count += 1

        inserted = self._maybe_select_active_action(action_data, frame, was_initializing)
        if inserted is None:
            return action_data

        if self._gs_action_adapter.is_look(inserted.name):
            self._restore_pointnav_state(pointnav_snapshot)
            restore_action = self._gs_action_adapter.opposite_look_action(inserted.name)
            if restore_action is None:
                return action_data
            self._gs_restore_action = restore_action
        else:
            self._sync_pointnav_prev_action(inserted.action_id)

        original_action = int(action_data.actions.detach().cpu().reshape(-1)[0].item())
        action_data.actions = self._action_tensor(inserted.action_id, action_data.actions)
        if action_data.policy_info is None:
            action_data.policy_info = [{}]
        action_data.policy_info[0].update(self._active_policy_info(inserted, frame))
        self._record_extra_action(inserted, None, frame, inserted.reason, original_action=original_action)
        return action_data

    def _initialize_gs_active_components(self) -> None:
        self._gs_memory = GaussianMemory(backend=self._gs_active_cfg.backend)
        self._gs_panorama = OpacityPanorama(
            OpacityPanoramaConfig(
                tau_opacity=self._gs_active_cfg.tau_opacity,
                yaw_min_deg=self._gs_active_cfg.panorama_yaw_min_deg,
                yaw_max_deg=self._gs_active_cfg.panorama_yaw_max_deg,
                pitch_min_deg=self._gs_active_cfg.panorama_pitch_min_deg,
                pitch_max_deg=self._gs_active_cfg.panorama_pitch_max_deg,
                yaw_step_deg=self._gs_active_cfg.panorama_yaw_step_deg,
                pitch_step_deg=self._gs_active_cfg.panorama_pitch_step_deg,
                render_width=self._gs_active_cfg.render_width,
                render_height=self._gs_active_cfg.render_height,
            )
        )
        self._gs_selector = DirectionSelector(
            dbscan_eps_deg=self._gs_active_cfg.dbscan_eps_deg,
            dbscan_min_samples=self._gs_active_cfg.dbscan_min_samples,
            min_low_opacity_cluster_area=self._gs_active_cfg.min_low_opacity_cluster_area,
        )

    def _ensure_gs_components(self) -> None:
        if self._gs_memory is None or self._gs_panorama is None or self._gs_selector is None:
            self._initialize_gs_active_components()

    def _reset_gs_active_episode(self) -> None:
        if self._gs_memory is not None:
            self._gs_memory.reset()
        self._gs_restore_action = None
        self._gs_extra_action_count = 0
        self._gs_decision_count = 0
        self._gs_last_active_step = -10**9
        self._gs_config_written = False

    def _maybe_select_active_action(
        self,
        action_data: PolicyActionData,
        frame: Dict[str, Any],
        was_initializing: bool,
    ) -> Optional[SelectedAction]:
        if was_initializing:
            return None
        original_action = int(action_data.actions.detach().cpu().reshape(-1)[0].item())
        if self._gs_action_adapter.is_stop(original_action):
            return None
        if self._gs_decision_count - self._gs_last_active_step < self._gs_active_cfg.min_steps_between_active_sensing:
            return None
        if self._gs_extra_action_count + 1 > max(1.0, self._gs_active_cfg.max_extra_sensing_ratio * max(1, self._gs_decision_count)):
            return None
        if self._gs_memory is None or self._gs_panorama is None or self._gs_selector is None:
            return None
        if self._gs_memory.num_gaussians() == 0:
            return None

        panorama = self._gs_panorama.render(self._gs_memory, frame["pose"], frame["intrinsics"])
        selection = self._gs_selector.select(
            panorama.opacity_grid,
            panorama.low_opacity_mask,
            panorama.yaw_grid,
            panorama.pitch_grid,
        )
        if selection is None:
            self._gs_debug_writer.log_failure(
                {"step_id": self._gs_decision_count, "reason": "no_valid_low_opacity_cluster"},
                episode_id=None,
            )
            return None
        selected_action = self._gs_action_adapter.select_action(
            selection.target_yaw_delta_deg,
            selection.target_pitch_delta_deg,
        )
        if selected_action is None:
            self._gs_debug_writer.log_failure(
                {
                    "step_id": self._gs_decision_count,
                    "reason": "no_legal_camera_action",
                    "selected_yaw": selection.target_yaw_delta_deg,
                    "selected_pitch": selection.target_pitch_delta_deg,
                },
                episode_id=None,
            )
            return None
        self._gs_last_selection = selection
        self._gs_last_panorama = panorama
        return selected_action

    def _update_gs_memory(self, frame: Dict[str, Any]) -> None:
        self._ensure_gs_components()
        if self._gs_memory is None:
            return
        update = self._gs_memory.update(
            frame["rgb"],
            frame["depth"],
            frame["intrinsics"],
            frame["pose"],
            int(self._gs_decision_count),
        )
        self._gs_debug_writer.log_gaussian_count(update, episode_id=None)
        if not self._gs_config_written:
            config_to_write = self._gs_active_full_config if self._gs_active_full_config is not None else self._gs_active_cfg
            self._gs_debug_writer.write_config(config_to_write, episode_id=None)
            self._gs_config_written = True

    def _extract_gs_frame(self, observations: Any) -> Dict[str, Any]:
        rgb = observations["rgb"][0].detach().cpu().numpy()
        depth = observations["depth"][0]
        if isinstance(depth, torch.Tensor):
            depth = depth.detach().cpu().numpy()
        depth = np.squeeze(np.ascontiguousarray(depth, dtype=np.float32))
        if depth.ndim != 2:
            depth = depth.reshape(depth.shape[-2], depth.shape[-1])
        depth = filter_depth(depth.reshape(depth.shape[:2]), blur_type=None)
        x, y = observations["gps"][0].detach().cpu().numpy()
        yaw = float(observations["compass"][0].detach().cpu().item())
        camera_position = np.asarray([x, -y, self._camera_height], dtype=np.float32)
        pose = xyz_yaw_to_tf_matrix(camera_position, yaw).astype(np.float32)
        intrinsics = CameraIntrinsics(
            fx=float(self._fx),
            fy=float(self._fy),
            min_depth=float(self._min_depth),
            max_depth=float(self._max_depth),
        )
        return {"rgb": rgb, "depth": depth, "pose": pose, "intrinsics": intrinsics, "yaw": yaw}

    def _snapshot_pointnav_state(self) -> Optional[Dict[str, torch.Tensor]]:
        pointnav = getattr(self, "_pointnav_policy", None)
        if pointnav is None:
            return None
        return {
            "prev_actions": pointnav.pointnav_prev_actions.clone(),
            "hidden_states": pointnav.pointnav_test_recurrent_hidden_states.clone(),
        }

    def _restore_pointnav_state(self, snapshot: Optional[Dict[str, torch.Tensor]]) -> None:
        if snapshot is None:
            return
        pointnav = getattr(self, "_pointnav_policy", None)
        if pointnav is None:
            return
        pointnav.pointnav_prev_actions = snapshot["prev_actions"].clone()
        pointnav.pointnav_test_recurrent_hidden_states = snapshot["hidden_states"].clone()

    def _sync_pointnav_prev_action(self, action_id: int) -> None:
        pointnav = getattr(self, "_pointnav_policy", None)
        if pointnav is None or not hasattr(pointnav, "pointnav_prev_actions"):
            return
        pointnav.pointnav_prev_actions = torch.full_like(pointnav.pointnav_prev_actions, int(action_id))

    def _record_extra_action(
        self,
        inserted: SelectedAction,
        selection: Any,
        frame: Dict[str, Any],
        reason: str,
        original_action: Optional[int],
    ) -> None:
        self._gs_extra_action_count += 1
        self._gs_last_active_step = self._gs_decision_count
        selection = selection or getattr(self, "_gs_last_selection", None)
        panorama = getattr(self, "_gs_last_panorama", None)
        stats = {}
        if panorama is not None:
            stats = {
                "opacity_min": float(np.min(panorama.opacity_grid)),
                "opacity_max": float(np.max(panorama.opacity_grid)),
                "opacity_mean": float(np.mean(panorama.opacity_grid)),
            }
            self._gs_debug_writer.save_panorama(
                self._gs_decision_count,
                panorama.opacity_grid,
                panorama.low_opacity_mask,
                getattr(selection, "target_yaw_delta_deg", None),
                getattr(selection, "target_pitch_delta_deg", None),
                episode_id=None,
            )
        event = {
            "step_id": self._gs_decision_count,
            "episode_id": None,
            "scene_id": None,
            "original_vlfm_action": original_action,
            "inserted_action": inserted.name,
            "selected_yaw": getattr(selection, "target_yaw_delta_deg", None),
            "selected_pitch": getattr(selection, "target_pitch_delta_deg", None),
            "low_opacity_cluster_size": getattr(selection, "cluster_size", None),
            "current_camera_yaw": float(np.rad2deg(frame["yaw"])),
            "current_camera_pitch": 0.0,
            "opacity_statistics": stats,
            "reason": reason,
            "num_gaussians": None if self._gs_memory is None else self._gs_memory.num_gaussians(),
        }
        self._gs_debug_writer.log_active_action(event, episode_id=None)

    def _active_policy_info(self, inserted: SelectedAction, frame: Dict[str, Any]) -> Dict[str, Any]:
        selection = getattr(self, "_gs_last_selection", None)
        info = {
            "gs_active_action": inserted.name,
            "gs_active_reason": inserted.reason,
            "gs_active_yaw": getattr(selection, "target_yaw_delta_deg", 0.0),
            "gs_active_pitch": getattr(selection, "target_pitch_delta_deg", 0.0),
            "gs_active_cluster_size": getattr(selection, "cluster_size", 0),
        }
        return info

    def _minimal_policy_info(self, frame: Dict[str, Any], action_name: str, reason: str) -> Dict[str, Any]:
        robot_xy = frame["pose"][:2, 3]
        return {
            "target_object": str(getattr(self, "_target_object", "")).split("|")[0],
            "gps": str(robot_xy * np.asarray([1, -1])),
            "yaw": float(np.rad2deg(frame["yaw"])),
            "target_detected": False,
            "target_point_cloud": np.asarray([]),
            "nav_goal": getattr(self, "_last_goal", np.zeros(2)),
            "stop_called": getattr(self, "_called_stop", False),
            "render_below_images": ["target_object", "gs_active_debug"],
            "gs_active_debug": f"{action_name}: {reason}",
            "gs_active_action": action_name,
            "gs_active_reason": reason,
        }

    def _action_tensor(self, action_id: int, like: Any) -> torch.Tensor:
        if isinstance(like, torch.Tensor):
            return torch.full_like(like.reshape(1, -1), int(action_id))
        return torch.tensor([[int(action_id)]], dtype=torch.long)
