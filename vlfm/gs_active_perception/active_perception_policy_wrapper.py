"""Policy mixin that inserts optional GS active sensing actions."""

from dataclasses import dataclass, fields
from typing import Any, Dict, Iterable, Optional

import numpy as np
import cv2
import torch
from depth_camera_filtering import filter_depth
from habitat_baselines.rl.ppo.policy import PolicyActionData
from omegaconf import DictConfig, OmegaConf

from vlfm.gs_active_perception.action_adapter import ActionAdapter, SelectedAction
from vlfm.gs_active_perception.debug_writer import DebugWriter, render_gs_panel, render_panorama_image
from vlfm.gs_active_perception.direction_selector import DirectionSelector
from vlfm.gs_active_perception.gaussian_memory import CameraIntrinsics, GaussianMemory
from vlfm.gs_active_perception.opacity_panorama import OpacityPanorama, OpacityPanoramaConfig
from vlfm.gs_active_perception.remote_client import GSRemoteClient
from vlfm.utils.geometry_utils import xyz_yaw_to_tf_matrix


@dataclass
class GSActiveConfig:
    enabled: bool = False
    backend: str = "gsplat"
    tau_opacity: float = 0.5
    dbscan_eps_deg: float = 16.0
    dbscan_min_samples: int = 2
    panorama_yaw_min_deg: float = -180.0
    panorama_yaw_max_deg: float = 180.0
    panorama_pitch_min_deg: float = -60.0
    panorama_pitch_max_deg: float = 60.0
    panorama_yaw_step_deg: float = 15.0
    panorama_pitch_step_deg: float = 15.0
    render_width: int = 120
    render_height: int = 150
    debug_render_width: int = 320
    debug_render_height: int = 240
    max_active_actions_per_decision: int = 1
    min_steps_between_active_sensing: int = 2
    min_low_opacity_cluster_area: int = 12
    max_extra_sensing_ratio: float = 0.25
    max_low_opacity_ratio_for_action: float = 0.7
    min_panorama_opacity_span_for_action: float = 0.03
    allow_turn_actions: bool = True
    allow_look_actions: bool = True
    preview_display_mode: str = "views"
    preview_yaw_offsets_deg: tuple[float, ...] = (120.0, 0.0, -120.0)
    preview_hfov_deg: float = 120.0
    preview_focal_scale: float = 0.45
    memory_max_points: int = 50000
    memory_sample_stride: int = 16
    memory_initial_opacity: float = 0.35
    memory_max_render_points: int = 12000
    panorama_max_render_points: int = 12000
    memory_scale_multiplier: float = 0.9
    memory_min_scale: float = 0.01
    memory_max_scale: float = 0.2
    memory_use_oriented_splats: bool = True
    memory_normal_scale_ratio: float = 0.15
    memory_sh_degree: int = 0
    memory_sh_viewdep_strength: float = 0.12
    remote_url: str = "http://127.0.0.1:18080"
    remote_timeout_sec: float = 10.0
    remote_backend: str = "gsplat"
    remote_include_debug_images: bool = True
    remote_strict: bool = False
    debug: bool = True
    debug_dir: str = "outputs/gs_active_debug"
    slow_think_enabled: bool = True
    slow_think_threshold: float = 0.05
    slow_think_weight: float = 0.3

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
        self._gs_remote: Optional[GSRemoteClient] = None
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
        self._gs_last_status = "disabled"
        self._gs_last_selection = None
        self._gs_last_panorama = None
        self._gs_last_render = None
        self._gs_last_previews = None
        self._gs_last_preview_panorama = None
        self._gs_last_num_gaussians = 0
        self._gs_last_update: Dict[str, Any] = {}
        self._gs_last_panoramic_context: Optional[np.ndarray] = None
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
            self._inject_gs_policy_info(action_data, frame, inserted=None)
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
        self._inject_gs_policy_info(action_data, frame, inserted)
        self._record_extra_action(inserted, None, frame, inserted.reason, original_action=original_action)
        return action_data

    def _initialize_gs_active_components(self) -> None:
        self._gs_selector = DirectionSelector(
            dbscan_eps_deg=self._gs_active_cfg.dbscan_eps_deg,
            dbscan_min_samples=self._gs_active_cfg.dbscan_min_samples,
            min_low_opacity_cluster_area=self._gs_active_cfg.min_low_opacity_cluster_area,
        )
        if self._using_remote_gs():
            self._gs_memory = None
            self._gs_panorama = None
            self._gs_remote = GSRemoteClient(
                self._gs_active_cfg.remote_url,
                timeout_sec=self._gs_active_cfg.remote_timeout_sec,
            )
            self._reset_remote_gs_service()
            return

        self._gs_memory = GaussianMemory(
            backend=self._gs_active_cfg.backend,
            max_points=self._gs_active_cfg.memory_max_points,
            sample_stride=self._gs_active_cfg.memory_sample_stride,
            initial_opacity=self._gs_active_cfg.memory_initial_opacity,
            max_render_points=self._gs_active_cfg.memory_max_render_points,
            scale_multiplier=self._gs_active_cfg.memory_scale_multiplier,
            min_scale=self._gs_active_cfg.memory_min_scale,
            max_scale=self._gs_active_cfg.memory_max_scale,
            use_oriented_splats=self._gs_active_cfg.memory_use_oriented_splats,
            normal_scale_ratio=self._gs_active_cfg.memory_normal_scale_ratio,
            sh_degree=self._gs_active_cfg.memory_sh_degree,
            sh_viewdep_strength=self._gs_active_cfg.memory_sh_viewdep_strength,
        )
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
        self._gs_remote = None

    def _ensure_gs_components(self) -> None:
        if self._using_remote_gs():
            if self._gs_remote is None or self._gs_selector is None:
                self._initialize_gs_active_components()
            return
        if self._gs_memory is None or self._gs_panorama is None or self._gs_selector is None:
            self._initialize_gs_active_components()

    def _reset_gs_active_episode(self) -> None:
        if self._gs_memory is not None:
            self._gs_memory.reset()
        if self._using_remote_gs() and self._gs_remote is not None:
            self._reset_remote_gs_service()
        self._gs_restore_action = None
        self._gs_extra_action_count = 0
        self._gs_decision_count = 0
        self._gs_last_active_step = -10**9
        self._gs_config_written = False
        self._gs_last_status = "episode_reset"
        self._gs_last_selection = None
        self._gs_last_panorama = None
        self._gs_last_render = None
        self._gs_last_previews = None
        self._gs_last_preview_panorama = None
        self._gs_last_num_gaussians = 0
        self._gs_last_update = {}
        self._gs_last_panoramic_context = None

    def _using_remote_gs(self) -> bool:
        return self._gs_active_cfg.backend.strip().lower() in {"rpc", "remote", "remote_gsplat"}

    def _reset_remote_gs_service(self) -> None:
        if self._gs_remote is None:
            return
        try:
            response = self._gs_remote.reset(self._remote_service_config())
            self._gs_last_status = "remote_reset"
            self._gs_last_update = {"backend": "rpc", "remote_response": response}
        except Exception as exc:
            self._gs_last_status = "remote_reset_failed"
            self._gs_last_update = {"backend": "rpc", "fallback_reason": str(exc)}
            self._gs_debug_writer.log_failure(
                {
                    "step_id": self._gs_decision_count,
                    "reason": "remote_reset_failed",
                    "error": str(exc),
                },
                episode_id=None,
            )
            if self._gs_active_cfg.remote_strict:
                raise

    def _remote_service_config(self) -> Dict[str, Any]:
        return {
            "backend": "rpc",
            "render_backend": self._gs_active_cfg.remote_backend,
            "tau_opacity": self._gs_active_cfg.tau_opacity,
            "panorama_yaw_min_deg": self._gs_active_cfg.panorama_yaw_min_deg,
            "panorama_yaw_max_deg": self._gs_active_cfg.panorama_yaw_max_deg,
            "panorama_pitch_min_deg": self._gs_active_cfg.panorama_pitch_min_deg,
            "panorama_pitch_max_deg": self._gs_active_cfg.panorama_pitch_max_deg,
            "panorama_yaw_step_deg": self._gs_active_cfg.panorama_yaw_step_deg,
            "panorama_pitch_step_deg": self._gs_active_cfg.panorama_pitch_step_deg,
            "render_width": self._gs_active_cfg.render_width,
            "render_height": self._gs_active_cfg.render_height,
            "debug_render_width": self._gs_active_cfg.debug_render_width,
            "debug_render_height": self._gs_active_cfg.debug_render_height,
            "preview_display_mode": self._gs_active_cfg.preview_display_mode,
            "preview_yaw_offsets_deg": list(self._gs_active_cfg.preview_yaw_offsets_deg),
            "preview_hfov_deg": self._gs_active_cfg.preview_hfov_deg,
            "preview_focal_scale": self._gs_active_cfg.preview_focal_scale,
            "max_points": self._gs_active_cfg.memory_max_points,
            "sample_stride": self._gs_active_cfg.memory_sample_stride,
            "initial_opacity": self._gs_active_cfg.memory_initial_opacity,
            "max_render_points": self._gs_active_cfg.memory_max_render_points,
            "scale_multiplier": self._gs_active_cfg.memory_scale_multiplier,
            "min_scale": self._gs_active_cfg.memory_min_scale,
            "max_scale": self._gs_active_cfg.memory_max_scale,
            "use_oriented_splats": self._gs_active_cfg.memory_use_oriented_splats,
            "normal_scale_ratio": self._gs_active_cfg.memory_normal_scale_ratio,
            "sh_degree": self._gs_active_cfg.memory_sh_degree,
            "sh_viewdep_strength": self._gs_active_cfg.memory_sh_viewdep_strength,
        }

    def _maybe_select_active_action(
        self,
        action_data: PolicyActionData,
        frame: Dict[str, Any],
        was_initializing: bool,
    ) -> Optional[SelectedAction]:
        if was_initializing:
            self._gs_last_status = "skip_initialize_spin"
            return None
        original_action = int(action_data.actions.detach().cpu().reshape(-1)[0].item())
        if self._gs_action_adapter.is_stop(original_action):
            self._gs_last_status = "skip_stop_action"
            return None
        if self._gs_decision_count - self._gs_last_active_step < self._gs_active_cfg.min_steps_between_active_sensing:
            self._gs_last_status = "skip_cooldown"
            return None
        if self._gs_extra_action_count + 1 > max(1.0, self._gs_active_cfg.max_extra_sensing_ratio * max(1, self._gs_decision_count)):
            self._gs_last_status = "skip_budget_limit"
            return None
        if self._using_remote_gs():
            return self._maybe_select_remote_action(frame)

        if self._gs_memory is None or self._gs_panorama is None or self._gs_selector is None:
            self._gs_last_status = "skip_missing_components"
            return None
        if self._gs_memory.num_gaussians() == 0:
            self._gs_last_status = "skip_empty_memory"
            return None

        import time as _time
        _t1 = _time.perf_counter()
        panorama = self._gs_panorama.render(self._gs_memory, frame["pose"], frame["intrinsics"])
        _t2 = _time.perf_counter()
        self._gs_last_panorama = panorama
        self._gs_last_previews = self._render_gs_previews(frame)
        _t3 = _time.perf_counter()
        self._gs_last_panoramic_context = self.build_panoramic_context(frame)
        # Use center preview (real RGB) as debug render to avoid extra gsplat call
        if self._gs_last_previews and len(self._gs_last_previews) > 1:
            center = self._gs_last_previews[1]  # index 1 = yaw_offset=0 (real RGB)
            self._gs_last_render = center
        else:
            self._gs_last_render = None
        print(f"[GS-PERF] panorama={(_t2-_t1)*1000:.0f}ms previews={(_t3-_t2)*1000:.0f}ms pts={self._gs_memory.num_gaussians()}", flush=True)
        self._gs_last_active_step = self._gs_decision_count
        self._gs_last_preview_panorama = (
            self._render_preview_panorama(frame)
            if self._gs_active_cfg.preview_display_mode.strip().lower() == "strip"
            else None
        )
        return self._select_action_from_panorama(panorama)

    def _maybe_select_remote_action(self, frame: Dict[str, Any]) -> Optional[SelectedAction]:
        if self._gs_remote is None or self._gs_selector is None:
            self._gs_last_status = "skip_missing_remote_components"
            return None
        try:
            result = self._gs_remote.query(
                frame,
                int(self._gs_decision_count),
                include_debug_images=self._gs_active_cfg.remote_include_debug_images,
            )
        except Exception as exc:
            self._gs_last_status = "remote_query_failed"
            self._gs_last_update = {"backend": "rpc", "fallback_reason": str(exc)}
            self._gs_debug_writer.log_failure(
                {
                    "step_id": self._gs_decision_count,
                    "reason": "remote_query_failed",
                    "error": str(exc),
                },
                episode_id=None,
            )
            if self._gs_active_cfg.remote_strict:
                raise
            return None

        remote_last_update = dict(result.metadata.get("last_update", {}) or {})
        merged_update = dict(remote_last_update)
        merged_update.update(
            {
                key: value
                for key, value in result.metadata.items()
                if key != "last_update"
            }
        )
        self._gs_last_update = merged_update
        self._gs_last_num_gaussians = int(result.metadata.get("num_gaussians", self._gs_last_num_gaussians) or 0)
        if result.panorama is None:
            self._gs_last_status = str(result.metadata.get("status", "remote_no_panorama"))
            return None
        self._gs_last_panorama = result.panorama
        self._gs_last_render = result.front_render
        self._gs_last_previews = result.previews
        self._gs_last_panoramic_context = self.build_panoramic_context(frame)
        self._gs_last_preview_panorama = result.preview_panorama
        return self._select_action_from_panorama(result.panorama)

    def _select_action_from_panorama(self, panorama: Any) -> Optional[SelectedAction]:
        if self._gs_selector is None:
            self._gs_last_status = "skip_missing_selector"
            return None
        panorama_stats = {
            "opacity_min": float(np.min(panorama.opacity_grid)),
            "opacity_max": float(np.max(panorama.opacity_grid)),
            "opacity_mean": float(np.mean(panorama.opacity_grid)),
            "low_opacity_cells": int(np.sum(panorama.low_opacity_mask)),
        }
        total_cells = max(1, int(panorama.opacity_grid.size))
        low_opacity_ratio = float(panorama_stats["low_opacity_cells"]) / float(total_cells)
        opacity_span = float(panorama_stats["opacity_max"] - panorama_stats["opacity_min"])
        if low_opacity_ratio > self._gs_active_cfg.max_low_opacity_ratio_for_action:
            self._gs_last_selection = None
            self._gs_last_status = "skip_global_low_opacity"
            self._gs_debug_writer.save_panorama(
                self._gs_decision_count,
                panorama.opacity_grid,
                panorama.low_opacity_mask,
                selected_yaw=None,
                selected_pitch=None,
                episode_id=None,
            )
            self._gs_debug_writer.log_failure(
                {
                    "step_id": self._gs_decision_count,
                    "reason": "skip_global_low_opacity",
                    "panorama_stats": panorama_stats,
                    "low_opacity_ratio": low_opacity_ratio,
                },
                episode_id=None,
            )
            return None
        if opacity_span < self._gs_active_cfg.min_panorama_opacity_span_for_action:
            self._gs_last_selection = None
            self._gs_last_status = "skip_low_panorama_contrast"
            self._gs_debug_writer.save_panorama(
                self._gs_decision_count,
                panorama.opacity_grid,
                panorama.low_opacity_mask,
                selected_yaw=None,
                selected_pitch=None,
                episode_id=None,
            )
            self._gs_debug_writer.log_failure(
                {
                    "step_id": self._gs_decision_count,
                    "reason": "skip_low_panorama_contrast",
                    "panorama_stats": panorama_stats,
                    "opacity_span": opacity_span,
                },
                episode_id=None,
            )
            return None
        selection = self._gs_selector.select(
            panorama.opacity_grid,
            panorama.low_opacity_mask,
            panorama.yaw_grid,
            panorama.pitch_grid,
        )
        if selection is None:
            self._gs_last_selection = None
            self._gs_last_status = "no_valid_low_opacity_cluster"
            self._gs_debug_writer.save_panorama(
                self._gs_decision_count,
                panorama.opacity_grid,
                panorama.low_opacity_mask,
                selected_yaw=None,
                selected_pitch=None,
                episode_id=None,
            )
            self._gs_debug_writer.log_failure(
                {
                    "step_id": self._gs_decision_count,
                    "reason": "no_valid_low_opacity_cluster",
                    "panorama_stats": panorama_stats,
                },
                episode_id=None,
            )
            return None
        selected_action = self._gs_action_adapter.select_action(
            selection.target_yaw_delta_deg,
            selection.target_pitch_delta_deg,
        )
        if selected_action is None:
            self._gs_last_selection = selection
            self._gs_last_status = "no_legal_camera_action"
            self._gs_debug_writer.log_failure(
                {
                    "step_id": self._gs_decision_count,
                    "reason": "no_legal_camera_action",
                    "selected_yaw": selection.target_yaw_delta_deg,
                    "selected_pitch": selection.target_pitch_delta_deg,
                    "panorama_stats": panorama_stats,
                },
                episode_id=None,
            )
            return None
        self._gs_last_selection = selection
        self._gs_last_panorama = panorama
        self._gs_last_status = f"selected_{selected_action.name.lower()}"
        return selected_action

    def _update_gs_memory(self, frame: Dict[str, Any]) -> None:
        import time as _time
        _t0 = _time.perf_counter()
        self._ensure_gs_components()
        if self._using_remote_gs():
            if self._gs_remote is None:
                return
            try:
                update = self._gs_remote.update(frame, int(self._gs_decision_count))
                remote_last_update = dict(update.get("last_update", {}) or {})
                merged_update = dict(remote_last_update)
                merged_update.update({key: value for key, value in update.items() if key != "last_update"})
                self._gs_last_update = merged_update
                self._gs_last_num_gaussians = int(update.get("num_gaussians", self._gs_last_num_gaussians) or 0)
                self._gs_debug_writer.log_gaussian_count(update, episode_id=None)
            except Exception as exc:
                self._gs_last_status = "remote_update_failed"
                self._gs_last_update = {"backend": "rpc", "fallback_reason": str(exc)}
                self._gs_debug_writer.log_failure(
                    {
                        "step_id": self._gs_decision_count,
                        "reason": "remote_update_failed",
                        "error": str(exc),
                    },
                    episode_id=None,
                )
                if self._gs_active_cfg.remote_strict:
                    raise
            if not self._gs_config_written:
                config_to_write = self._gs_active_full_config if self._gs_active_full_config is not None else self._gs_active_cfg
                self._gs_debug_writer.write_config(config_to_write, episode_id=None)
                self._gs_config_written = True
            return

        if self._gs_memory is None:
            return
        update = self._gs_memory.update(
            frame["rgb"],
            frame["depth"],
            frame["intrinsics"],
            frame["pose"],
            int(self._gs_decision_count),
        )
        self._gs_last_num_gaussians = self._gs_memory.num_gaussians()
        self._gs_last_update = dict(update)
        _elapsed = _time.perf_counter() - _t0
        if self._gs_decision_count % 10 == 0:
            print(f"[GS-PERF] step={self._gs_decision_count} update={_elapsed*1000:.0f}ms pts={self._gs_last_num_gaussians}", flush=True)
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
            "num_gaussians": self._get_gs_num_gaussians(),
        }
        self._gs_debug_writer.log_active_action(event, episode_id=None)

    def _inject_gs_policy_info(
        self,
        action_data: PolicyActionData,
        frame: Dict[str, Any],
        inserted: Optional[SelectedAction],
    ) -> None:
        if action_data.policy_info is None:
            action_data.policy_info = [{}]
        action_data.policy_info[0].update(self._active_policy_info(inserted, frame))

    def _active_policy_info(self, inserted: Optional[SelectedAction], frame: Dict[str, Any]) -> Dict[str, Any]:
        selection = getattr(self, "_gs_last_selection", None)
        panorama = getattr(self, "_gs_last_panorama", None)
        render = getattr(self, "_gs_last_render", None)
        previews = getattr(self, "_gs_last_previews", None)
        preview_panorama = getattr(self, "_gs_last_preview_panorama", None)
        render_below = list(self._merge_render_below_images(getattr(self, "_policy_info", {}).get("render_below_images", [])))
        render_below.append("gs_active_debug")
        info = {
            "render_below_images": render_below,
            "gs_active_action": "" if inserted is None else inserted.name,
            "gs_active_reason": self._gs_last_status if inserted is None else inserted.reason,
            "gs_active_yaw": getattr(selection, "target_yaw_delta_deg", 0.0),
            "gs_active_pitch": getattr(selection, "target_pitch_delta_deg", 0.0),
            "gs_active_cluster_size": getattr(selection, "cluster_size", 0),
            "gs_active_debug": self._format_gs_debug_text(inserted, panorama),
        }
        if panorama is not None:
            if (
                render is not None
                and "opacity" in render
                and ((previews is not None and len(previews) > 0) or preview_panorama is not None)
            ):
                preview_debug = (
                    preview_panorama
                    if self._gs_active_cfg.preview_display_mode.strip().lower() == "strip" and preview_panorama is not None
                    else previews
                )
                info["gs_panorama"] = render_gs_panel(
                    preview_debug,
                    panorama.opacity_grid,
                    panorama.low_opacity_mask,
                    selected_yaw=getattr(selection, "target_yaw_delta_deg", None),
                    selected_pitch=getattr(selection, "target_pitch_delta_deg", None),
                    yaw_grid=panorama.yaw_grid,
                    pitch_grid=panorama.pitch_grid,
                )
            else:
                info["gs_panorama"] = render_panorama_image(
                    panorama.opacity_grid,
                    panorama.low_opacity_mask,
                    selected_yaw=getattr(selection, "target_yaw_delta_deg", None),
                    selected_pitch=getattr(selection, "target_pitch_delta_deg", None),
                    yaw_grid=panorama.yaw_grid,
                    pitch_grid=panorama.pitch_grid,
                    upscale=10,
                )
        return info

    def _render_gs_previews(self, frame: Dict[str, Any]) -> list[Dict[str, np.ndarray]]:
        if self._gs_memory is None or frame.get("intrinsics") is None:
            return []
        yaw_offsets = tuple(float(v) for v in self._gs_active_cfg.preview_yaw_offsets_deg)
        intrinsics = self._preview_intrinsics(
            frame["intrinsics"],
            self._gs_active_cfg.debug_render_width,
            self._gs_active_cfg.debug_render_height,
        )
        previews: list[Dict[str, np.ndarray]] = []
        for yaw_offset in yaw_offsets:
            if abs(yaw_offset) < 1e-3:
                previews.append(self._real_rgb_as_preview(frame))
            else:
                preview_pose = self._pose_with_yaw_offset(frame["pose"], np.deg2rad(yaw_offset))
                rendered = self._gs_memory.render(
                    preview_pose,
                    intrinsics,
                    self._gs_active_cfg.debug_render_width,
                    self._gs_active_cfg.debug_render_height,
                )
                previews.append(rendered)
        return previews

    def _real_rgb_as_preview(self, frame: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Use current real RGB observation as the center preview (always sharp)."""
        rgb = np.asarray(frame["rgb"], dtype=np.float32)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        h, w = self._gs_active_cfg.debug_render_height, self._gs_active_cfg.debug_render_width
        if rgb.shape[0] != h or rgb.shape[1] != w:
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        opacity = np.ones((h, w), dtype=np.float32)
        return {"rgb": rgb, "opacity": opacity}

    def build_panoramic_context(self, frame: Dict[str, Any]) -> Optional[np.ndarray]:
        """Build a 360-degree panoramic context: left(3DGS) + center(real RGB) + right(3DGS).

        Returns an RGB uint8 image of shape (H, W*3, 3) or None if unavailable.
        """
        if not self._gs_active_cfg.enabled:
            return None
        previews = getattr(self, "_gs_last_previews", None)
        if previews is None or len(previews) < 3:
            return None
        tiles = []
        for p in previews:
            rgb = np.asarray(p.get("rgb", np.zeros((1, 1, 3))), dtype=np.float32)
            if rgb.max() > 1.0:
                rgb = rgb / 255.0
            tiles.append((rgb * 255.0).clip(0, 255).astype(np.uint8))
        panorama = np.concatenate(tiles, axis=1)
        return panorama

    def _render_preview_panorama(self, frame: Dict[str, Any]) -> Optional[Dict[str, np.ndarray]]:
        if self._gs_memory is None or frame.get("intrinsics") is None:
            return None
        segment_count = 36
        width = self._gs_active_cfg.debug_render_width * 3
        height = self._gs_active_cfg.debug_render_height
        step_width = max(8, int(np.ceil(float(width) / float(segment_count))))
        crop_width = max(step_width, 12)
        render_width = max(crop_width * 6, 192)
        render_height = max(int(height), 120)
        intrinsics = self._preview_intrinsics_for_hfov(frame["intrinsics"], render_width, render_height, 20.0)
        panorama_rgb = np.zeros((render_height, width, 3), dtype=np.float32)
        panorama_opacity = np.zeros((render_height, width), dtype=np.float32)
        yaws = np.linspace(180.0, -180.0, num=segment_count, endpoint=False, dtype=np.float32)
        for idx, yaw_deg in enumerate(yaws):
            preview_pose = self._pose_with_yaw_offset(frame["pose"], np.deg2rad(float(yaw_deg)))
            rendered = self._gs_memory.render(
                preview_pose,
                intrinsics,
                render_width,
                render_height,
            )
            rgb = np.asarray(rendered["rgb"], dtype=np.float32)
            opacity = np.asarray(rendered["opacity"], dtype=np.float32)
            center = render_width // 2
            half = crop_width // 2
            x0 = max(0, center - half)
            x1 = min(render_width, x0 + crop_width)
            x0 = max(0, x1 - crop_width)
            rgb_crop = rgb[:, x0:x1, :]
            opacity_crop = opacity[:, x0:x1]
            local_width = rgb_crop.shape[1]
            start = idx * step_width
            end = min(start + local_width, width)
            take = max(0, end - start)
            if take <= 0:
                continue
            panorama_rgb[:, start:end, :] = rgb_crop[:, :take, :]
            panorama_opacity[:, start:end] = opacity_crop[:, :take]
        if not np.any(panorama_opacity > 0):
            return None
        return {
            "rgb": panorama_rgb,
            "opacity": panorama_opacity,
        }

    @staticmethod
    def _scaled_intrinsics(intrinsics: CameraIntrinsics, focal_scale: float) -> CameraIntrinsics:
        scale = max(1e-3, float(focal_scale))
        return CameraIntrinsics(
            fx=float(intrinsics.fx) * scale,
            fy=float(intrinsics.fy) * scale,
            min_depth=float(intrinsics.min_depth),
            max_depth=float(intrinsics.max_depth),
        )

    def _preview_intrinsics(self, intrinsics: CameraIntrinsics, width: int, height: int) -> CameraIntrinsics:
        hfov_deg = float(getattr(self._gs_active_cfg, "preview_hfov_deg", 0.0) or 0.0)
        return self._preview_intrinsics_for_hfov(intrinsics, width, height, hfov_deg)

    def _preview_intrinsics_for_hfov(
        self,
        intrinsics: CameraIntrinsics,
        width: int,
        height: int,
        hfov_deg: float,
    ) -> CameraIntrinsics:
        if hfov_deg > 1e-3:
            hfov_rad = np.deg2rad(hfov_deg)
            focal = (float(width) * 0.5) / max(np.tan(hfov_rad * 0.5), 1e-3)
            return CameraIntrinsics(
                fx=float(focal),
                fy=float(focal),
                min_depth=float(intrinsics.min_depth),
                max_depth=float(intrinsics.max_depth),
            )
        return self._scaled_intrinsics(intrinsics, float(self._gs_active_cfg.preview_focal_scale))

    @staticmethod
    def _pose_with_yaw_offset(pose: np.ndarray, yaw_offset_rad: float) -> np.ndarray:
        out = np.asarray(pose, dtype=np.float32).copy()
        c = float(np.cos(yaw_offset_rad))
        s = float(np.sin(yaw_offset_rad))
        yaw_rot = np.asarray(
            [
                [c, -s, 0.0],
                [s, c, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        out[:3, :3] = out[:3, :3] @ yaw_rot
        return out

    def _minimal_policy_info(self, frame: Dict[str, Any], action_name: str, reason: str) -> Dict[str, Any]:
        robot_xy = frame["pose"][:2, 3]
        info = {
            "target_object": str(getattr(self, "_target_object", "")).split("|")[0],
            "gps": str(robot_xy * np.asarray([1, -1])),
            "yaw": float(np.rad2deg(frame["yaw"])),
            "target_detected": False,
            "target_point_cloud": np.asarray([]),
            "nav_goal": getattr(self, "_last_goal", np.zeros(2)),
            "stop_called": getattr(self, "_called_stop", False),
            "gs_active_action": action_name,
            "gs_active_reason": reason,
        }
        info.update(self._active_policy_info(None, frame))
        info["gs_active_action"] = action_name
        info["gs_active_reason"] = reason
        return info

    def _format_gs_debug_text(self, inserted: Optional[SelectedAction], panorama: Any) -> str:
        selection = getattr(self, "_gs_last_selection", None)
        num_gaussians = self._get_gs_num_gaussians()
        last_update = self._get_gs_last_update()
        parts = [
            f"gs: {self._gs_last_status}",
            f"pts={num_gaussians}",
        ]
        if self._using_remote_gs():
            parts.append("mode=rpc")
        render_backend = str(last_update.get("render_backend", "")).strip()
        if not render_backend:
            render_backend = str(last_update.get("backend", "")).strip()
        if render_backend:
            parts.append(f"backend={render_backend}")
        parts.append(f"quat={'on' if self._gs_active_cfg.memory_use_oriented_splats else 'off'}")
        parts.append(f"sh={int(self._gs_active_cfg.memory_sh_degree)}")
        parts.append(f"shs={float(self._gs_active_cfg.memory_sh_viewdep_strength):.2f}")
        parts.append(f"nsr={float(self._gs_active_cfg.memory_normal_scale_ratio):.2f}")
        if "quat_valid_ratio" in last_update:
            parts.append(f"qvalid={float(last_update['quat_valid_ratio']):.2f}")
        if "memory_bytes_estimate" in last_update:
            parts.append(f"mem={int(last_update['memory_bytes_estimate']) // (1024 * 1024)}MB")
        fallback_reason = str(last_update.get("fallback_reason", "")).strip()
        if fallback_reason:
            parts.append(f"fallback={fallback_reason[:48]}")
        if panorama is not None:
            low_cells = int(np.sum(panorama.low_opacity_mask))
            total_cells = max(1, int(panorama.opacity_grid.size))
            parts.append(f"low={low_cells}")
            parts.append(f"low_ratio={low_cells / total_cells:.2f}")
            parts.append(f"min={float(np.min(panorama.opacity_grid)):.2f}")
            parts.append(f"mean={float(np.mean(panorama.opacity_grid)):.2f}")
            parts.append(f"span={float(np.max(panorama.opacity_grid) - np.min(panorama.opacity_grid)):.2f}")
        if selection is not None:
            parts.append(f"yaw={float(selection.target_yaw_delta_deg):.1f}")
            parts.append(f"pitch={float(selection.target_pitch_delta_deg):.1f}")
            parts.append(f"cluster={int(selection.cluster_size)}")
        if inserted is not None:
            parts.append(f"act={inserted.name}")
        return " | ".join(parts)

    def _get_gs_num_gaussians(self) -> int:
        if self._gs_memory is not None:
            return self._gs_memory.num_gaussians()
        return int(getattr(self, "_gs_last_num_gaussians", 0) or 0)

    def _get_gs_last_update(self) -> Dict[str, Any]:
        if self._gs_memory is not None:
            return dict(getattr(self._gs_memory, "last_update", {}))
        return dict(getattr(self, "_gs_last_update", {}) or {})

    @staticmethod
    def _merge_render_below_images(existing: Any) -> list[str]:
        merged = []
        for key in list(existing) if isinstance(existing, (list, tuple)) else []:
            if key not in merged:
                merged.append(str(key))
        return merged

    def _action_tensor(self, action_id: int, like: Any) -> torch.Tensor:
        if isinstance(like, torch.Tensor):
            return torch.full_like(like.reshape(1, -1), int(action_id))
        return torch.tensor([[int(action_id)]], dtype=torch.long)
