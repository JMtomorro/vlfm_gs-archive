"""Opacity panorama sampling around the current VLFM camera pose."""

from dataclasses import dataclass
from typing import Dict

import numpy as np

from vlfm.gs_active_perception.gaussian_memory import CameraIntrinsics, GaussianMemory
from vlfm.utils.geometry_utils import extract_yaw


@dataclass
class OpacityPanoramaConfig:
    tau_opacity: float = 0.5
    yaw_min_deg: float = -180.0
    yaw_max_deg: float = 180.0
    pitch_min_deg: float = -60.0
    pitch_max_deg: float = 60.0
    yaw_step_deg: float = 15.0
    pitch_step_deg: float = 15.0
    render_width: int = 120
    render_height: int = 150
    occupancy_threshold: float = 0.02
    visibility_boost: float = 3.0
    mean_opacity_boost: float = 32.0


@dataclass
class OpacityPanoramaResult:
    opacity_grid: np.ndarray
    low_opacity_mask: np.ndarray
    yaw_grid: np.ndarray
    pitch_grid: np.ndarray
    metadata: Dict[str, np.ndarray]


class OpacityPanorama:
    def __init__(self, config: OpacityPanoramaConfig) -> None:
        self.config = config

    def render(
        self,
        memory: GaussianMemory,
        camera_pose: np.ndarray,
        intrinsics: CameraIntrinsics,
    ) -> OpacityPanoramaResult:
        yaw_values = _inclusive_range(
            self.config.yaw_min_deg,
            self.config.yaw_max_deg,
            self.config.yaw_step_deg,
        )
        pitch_values = _inclusive_range(
            self.config.pitch_min_deg,
            self.config.pitch_max_deg,
            self.config.pitch_step_deg,
        )
        opacity_grid = np.zeros((len(pitch_values), len(yaw_values)), dtype=np.float32)
        yaw_grid = np.tile(yaw_values[None, :], (len(pitch_values), 1)).astype(np.float32)
        pitch_grid = np.tile(pitch_values[:, None], (1, len(yaw_values))).astype(np.float32)
        mean_opacity_grid = np.zeros_like(opacity_grid)
        low_opacity_fraction_grid = np.zeros_like(opacity_grid)
        coverage_grid = np.zeros_like(opacity_grid)
        base_yaw = float(extract_yaw(np.asarray(camera_pose, dtype=np.float32)))

        for pitch_idx, pitch_delta in enumerate(pitch_values):
            for yaw_idx, yaw_delta in enumerate(yaw_values):
                virtual_pose = pose_with_yaw_pitch(
                    camera_pose,
                    base_yaw + np.deg2rad(float(yaw_delta)),
                    np.deg2rad(float(pitch_delta)),
                )
                rendered = memory.render(
                    virtual_pose,
                    intrinsics,
                    self.config.render_width,
                    self.config.render_height,
                )
                rendered_opacity = np.asarray(rendered["opacity"], dtype=np.float32)
                mean_opacity = float(np.mean(rendered_opacity))
                coverage = float(np.mean(rendered_opacity > self.config.occupancy_threshold))
                low_fraction = float(np.mean(rendered_opacity < self.config.tau_opacity))
                visibility_score = float(np.clip(coverage * self.config.visibility_boost, 0.0, 1.0))
                density_score = float(np.clip(mean_opacity * self.config.mean_opacity_boost, 0.0, 1.0))
                opacity_grid[pitch_idx, yaw_idx] = float(np.clip(0.65 * visibility_score + 0.35 * density_score, 0.0, 1.0))
                mean_opacity_grid[pitch_idx, yaw_idx] = mean_opacity
                low_opacity_fraction_grid[pitch_idx, yaw_idx] = low_fraction
                coverage_grid[pitch_idx, yaw_idx] = coverage

        low_opacity_mask = opacity_grid < float(self.config.tau_opacity)
        return OpacityPanoramaResult(
            opacity_grid=opacity_grid,
            low_opacity_mask=low_opacity_mask,
            yaw_grid=yaw_grid,
            pitch_grid=pitch_grid,
            metadata={
                "yaw_deg": yaw_grid,
                "pitch_deg": pitch_grid,
                "mean_opacity": mean_opacity_grid,
                "low_opacity_fraction": low_opacity_fraction_grid,
                "coverage": coverage_grid,
            },
        )


def pose_with_yaw_pitch(camera_pose: np.ndarray, yaw_rad: float, pitch_rad: float) -> np.ndarray:
    pose = np.asarray(camera_pose, dtype=np.float32).copy()
    position = pose[:3, 3].copy()
    c_yaw = np.cos(yaw_rad)
    s_yaw = np.sin(yaw_rad)
    yaw_rot = np.asarray(
        [
            [c_yaw, -s_yaw, 0.0],
            [s_yaw, c_yaw, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    c_pitch = np.cos(pitch_rad)
    s_pitch = np.sin(pitch_rad)
    # Positive pitch raises the +X forward axis toward +Z up.
    pitch_rot = np.asarray(
        [
            [c_pitch, 0.0, -s_pitch],
            [0.0, 1.0, 0.0],
            [s_pitch, 0.0, c_pitch],
        ],
        dtype=np.float32,
    )
    pose[:3, :3] = yaw_rot @ pitch_rot
    pose[:3, 3] = position
    return pose


def _inclusive_range(start: float, stop: float, step: float) -> np.ndarray:
    if step <= 0:
        raise ValueError("step must be positive")
    count = int(np.floor((float(stop) - float(start)) / float(step))) + 1
    values = float(start) + np.arange(count, dtype=np.float32) * float(step)
    if values.size == 0 or values[-1] < float(stop) - 1e-5:
        values = np.concatenate([values, np.asarray([float(stop)], dtype=np.float32)])
    return values.astype(np.float32)
