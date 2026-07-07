"""Online Gaussian-like RGB-D memory for VLFM active perception."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from vlfm.gs_active_perception.gaussian_renderer import GaussianCloud, GaussianRenderer


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    min_depth: float
    max_depth: float


class GaussianMemory:
    def __init__(
        self,
        backend: str = "proxy",
        max_points: int = 2500,
        sample_stride: Optional[int] = None,
        initial_opacity: float = 0.18,
        max_render_points: int = 1536,
        scale_multiplier: float = 0.9,
        min_scale: float = 0.01,
        max_scale: float = 0.2,
    ) -> None:
        self.backend = backend
        self.max_points = int(max_points)
        self.sample_stride = sample_stride
        self.initial_opacity = float(initial_opacity)
        self.scale_multiplier = float(scale_multiplier)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.renderer = GaussianRenderer(backend=backend, max_render_points=max_render_points)
        self.reset()

    def reset(self) -> None:
        self.means = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.float32)
        self.opacities = np.empty((0,), dtype=np.float32)
        self.scales = np.empty((0,), dtype=np.float32)
        self.last_update: Dict[str, Any] = {
            "step_id": None,
            "added_points": 0,
            "total_points": 0,
            "backend": self.backend,
            "render_backend": "proxy",
            "fallback_reason": None,
        }

    def update(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: CameraIntrinsics,
        pose: np.ndarray,
        step_id: int,
        valid_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        rgb_np = np.asarray(rgb)
        depth_m = _depth_to_meters(depth, intrinsics.min_depth, intrinsics.max_depth)
        height, width = depth_m.shape
        stride = self.sample_stride or max(1, min(height, width) // 48)
        valid = np.isfinite(depth_m) & (depth_m > intrinsics.min_depth) & (depth_m < intrinsics.max_depth)
        if valid_mask is not None:
            valid &= np.asarray(valid_mask, dtype=bool)

        ys = np.arange(0, height, stride, dtype=np.int32)
        xs = np.arange(0, width, stride, dtype=np.int32)
        grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
        sampled_valid = valid[grid_y, grid_x]
        if not np.any(sampled_valid):
            self.last_update = {
                "step_id": step_id,
                "added_points": 0,
                "total_points": self.num_gaussians(),
                "backend": self.backend,
                "render_backend": self.renderer.last_backend,
                "fallback_reason": self.renderer.last_fallback_reason,
            }
            return self.last_update

        px = grid_x[sampled_valid].astype(np.float32)
        py = grid_y[sampled_valid].astype(np.float32)
        z = depth_m[grid_y[sampled_valid], grid_x[sampled_valid]].astype(np.float32)
        cx = float(width - 1) / 2.0
        cy = float(height - 1) / 2.0

        # VLFM camera frame: +X forward, +Y left, +Z up.
        x_forward = z
        y_left = -(px - cx) * z / float(intrinsics.fx)
        z_up = -(py - cy) * z / float(intrinsics.fy)
        local_points = np.stack([x_forward, y_left, z_up], axis=1)
        points_world = _transform_points(np.asarray(pose, dtype=np.float32), local_points)

        rgb_float = rgb_np.astype(np.float32)
        if rgb_float.max() > 1.0:
            rgb_float /= 255.0
        colors = rgb_float[grid_y[sampled_valid], grid_x[sampled_valid], :3].clip(0.0, 1.0)
        focal_mean = max((float(intrinsics.fx) + float(intrinsics.fy)) * 0.5, 1.0)
        pixel_footprint = z * float(stride) / focal_mean
        scales = np.clip(
            pixel_footprint * self.scale_multiplier,
            self.min_scale,
            self.max_scale,
        )
        opacities = np.full((points_world.shape[0],), self.initial_opacity, dtype=np.float32)

        self.means = np.concatenate([self.means, points_world.astype(np.float32)], axis=0)
        self.colors = np.concatenate([self.colors, colors.astype(np.float32)], axis=0)
        self.opacities = np.concatenate([self.opacities, opacities], axis=0)
        self.scales = np.concatenate([self.scales, scales.astype(np.float32)], axis=0)
        dropped = self._enforce_capacity()
        self.last_update = {
            "step_id": step_id,
            "added_points": int(points_world.shape[0]),
            "dropped_points": int(dropped),
            "total_points": self.num_gaussians(),
            "backend": self.backend,
            "render_backend": self.renderer.last_backend,
            "fallback_reason": self.renderer.last_fallback_reason,
        }
        return self.last_update

    def render(
        self,
        camera_pose: np.ndarray,
        intrinsics: CameraIntrinsics,
        width: int,
        height: int,
    ) -> Dict[str, np.ndarray]:
        out = self.renderer.render(
            self.cloud(),
            np.asarray(camera_pose, dtype=np.float32),
            int(width),
            int(height),
            float(intrinsics.fx),
            float(intrinsics.fy),
        )
        self.last_update["render_backend"] = out.backend
        self.last_update["fallback_reason"] = out.fallback_reason
        return {"rgb": out.rgb, "depth": out.depth, "opacity": out.opacity}

    def cloud(self) -> GaussianCloud:
        return GaussianCloud(
            means=self.means,
            colors=self.colors,
            opacities=self.opacities,
            scales=self.scales,
        )

    def num_gaussians(self) -> int:
        return int(self.means.shape[0])

    def save_debug_state(self, path: str) -> None:
        debug_path = Path(path)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        if debug_path.suffix == ".npz":
            np.savez_compressed(
                debug_path,
                means=self.means,
                colors=self.colors,
                opacities=self.opacities,
                scales=self.scales,
            )
            return
        with debug_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "num_gaussians": self.num_gaussians(),
                    "last_update": self.last_update,
                },
                f,
                indent=2,
            )

    def _enforce_capacity(self) -> int:
        if self.max_points <= 0:
            dropped = self.num_gaussians()
            self.reset()
            return dropped
        total = self.num_gaussians()
        if total <= self.max_points:
            return 0
        keep_start = total - self.max_points
        self.means = self.means[keep_start:]
        self.colors = self.colors[keep_start:]
        self.opacities = self.opacities[keep_start:]
        self.scales = self.scales[keep_start:]
        return int(keep_start)


def _depth_to_meters(depth: np.ndarray, min_depth: float, max_depth: float) -> np.ndarray:
    depth_np = np.squeeze(np.asarray(depth, dtype=np.float32))
    if depth_np.ndim != 2:
        depth_np = depth_np.reshape(depth_np.shape[-2], depth_np.shape[-1])
    if float(np.nanmax(depth_np)) <= 1.0 + 1e-6:
        return depth_np * (float(max_depth) - float(min_depth)) + float(min_depth)
    return depth_np


def _transform_points(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    points_h = np.concatenate([points, np.ones((points.shape[0], 1), dtype=np.float32)], axis=1)
    return (pose @ points_h.T).T[:, :3]
