"""Small Gaussian-like proxy renderer for active perception smoke tests.

The proxy backend uses VLFM's camera convention: local +X is forward, +Y is
left, and +Z is up. It is not a full differentiable 3D Gaussian Splatting
renderer; it exists to keep the policy integration testable when gsplat or a
CUDA rasterizer is unavailable.
"""

from dataclasses import dataclass
import importlib
from typing import Optional, Tuple

import numpy as np


@dataclass
class GaussianCloud:
    means: np.ndarray
    colors: np.ndarray
    opacities: np.ndarray
    scales: np.ndarray


@dataclass
class RenderOutput:
    rgb: np.ndarray
    depth: np.ndarray
    opacity: np.ndarray
    backend: str
    fallback_reason: Optional[str] = None


class GaussianRenderer:
    def __init__(
        self,
        backend: str = "proxy",
        max_render_points: int = 4096,
        min_depth: float = 1e-3,
    ) -> None:
        self.requested_backend = backend
        self.max_render_points = int(max_render_points)
        self.min_depth = float(min_depth)
        self.last_backend = "proxy"
        self.last_fallback_reason: Optional[str] = None

    def render(
        self,
        cloud: GaussianCloud,
        camera_pose: np.ndarray,
        width: int,
        height: int,
        fx: float,
        fy: float,
    ) -> RenderOutput:
        backend, fallback_reason = self._resolve_backend()
        self.last_backend = backend
        self.last_fallback_reason = fallback_reason
        return self._render_proxy(cloud, camera_pose, width, height, fx, fy, fallback_reason)

    def _resolve_backend(self) -> Tuple[str, Optional[str]]:
        backend = self.requested_backend.strip().lower()
        if backend == "proxy":
            return "proxy", None
        if backend == "gsplat":
            if _module_available("gsplat"):
                return "proxy", "gsplat import succeeded, but v1 active perception uses proxy rendering"
            return "proxy", "gsplat is unavailable; using proxy rendering"
        if backend in {"diff_gaussian", "diff-gaussian"}:
            if _module_available("diff_gaussian_rasterization"):
                return "proxy", "diff_gaussian import succeeded, but v1 active perception uses proxy rendering"
            return "proxy", "diff_gaussian_rasterization is unavailable; using proxy rendering"
        return "proxy", f"unsupported backend '{self.requested_backend}'; using proxy rendering"

    def _render_proxy(
        self,
        cloud: GaussianCloud,
        camera_pose: np.ndarray,
        width: int,
        height: int,
        fx: float,
        fy: float,
        fallback_reason: Optional[str],
    ) -> RenderOutput:
        rgb = np.zeros((height, width, 3), dtype=np.float32)
        depth = np.zeros((height, width), dtype=np.float32)
        opacity = np.zeros((height, width), dtype=np.float32)
        if cloud.means.size == 0:
            return RenderOutput(rgb=rgb, depth=depth, opacity=opacity, backend="proxy", fallback_reason=fallback_reason)

        pose = np.asarray(camera_pose, dtype=np.float32)
        world_to_camera = np.linalg.inv(pose)
        means = np.asarray(cloud.means, dtype=np.float32)
        means_h = np.concatenate([means, np.ones((means.shape[0], 1), dtype=np.float32)], axis=1)
        camera_points = (world_to_camera @ means_h.T).T[:, :3]

        forward = camera_points[:, 0]
        valid = np.isfinite(camera_points).all(axis=1) & (forward > self.min_depth)
        if not np.any(valid):
            return RenderOutput(rgb=rgb, depth=depth, opacity=opacity, backend="proxy", fallback_reason=fallback_reason)

        camera_points = camera_points[valid]
        colors = np.asarray(cloud.colors, dtype=np.float32)[valid].clip(0.0, 1.0)
        opacities = np.asarray(cloud.opacities, dtype=np.float32).reshape(-1)[valid].clip(0.0, 0.995)
        scales = np.asarray(cloud.scales, dtype=np.float32).reshape(-1)[valid].clip(1e-4, 0.5)

        if camera_points.shape[0] > self.max_render_points > 0:
            order = np.argsort(camera_points[:, 0])[: self.max_render_points]
            camera_points = camera_points[order]
            colors = colors[order]
            opacities = opacities[order]
            scales = scales[order]

        order = np.argsort(camera_points[:, 0])
        camera_points = camera_points[order]
        colors = colors[order]
        opacities = opacities[order]
        scales = scales[order]

        cx = float(width - 1) / 2.0
        cy = float(height - 1) / 2.0
        transmittance = np.ones((height, width), dtype=np.float32)
        weighted_depth = np.zeros((height, width), dtype=np.float32)

        for point, color, alpha_base, scale in zip(camera_points, colors, opacities, scales):
            x_forward = max(float(point[0]), self.min_depth)
            u = cx - float(point[1]) * float(fx) / x_forward
            v = cy - float(point[2]) * float(fy) / x_forward
            sigma = max(float(scale) * (float(fx) + float(fy)) * 0.5 / x_forward, 0.75)
            radius = max(1, int(np.ceil(3.0 * sigma)))
            x0 = max(0, int(np.floor(u)) - radius)
            x1 = min(width, int(np.floor(u)) + radius + 1)
            y0 = max(0, int(np.floor(v)) - radius)
            y1 = min(height, int(np.floor(v)) + radius + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            dist2 = (xx - u) ** 2 + (yy - v) ** 2
            alpha = (float(alpha_base) * np.exp(-0.5 * dist2 / (sigma * sigma))).clip(0.0, 0.995)
            local_t = transmittance[y0:y1, x0:x1]
            weights = local_t * alpha
            rgb[y0:y1, x0:x1] += weights[..., None] * color[None, None, :]
            weighted_depth[y0:y1, x0:x1] += weights * x_forward
            transmittance[y0:y1, x0:x1] = local_t * (1.0 - alpha)

        opacity = (1.0 - transmittance).clip(0.0, 1.0)
        depth_mask = opacity > 1e-6
        depth[depth_mask] = weighted_depth[depth_mask] / opacity[depth_mask]
        return RenderOutput(
            rgb=rgb.clip(0.0, 1.0),
            depth=depth,
            opacity=opacity,
            backend="proxy",
            fallback_reason=fallback_reason,
        )


def _module_available(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
    except Exception:
        return False
    return True
