"""Gaussian render backends for active perception.

The fallback proxy backend uses VLFM's camera convention: local +X is forward,
+Y is left, and +Z is up. When available, gsplat or diff-gaussian rasterization
can be used for true CUDA splatting instead of the proxy renderer.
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
    quats: Optional[np.ndarray] = None
    sh_coeffs: Optional[np.ndarray] = None
    normal_scale_ratio: float = 0.15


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
        sh_degree: int = 0,
    ) -> None:
        self.requested_backend = backend
        self.max_render_points = int(max_render_points)
        self.min_depth = float(min_depth)
        self.sh_degree = max(0, int(sh_degree))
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
        if backend == "gsplat":
            native = self._render_gsplat(cloud, camera_pose, width, height, fx, fy)
            if native is not None:
                return native
            backend = "proxy"
            fallback_reason = self.last_fallback_reason
        if backend == "diff_gaussian":
            native = self._render_diff_gaussian(cloud, camera_pose, width, height, fx, fy)
            if native is not None:
                return native
            backend = "proxy"
            fallback_reason = self.last_fallback_reason
        return self._render_proxy(cloud, camera_pose, width, height, fx, fy, fallback_reason)

    def _resolve_backend(self) -> Tuple[str, Optional[str]]:
        backend = self.requested_backend.strip().lower()
        if backend == "proxy":
            return "proxy", None
        if backend == "gsplat":
            if not _module_available("torch"):
                return "proxy", "torch is unavailable; using proxy rendering"
            if not _torch_cuda_available():
                return "proxy", "CUDA is unavailable; using proxy rendering"
            if _module_available("gsplat"):
                return "gsplat", None
            return "proxy", "gsplat is unavailable; using proxy rendering"
        if backend in {"diff_gaussian", "diff-gaussian"}:
            if not _module_available("torch"):
                return "proxy", "torch is unavailable; using proxy rendering"
            if not _torch_cuda_available():
                return "proxy", "CUDA is unavailable; using proxy rendering"
            if _module_available("diff_gaussian_rasterization"):
                return "diff_gaussian", None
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
        weighted_rgb = np.zeros((height, width, 3), dtype=np.float32)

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
            weighted_rgb[y0:y1, x0:x1] += weights[..., None] * color[None, None, :]
            weighted_depth[y0:y1, x0:x1] += weights * x_forward
            transmittance[y0:y1, x0:x1] = local_t * (1.0 - alpha)

        opacity = (1.0 - transmittance).clip(0.0, 1.0)
        depth_mask = opacity > 1e-6
        depth[depth_mask] = weighted_depth[depth_mask] / opacity[depth_mask]
        rgb[depth_mask] = weighted_rgb[depth_mask] / opacity[depth_mask, None]
        return RenderOutput(
            rgb=rgb.clip(0.0, 1.0),
            depth=depth,
            opacity=opacity,
            backend="proxy",
            fallback_reason=fallback_reason,
        )

    def _render_gsplat(
        self,
        cloud: GaussianCloud,
        camera_pose: np.ndarray,
        width: int,
        height: int,
        fx: float,
        fy: float,
    ) -> Optional[RenderOutput]:
        try:
            import torch

            rasterization = _load_gsplat_rasterization()
        except Exception as exc:
            self.last_fallback_reason = f"gsplat import failed: {exc}"
            return None

        if cloud.means.size == 0:
            return RenderOutput(
                rgb=np.zeros((height, width, 3), dtype=np.float32),
                depth=np.zeros((height, width), dtype=np.float32),
                opacity=np.zeros((height, width), dtype=np.float32),
                backend="gsplat",
                fallback_reason=None,
            )

        try:
            device = torch.device("cuda")
            means = torch.from_numpy(np.asarray(cloud.means, dtype=np.float32)).to(device=device)
            colors = torch.from_numpy(np.asarray(cloud.colors, dtype=np.float32).clip(0.0, 1.0)).to(device=device)
            sh_coeffs_np = _cloud_sh_coeffs(cloud, int(means.shape[0]), self.sh_degree)
            opacities = torch.from_numpy(np.asarray(cloud.opacities, dtype=np.float32).reshape(-1).clip(0.0, 0.995)).to(
                device=device
            )
            scales_np = np.asarray(cloud.scales, dtype=np.float32).reshape(-1)
            quats_np = _cloud_quats(cloud, int(means.shape[0]))
            if quats_np is not None:
                scales = torch.from_numpy(_anisotropic_scales(scales_np, float(cloud.normal_scale_ratio))).to(device=device)
                quats = torch.from_numpy(quats_np).to(device=device)
            else:
                scales = torch.from_numpy(_expand_scales(scales_np)).to(device=device)
                quats = torch.zeros((means.shape[0], 4), device=device, dtype=torch.float32)
                quats[:, 0] = 1.0

            pose_native = torch.from_numpy(_camera_pose_to_native(np.asarray(camera_pose, dtype=np.float32))).to(device=device)
            viewmats = torch.linalg.inv(pose_native).unsqueeze(0).contiguous()
            Ks = _camera_intrinsics_matrix(width, height, fx, fy, device=device).unsqueeze(0).contiguous()

            if sh_coeffs_np is not None:
                colors_arg = torch.from_numpy(sh_coeffs_np).to(device=device)
                sh_degree = self.sh_degree
            else:
                colors_arg = colors
                sh_degree = 0

            render_colors, render_alphas, _meta = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors_arg,
                viewmats=viewmats,
                Ks=Ks,
                width=int(width),
                height=int(height),
                near_plane=max(0.01, float(self.min_depth)),
                far_plane=100.0,
                radius_clip=0.0,
                packed=True,
                render_mode="RGB+ED",
                rasterize_mode="antialiased",
                sh_degree=sh_degree,
            )
            render_colors = render_colors[0]
            render_alphas = render_alphas[0]
            rgb_np = render_colors[..., :3].detach().contiguous().cpu().numpy().astype(np.float32)
            depth_np = render_colors[..., 3].detach().contiguous().cpu().numpy().astype(np.float32)
            opacity_np = render_alphas[..., 0].detach().contiguous().cpu().numpy().astype(np.float32)
            return RenderOutput(
                rgb=rgb_np.clip(0.0, 1.0),
                depth=depth_np.clip(min=0.0),
                opacity=opacity_np.clip(0.0, 1.0),
                backend="gsplat",
                fallback_reason=None,
            )
        except Exception as exc:
            self.last_fallback_reason = f"gsplat render failed: {exc}"
            return None

    def _render_diff_gaussian(
        self,
        cloud: GaussianCloud,
        camera_pose: np.ndarray,
        width: int,
        height: int,
        fx: float,
        fy: float,
    ) -> Optional[RenderOutput]:
        try:
            import torch

            module = importlib.import_module("diff_gaussian_rasterization")
        except Exception as exc:
            self.last_fallback_reason = f"diff_gaussian import failed: {exc}"
            return None

        if cloud.means.size == 0:
            return RenderOutput(
                rgb=np.zeros((height, width, 3), dtype=np.float32),
                depth=np.zeros((height, width), dtype=np.float32),
                opacity=np.zeros((height, width), dtype=np.float32),
                backend="diff_gaussian",
                fallback_reason=None,
            )
        try:
            GaussianRasterizationSettings = module.GaussianRasterizationSettings
            GaussianRasterizer = module.GaussianRasterizer
            device = torch.device("cuda")
            means = torch.from_numpy(np.asarray(cloud.means, dtype=np.float32)).to(device=device)
            colors = torch.from_numpy(np.asarray(cloud.colors, dtype=np.float32).clip(0.0, 1.0)).to(device=device)
            opacities = torch.from_numpy(np.asarray(cloud.opacities, dtype=np.float32).reshape(-1, 1).clip(0.0, 0.995)).to(
                device=device
            )
            scales_np = np.asarray(cloud.scales, dtype=np.float32).reshape(-1)
            quats_np = _cloud_quats(cloud, int(means.shape[0]))
            if quats_np is not None:
                scales = torch.from_numpy(_anisotropic_scales(scales_np, float(cloud.normal_scale_ratio))).to(device=device)
                rotations = torch.from_numpy(quats_np).to(device=device)
            else:
                scales = torch.from_numpy(_expand_scales(scales_np)).to(device=device)
                rotations = torch.zeros((means.shape[0], 4), device=device, dtype=torch.float32)
                rotations[:, 0] = 1.0

            pose_native = torch.from_numpy(_camera_pose_to_native(np.asarray(camera_pose, dtype=np.float32))).to(device=device)
            visible = _visible_native_indices(
                means,
                colors,
                opacities,
                scales,
                rotations,
                pose_native,
                width,
                height,
                float(fx),
                float(fy),
                float(width - 1) / 2.0,
                float(height - 1) / 2.0,
                self.min_depth,
            )
            if int(visible.numel()) == 0:
                return RenderOutput(
                    rgb=np.zeros((height, width, 3), dtype=np.float32),
                    depth=np.zeros((height, width), dtype=np.float32),
                    opacity=np.zeros((height, width), dtype=np.float32),
                    backend="diff_gaussian",
                    fallback_reason=None,
                )
            if visible.numel() > self.max_render_points > 0:
                cam_pts = _camera_points(means[visible], pose_native)
                order = torch.argsort(cam_pts[:, 2])[: self.max_render_points]
                visible = visible[order]

            means = means[visible].contiguous()
            colors = colors[visible].contiguous()
            opacities = opacities[visible].contiguous()
            scales = scales[visible].contiguous()
            rotations = rotations[visible].contiguous()

            viewmatrix, projmatrix, campos = _native_camera_matrices(
                pose_native,
                width,
                height,
                float(fx),
                float(fy),
                float(width - 1) / 2.0,
                float(height - 1) / 2.0,
            )
            raster_settings = GaussianRasterizationSettings(
                image_height=int(height),
                image_width=int(width),
                tanfovx=float(width) / (2.0 * float(fx)),
                tanfovy=float(height) / (2.0 * float(fy)),
                bg=torch.zeros((3,), device=device, dtype=torch.float32),
                scale_modifier=1.0,
                viewmatrix=viewmatrix,
                projmatrix=projmatrix,
                sh_degree=0,
                campos=campos,
                prefiltered=False,
            )
            rasterizer = GaussianRasterizer(raster_settings=raster_settings)
            means2d = torch.zeros_like(means, dtype=torch.float32, device=device)
            rgb, _radii, depth, opacity = rasterizer(
                means3D=means,
                means2D=means2d,
                opacities=opacities,
                colors_precomp=colors,
                scales=scales,
                rotations=rotations,
            )
            rgb_np = rgb.detach().permute(1, 2, 0).contiguous().cpu().numpy().astype(np.float32)
            depth_np = depth.detach().reshape(height, width).contiguous().cpu().numpy().astype(np.float32)
            opacity_np = opacity.detach().reshape(height, width).contiguous().cpu().numpy().astype(np.float32)
            return RenderOutput(
                rgb=rgb_np.clip(0.0, 1.0),
                depth=depth_np.clip(min=0.0),
                opacity=opacity_np.clip(0.0, 1.0),
                backend="diff_gaussian",
                fallback_reason=None,
            )
        except Exception as exc:
            self.last_fallback_reason = f"diff_gaussian render failed: {exc}"
            return None


def _module_available(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
    except Exception:
        return False
    return True


def _load_gsplat_rasterization():
    module = importlib.import_module("gsplat")
    rasterization = getattr(module, "rasterization", None)
    if rasterization is not None:
        return rasterization
    rendering_module = importlib.import_module("gsplat.rendering")
    rasterization = getattr(rendering_module, "rasterization", None)
    if rasterization is None:
        raise AttributeError("gsplat.rasterization is unavailable")
    return rasterization


def _torch_cuda_available() -> bool:
    try:
        import torch
    except Exception:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _expand_scales(scales: np.ndarray) -> np.ndarray:
    scales_np = np.asarray(scales, dtype=np.float32).reshape(-1, 1)
    return np.repeat(scales_np.clip(1e-4, 0.5), 3, axis=1)


def _anisotropic_scales(scales: np.ndarray, normal_scale_ratio: float) -> np.ndarray:
    tangent = np.clip(np.asarray(scales, dtype=np.float32).reshape(-1), 1e-4, 0.5)
    ratio = float(np.clip(normal_scale_ratio, 1e-3, 1.0))
    normal = np.clip(tangent * ratio, 1e-4, 0.5)
    return np.stack([tangent, tangent, normal], axis=1).astype(np.float32)


def _cloud_quats(cloud: GaussianCloud, count: int) -> Optional[np.ndarray]:
    if cloud.quats is None or int(np.asarray(cloud.quats).shape[0]) != count:
        return None
    quats = np.asarray(cloud.quats, dtype=np.float32).reshape(count, 4)
    if not np.isfinite(quats).all():
        return None
    return quats


def _cloud_sh_coeffs(cloud: GaussianCloud, count: int, sh_degree: int) -> Optional[np.ndarray]:
    if sh_degree <= 0:
        return None
    if cloud.sh_coeffs is None or int(np.asarray(cloud.sh_coeffs).shape[0]) != count:
        return None
    coeffs = np.asarray(cloud.sh_coeffs, dtype=np.float32)
    if coeffs.ndim != 3 or coeffs.shape[0] != count or coeffs.shape[2] != 3:
        return None
    expected_bases = (int(sh_degree) + 1) ** 2
    if coeffs.shape[1] < expected_bases or not np.isfinite(coeffs).all():
        return None
    return coeffs[:, :expected_bases, :]


def _camera_intrinsics_matrix(width: int, height: int, fx: float, fy: float, device) -> object:
    import torch

    return torch.tensor(
        [
            [float(fx), 0.0, float(width - 1) / 2.0],
            [0.0, float(fy), float(height - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ],
        device=device,
        dtype=torch.float32,
    )


def _camera_pose_to_native(camera_pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(camera_pose, dtype=np.float32).copy()
    basis = np.asarray(
        [
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    pose[:3, :3] = pose[:3, :3] @ basis.T
    return pose


def _visible_native_indices(
    means,
    colors,
    opacities,
    scales,
    rotations,
    camera_pose,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    min_depth: float,
):
    import torch

    valid = (
        torch.isfinite(means).all(dim=1)
        & torch.isfinite(colors).all(dim=1)
        & torch.isfinite(opacities).all(dim=1)
        & torch.isfinite(scales).all(dim=1)
        & torch.isfinite(rotations).all(dim=1)
    )
    if not bool(valid.any()):
        return torch.empty((0,), device=means.device, dtype=torch.long)
    camera_points = _camera_points(means, camera_pose)
    z = camera_points[:, 2]
    native_near = max(float(min_depth), 0.2)
    visible = valid & torch.isfinite(camera_points).all(dim=1) & (z > native_near)
    if bool(visible.any()):
        z_safe = z.clamp_min(native_near)
        u = float(fx) * (camera_points[:, 0] / z_safe) + float(cx)
        v = float(fy) * (camera_points[:, 1] / z_safe) + float(cy)
        scale_radius = scales.max(dim=1).values
        projected_radius = scale_radius * float(max(fx, fy)) / z_safe
        max_projected_radius = float(max(width, height)) * 0.75
        margin = torch.clamp(projected_radius, min=1.0) * 3.0
        visible = (
            visible
            & torch.isfinite(u)
            & torch.isfinite(v)
            & torch.isfinite(margin)
            & (projected_radius <= max_projected_radius)
            & (u >= -margin)
            & (u < float(width) + margin)
            & (v >= -margin)
            & (v < float(height) + margin)
        )
    return torch.nonzero(visible, as_tuple=False).flatten()


def _camera_points(means, camera_pose):
    import torch

    means_h = torch.cat(
        [means, torch.ones((means.shape[0], 1), device=means.device, dtype=means.dtype)],
        dim=1,
    )
    world_to_camera = torch.linalg.inv(camera_pose)
    return (world_to_camera @ means_h.T).T[:, :3]


def _native_camera_matrices(camera_pose, width: int, height: int, fx: float, fy: float, cx: float, cy: float):
    import torch

    near = 0.01
    far = 100.0
    w2c = torch.linalg.inv(camera_pose)
    campos = camera_pose[:3, 3].contiguous()
    viewmatrix = w2c.unsqueeze(0).transpose(1, 2).contiguous()
    projection = torch.tensor(
        [
            [2.0 * fx / width, 0.0, -(width - 2.0 * cx) / width, 0.0],
            [0.0, 2.0 * fy / height, -(height - 2.0 * cy) / height, 0.0],
            [0.0, 0.0, far / (far - near), -(far * near) / (far - near)],
            [0.0, 0.0, 1.0, 0.0],
        ],
        device=camera_pose.device,
        dtype=camera_pose.dtype,
    )
    projmatrix = viewmatrix.bmm(projection.unsqueeze(0).transpose(1, 2).contiguous()).contiguous()
    return viewmatrix, projmatrix, campos
