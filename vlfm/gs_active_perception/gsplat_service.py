"""Out-of-process gsplat active perception service.

The service is intentionally Habitat-free. VLFM sends RGB-D frames, poses, and
camera intrinsics; this process owns Gaussian memory and runs CUDA rendering.
"""

from __future__ import annotations

import argparse
import json
import traceback
from typing import Any, Dict

from flask import Flask, Response, jsonify, request
import numpy as np

from vlfm.gs_active_perception.gaussian_memory import CameraIntrinsics, GaussianMemory
from vlfm.gs_active_perception.opacity_panorama import OpacityPanorama, OpacityPanoramaConfig
from vlfm.gs_active_perception.remote_client import _pack_npz, _unpack_npz


class GSServiceState:
    def __init__(self) -> None:
        self.config: Dict[str, Any] = {}
        self.memory = GaussianMemory(backend="gsplat")
        self.panorama = OpacityPanorama(OpacityPanoramaConfig())
        self.preview_yaw_offsets_deg = (120.0, 0.0, -120.0)
        self.preview_display_mode = "views"
        self.preview_hfov_deg = 120.0
        self.preview_focal_scale = 0.45
        self.render_width = 120
        self.render_height = 150
        self.debug_render_width = 320
        self.debug_render_height = 240

    def reset(self, config: Dict[str, Any]) -> Dict[str, Any]:
        self.config = dict(config or {})
        backend = str(self.config.get("render_backend", self.config.get("backend", "gsplat")))
        self.memory = GaussianMemory(
            backend=backend,
            max_points=int(self.config.get("max_points", 50000)),
            sample_stride=int(self.config.get("sample_stride", 16)),
            max_render_points=int(self.config.get("max_render_points", 12000)),
            initial_opacity=float(self.config.get("initial_opacity", 0.35)),
            scale_multiplier=float(self.config.get("scale_multiplier", 0.9)),
            min_scale=float(self.config.get("min_scale", 0.01)),
            max_scale=float(self.config.get("max_scale", 0.2)),
            use_oriented_splats=bool(self.config.get("use_oriented_splats", True)),
            normal_scale_ratio=float(self.config.get("normal_scale_ratio", 0.15)),
            sh_degree=int(self.config.get("sh_degree", 0)),
            sh_viewdep_strength=float(self.config.get("sh_viewdep_strength", 0.12)),
        )
        self.render_width = int(self.config.get("render_width", 120))
        self.render_height = int(self.config.get("render_height", 150))
        self.debug_render_width = int(self.config.get("debug_render_width", 320))
        self.debug_render_height = int(self.config.get("debug_render_height", 240))
        self.preview_yaw_offsets_deg = tuple(
            float(v) for v in self.config.get("preview_yaw_offsets_deg", [120.0, 0.0, -120.0])
        )
        self.preview_display_mode = str(self.config.get("preview_display_mode", "views")).strip().lower()
        self.preview_hfov_deg = float(self.config.get("preview_hfov_deg", 120.0))
        self.preview_focal_scale = float(self.config.get("preview_focal_scale", 0.45))
        self.panorama = OpacityPanorama(
            OpacityPanoramaConfig(
                tau_opacity=float(self.config.get("tau_opacity", 0.5)),
                yaw_min_deg=float(self.config.get("panorama_yaw_min_deg", -180.0)),
                yaw_max_deg=float(self.config.get("panorama_yaw_max_deg", 180.0)),
                pitch_min_deg=float(self.config.get("panorama_pitch_min_deg", -60.0)),
                pitch_max_deg=float(self.config.get("panorama_pitch_max_deg", 60.0)),
                yaw_step_deg=float(self.config.get("panorama_yaw_step_deg", 15.0)),
                pitch_step_deg=float(self.config.get("panorama_pitch_step_deg", 15.0)),
                render_width=self.render_width,
                render_height=self.render_height,
            )
        )
        return {
            "ok": True,
            "backend": backend,
            "render_width": self.render_width,
            "render_height": self.render_height,
            "debug_render_width": self.debug_render_width,
            "debug_render_height": self.debug_render_height,
        }

    def update(self, arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
        step_id = _step_id(arrays)
        intrinsics = _intrinsics(arrays)
        update = self.memory.update(
            rgb=arrays["rgb"],
            depth=arrays["depth"],
            intrinsics=intrinsics,
            pose=np.asarray(arrays["pose"], dtype=np.float32),
            step_id=step_id,
        )
        flattened = _flatten_last_update(update)
        return {
            "ok": True,
            "step_id": step_id,
            "num_gaussians": self.memory.num_gaussians(),
            "last_update": _jsonable(update),
            **flattened,
        }

    def query(self, arrays: Dict[str, np.ndarray]) -> tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        step_id = _step_id(arrays)
        intrinsics = _intrinsics(arrays)
        pose = np.asarray(arrays["pose"], dtype=np.float32)
        include_debug = bool(arrays.get("include_debug_images", np.asarray([True])).reshape(-1)[0])

        metadata: Dict[str, Any] = {
            "ok": True,
            "step_id": step_id,
            "num_gaussians": self.memory.num_gaussians(),
            "last_update": _jsonable(self.memory.last_update),
        }
        metadata.update(_flatten_last_update(self.memory.last_update))
        out_arrays: Dict[str, np.ndarray] = {}
        if self.memory.num_gaussians() == 0:
            metadata["status"] = "empty_memory"
            return metadata, out_arrays

        panorama = self.panorama.render(self.memory, pose, intrinsics)
        metadata["status"] = "ok"
        metadata["panorama_stats"] = {
            "opacity_min": float(np.min(panorama.opacity_grid)),
            "opacity_max": float(np.max(panorama.opacity_grid)),
            "opacity_mean": float(np.mean(panorama.opacity_grid)),
            "low_opacity_cells": int(np.sum(panorama.low_opacity_mask)),
        }
        out_arrays.update(
            {
                "opacity_grid": panorama.opacity_grid.astype(np.float32),
                "low_opacity_mask": panorama.low_opacity_mask.astype(np.uint8),
                "yaw_grid": panorama.yaw_grid.astype(np.float32),
                "pitch_grid": panorama.pitch_grid.astype(np.float32),
            }
        )
        for key, value in panorama.metadata.items():
            out_arrays[f"panorama_meta_{key}"] = np.asarray(value)

        if include_debug:
            front = self.memory.render(pose, intrinsics, self.debug_render_width, self.debug_render_height)
            out_arrays["front_rgb"] = np.asarray(front["rgb"], dtype=np.float32)
            out_arrays["front_depth"] = np.asarray(front["depth"], dtype=np.float32)
            out_arrays["front_opacity"] = np.asarray(front["opacity"], dtype=np.float32)

            preview_intrinsics = _preview_intrinsics(
                intrinsics,
                self.debug_render_width,
                self.debug_render_height,
                self.preview_hfov_deg,
                self.preview_focal_scale,
            )
            preview_count = 0
            for idx, yaw_offset in enumerate(self.preview_yaw_offsets_deg):
                preview_pose = _pose_with_yaw_offset(pose, np.deg2rad(float(yaw_offset)))
                preview = self.memory.render(
                    preview_pose,
                    preview_intrinsics,
                    self.debug_render_width,
                    self.debug_render_height,
                )
                out_arrays[f"preview_rgb_{idx}"] = np.asarray(preview["rgb"], dtype=np.float32)
                out_arrays[f"preview_opacity_{idx}"] = np.asarray(preview["opacity"], dtype=np.float32)
                preview_count += 1
            metadata["preview_count"] = preview_count
            if self.preview_display_mode == "strip":
                preview_panorama = _render_preview_panorama(
                    self.memory,
                    pose,
                    intrinsics,
                    width=self.debug_render_width * 3,
                    height=self.debug_render_height,
                )
                out_arrays["preview_panorama_rgb"] = np.asarray(preview_panorama["rgb"], dtype=np.float32)
                out_arrays["preview_panorama_opacity"] = np.asarray(preview_panorama["opacity"], dtype=np.float32)
        else:
            metadata["preview_count"] = 0

        metadata["render_backend"] = str(self.memory.last_update.get("render_backend", ""))
        metadata["fallback_reason"] = self.memory.last_update.get("fallback_reason")
        return metadata, out_arrays


def create_app() -> Flask:
    app = Flask(__name__)
    state = GSServiceState()

    @app.route("/health", methods=["GET", "POST"])
    def health() -> Response:
        payload: Dict[str, Any] = {"ok": True}
        try:
            import torch

            payload["torch_version"] = torch.__version__
            payload["torch_cuda"] = getattr(torch.version, "cuda", None)
            payload["cuda_available"] = bool(torch.cuda.is_available())
        except Exception as exc:
            payload["torch_error"] = str(exc)
        try:
            import gsplat

            payload["gsplat_file"] = getattr(gsplat, "__file__", "")
        except Exception as exc:
            payload["gsplat_error"] = str(exc)
        return jsonify(payload)

    @app.post("/reset")
    def reset() -> Response:
        try:
            data = request.get_json(force=True, silent=False) or {}
            return jsonify(state.reset(dict(data.get("config", {}))))
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}), 500

    @app.post("/update")
    def update() -> Response:
        try:
            payload = _unpack_npz(request.get_data())
            return _json_npz_response(state.update(payload.arrays), {})
        except Exception as exc:
            return _json_npz_response({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, {}, 500)

    @app.post("/query")
    def query() -> Response:
        try:
            payload = _unpack_npz(request.get_data())
            metadata, arrays = state.query(payload.arrays)
            return _json_npz_response(metadata, arrays)
        except Exception as exc:
            return _json_npz_response({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, {}, 500)

    return app


def _json_npz_response(metadata: Dict[str, Any], arrays: Dict[str, np.ndarray], status: int = 200) -> Response:
    data = _pack_npz(arrays, metadata=_jsonable(metadata))
    return Response(data, status=status, content_type="application/octet-stream")


def _step_id(arrays: Dict[str, np.ndarray]) -> int:
    return int(np.asarray(arrays.get("step_id", np.asarray([0]))).reshape(-1)[0])


def _intrinsics(arrays: Dict[str, np.ndarray]) -> CameraIntrinsics:
    values = np.asarray(arrays["intrinsics"], dtype=np.float32).reshape(-1)
    return CameraIntrinsics(
        fx=float(values[0]),
        fy=float(values[1]),
        min_depth=float(values[2]),
        max_depth=float(values[3]),
    )


def _scaled_intrinsics(intrinsics: CameraIntrinsics, focal_scale: float) -> CameraIntrinsics:
    scale = max(1e-3, float(focal_scale))
    return CameraIntrinsics(
        fx=float(intrinsics.fx) * scale,
        fy=float(intrinsics.fy) * scale,
        min_depth=float(intrinsics.min_depth),
        max_depth=float(intrinsics.max_depth),
    )


def _preview_intrinsics(
    intrinsics: CameraIntrinsics,
    width: int,
    height: int,
    hfov_deg: float,
    focal_scale: float,
) -> CameraIntrinsics:
    if float(hfov_deg) > 1e-3:
        hfov_rad = np.deg2rad(float(hfov_deg))
        focal = (float(width) * 0.5) / max(np.tan(hfov_rad * 0.5), 1e-3)
        return CameraIntrinsics(
            fx=float(focal),
            fy=float(focal),
            min_depth=float(intrinsics.min_depth),
            max_depth=float(intrinsics.max_depth),
        )
    return _scaled_intrinsics(intrinsics, focal_scale)


def _render_preview_panorama(
    memory: GaussianMemory,
    pose: np.ndarray,
    intrinsics: CameraIntrinsics,
    width: int,
    height: int,
    segment_count: int = 36,
    segment_hfov_deg: float = 20.0,
) -> Dict[str, np.ndarray]:
    segment_count = max(3, int(segment_count))
    step_width = max(8, int(np.ceil(float(width) / float(segment_count))))
    crop_width = max(step_width, 12)
    render_width = max(crop_width * 6, 192)
    render_height = max(int(height), 120)
    segment_intrinsics = _preview_intrinsics(
        intrinsics,
        render_width,
        render_height,
        segment_hfov_deg,
        focal_scale=1.0,
    )
    panorama_rgb = np.zeros((render_height, width, 3), dtype=np.float32)
    panorama_opacity = np.zeros((render_height, width), dtype=np.float32)
    yaws = np.linspace(180.0, -180.0, num=segment_count, endpoint=False, dtype=np.float32)
    for idx, yaw_deg in enumerate(yaws):
        preview_pose = _pose_with_yaw_offset(pose, np.deg2rad(float(yaw_deg)))
        rendered = memory.render(preview_pose, segment_intrinsics, render_width, render_height)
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
    return {
        "rgb": panorama_rgb,
        "opacity": panorama_opacity,
    }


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


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _flatten_last_update(last_update: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(last_update, dict):
        return {}
    keys = (
        "backend",
        "render_backend",
        "fallback_reason",
        "sh_degree",
        "use_oriented_splats",
        "normal_scale_ratio",
        "quat_valid_ratio",
        "sh_coeff_dim",
        "memory_bytes_estimate",
        "added_points",
        "dropped_points",
        "total_points",
    )
    return {key: _jsonable(last_update[key]) for key in keys if key in last_update}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app = create_app()
    print(json.dumps({"gsplat_service": "starting", "host": args.host, "port": args.port}, sort_keys=True))
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=False)


if __name__ == "__main__":
    main()
