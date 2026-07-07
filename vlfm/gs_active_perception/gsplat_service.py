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
        self.preview_yaw_offsets_deg = (-60.0, 0.0, 60.0)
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
        )
        self.render_width = int(self.config.get("render_width", 120))
        self.render_height = int(self.config.get("render_height", 150))
        self.debug_render_width = int(self.config.get("debug_render_width", 320))
        self.debug_render_height = int(self.config.get("debug_render_height", 240))
        self.preview_yaw_offsets_deg = tuple(
            float(v) for v in self.config.get("preview_yaw_offsets_deg", [-60.0, 0.0, 60.0])
        )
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
        return {
            "ok": True,
            "step_id": step_id,
            "num_gaussians": self.memory.num_gaussians(),
            "last_update": _jsonable(update),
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

            preview_intrinsics = _scaled_intrinsics(intrinsics, self.preview_focal_scale)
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
