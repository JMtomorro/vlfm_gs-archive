"""HTTP client for the out-of-process gsplat active perception service."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from typing import Any, Dict, Optional
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError

import numpy as np

from vlfm.gs_active_perception.gaussian_memory import CameraIntrinsics
from vlfm.gs_active_perception.opacity_panorama import OpacityPanoramaResult


@dataclass
class RemoteGSQueryResult:
    metadata: Dict[str, Any]
    panorama: Optional[OpacityPanoramaResult]
    front_render: Optional[Dict[str, np.ndarray]]
    previews: list[Dict[str, np.ndarray]]
    preview_panorama: Optional[Dict[str, np.ndarray]]


class GSRemoteClient:
    def __init__(self, base_url: str, timeout_sec: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)

    def health(self) -> Dict[str, Any]:
        return self._post_json("/health", {})

    def reset(self, config: Dict[str, Any]) -> Dict[str, Any]:
        return self._post_json("/reset", {"config": config})

    def update(self, frame: Dict[str, Any], step_id: int) -> Dict[str, Any]:
        arrays = _frame_arrays(frame, step_id, include_rgbd=True)
        response = self._post_npz("/update", arrays)
        return dict(response.metadata)

    def query(self, frame: Dict[str, Any], step_id: int, include_debug_images: bool = True) -> RemoteGSQueryResult:
        arrays = _frame_arrays(frame, step_id, include_rgbd=False)
        arrays["include_debug_images"] = np.asarray([bool(include_debug_images)], dtype=np.bool_)
        response = self._post_npz("/query", arrays)
        arrays_out = response.arrays
        metadata = dict(response.metadata)

        panorama = None
        if {"opacity_grid", "low_opacity_mask", "yaw_grid", "pitch_grid"}.issubset(arrays_out):
            panorama = OpacityPanoramaResult(
                opacity_grid=arrays_out["opacity_grid"].astype(np.float32),
                low_opacity_mask=arrays_out["low_opacity_mask"].astype(bool),
                yaw_grid=arrays_out["yaw_grid"].astype(np.float32),
                pitch_grid=arrays_out["pitch_grid"].astype(np.float32),
                metadata={
                    key.removeprefix("panorama_meta_"): value
                    for key, value in arrays_out.items()
                    if key.startswith("panorama_meta_")
                },
            )

        front_render = None
        if {"front_rgb", "front_depth", "front_opacity"}.issubset(arrays_out):
            front_render = {
                "rgb": arrays_out["front_rgb"].astype(np.float32),
                "depth": arrays_out["front_depth"].astype(np.float32),
                "opacity": arrays_out["front_opacity"].astype(np.float32),
            }

        previews = []
        preview_count = int(metadata.get("preview_count", 0) or 0)
        for idx in range(preview_count):
            rgb_key = f"preview_rgb_{idx}"
            if rgb_key in arrays_out:
                preview = {"rgb": arrays_out[rgb_key].astype(np.float32)}
                opacity_key = f"preview_opacity_{idx}"
                if opacity_key in arrays_out:
                    preview["opacity"] = arrays_out[opacity_key].astype(np.float32)
                previews.append(preview)

        preview_panorama = None
        if {"preview_panorama_rgb", "preview_panorama_opacity"}.issubset(arrays_out):
            preview_panorama = {
                "rgb": arrays_out["preview_panorama_rgb"].astype(np.float32),
                "opacity": arrays_out["preview_panorama_opacity"].astype(np.float32),
            }

        return RemoteGSQueryResult(
            metadata=metadata,
            panorama=panorama,
            front_render=front_render,
            previews=previews,
            preview_panorama=preview_panorama,
        )

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urlrequest.Request(
            self.base_url + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"GS service JSON request failed at {path}: {exc}") from exc

    def _post_npz(self, path: str, arrays: Dict[str, np.ndarray]) -> "_RemoteNPZResponse":
        body = _pack_npz(arrays)
        req = urlrequest.Request(
            self.base_url + path,
            data=body,
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(req, timeout=self.timeout_sec) as resp:
                return _unpack_npz(resp.read())
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            raise RuntimeError(f"GS service NPZ request failed at {path}: {exc}") from exc


@dataclass
class _RemoteNPZResponse:
    metadata: Dict[str, Any]
    arrays: Dict[str, np.ndarray]


def _frame_arrays(frame: Dict[str, Any], step_id: int, include_rgbd: bool) -> Dict[str, np.ndarray]:
    intrinsics: CameraIntrinsics = frame["intrinsics"]
    arrays = {
        "step_id": np.asarray([int(step_id)], dtype=np.int64),
        "pose": np.asarray(frame["pose"], dtype=np.float32),
        "intrinsics": np.asarray(
            [
                float(intrinsics.fx),
                float(intrinsics.fy),
                float(intrinsics.min_depth),
                float(intrinsics.max_depth),
            ],
            dtype=np.float32,
        ),
    }
    if include_rgbd:
        arrays["rgb"] = np.ascontiguousarray(frame["rgb"])
        arrays["depth"] = np.ascontiguousarray(frame["depth"], dtype=np.float32)
    return arrays


def _pack_npz(arrays: Dict[str, np.ndarray], metadata: Optional[Dict[str, Any]] = None) -> bytes:
    bio = BytesIO()
    payload = {key: np.asarray(value) for key, value in arrays.items()}
    payload["metadata_json"] = np.asarray(json.dumps(metadata or {}), dtype=np.str_)
    np.savez(bio, **payload)
    return bio.getvalue()


def _unpack_npz(data: bytes) -> _RemoteNPZResponse:
    with np.load(BytesIO(data), allow_pickle=False) as npz:
        metadata: Dict[str, Any] = {}
        arrays: Dict[str, np.ndarray] = {}
        for key in npz.files:
            value = npz[key]
            if key == "metadata_json":
                metadata = json.loads(str(value.item()))
            else:
                arrays[key] = value.copy()
    return _RemoteNPZResponse(metadata=metadata, arrays=arrays)
