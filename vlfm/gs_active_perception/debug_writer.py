"""Debug output helpers for GS active perception."""

import json
from pathlib import Path
from typing import Any, Mapping, Optional

import cv2
import numpy as np
from omegaconf import OmegaConf


class DebugWriter:
    def __init__(self, debug: bool, debug_dir: str) -> None:
        self.debug = bool(debug)
        self.debug_dir = Path(debug_dir)

    def episode_dir(self, episode_id: Optional[str]) -> Path:
        episode = str(episode_id) if episode_id is not None else "unknown_episode"
        path = self.debug_dir / episode
        if self.debug:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def write_config(self, cfg: Any, episode_id: Optional[str] = None) -> None:
        if not self.debug:
            return
        path = self.episode_dir(episode_id) / "config_resolved.yaml"
        try:
            text = OmegaConf.to_yaml(cfg)
        except Exception:
            text = str(cfg)
        path.write_text(text, encoding="utf-8")

    def log_active_action(self, event: Mapping[str, Any], episode_id: Optional[str] = None) -> None:
        if not self.debug:
            return
        path = self.episode_dir(episode_id) / "active_actions.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_jsonable(event), sort_keys=True) + "\n")

    def log_gaussian_count(self, event: Mapping[str, Any], episode_id: Optional[str] = None) -> None:
        if not self.debug:
            return
        path = self.episode_dir(episode_id) / "gaussian_count.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_jsonable(event), sort_keys=True) + "\n")

    def log_failure(self, event: Mapping[str, Any], episode_id: Optional[str] = None) -> None:
        if not self.debug:
            return
        path = self.episode_dir(episode_id) / "failure_cases.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_jsonable(event), sort_keys=True) + "\n")

    def save_panorama(
        self,
        step_id: int,
        opacity_grid: np.ndarray,
        low_mask: np.ndarray,
        selected_yaw: Optional[float],
        selected_pitch: Optional[float],
        episode_id: Optional[str] = None,
    ) -> None:
        if not self.debug:
            return
        out = render_panorama_image(
            opacity_grid,
            low_mask,
            selected_yaw=selected_yaw,
            selected_pitch=selected_pitch,
            upscale=16,
        )
        cv2.imwrite(str(self.episode_dir(episode_id) / f"opacity_panorama_step_{step_id}.png"), out)
        cv2.imwrite(str(self.episode_dir(episode_id) / f"low_opacity_clusters_step_{step_id}.png"), out)


def render_gs_panel(
    preview_debug: Any,
    opacity_grid: np.ndarray,
    low_mask: np.ndarray,
    selected_yaw: Optional[float] = None,
    selected_pitch: Optional[float] = None,
    yaw_grid: Optional[np.ndarray] = None,
    pitch_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    if isinstance(preview_debug, list):
        top, middle = _render_preview_tiles(preview_debug)
    else:
        rgb = np.asarray(preview_debug["rgb"], dtype=np.float32)
        opacity = np.asarray(preview_debug.get("opacity"), dtype=np.float32) if "opacity" in preview_debug else None
        top = _preview_rgb_to_uint8(rgb, opacity)
        if opacity is None:
            middle = np.zeros((*top.shape[:2], 3), dtype=np.uint8)
        else:
            middle = cv2.resize(
                _grid_to_heatmap(opacity),
                (top.shape[1], top.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
    return np.concatenate([top, middle], axis=0)


def _render_preview_tiles(preview_renders: list[Mapping[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    rgb_tiles = [
        _preview_rgb_to_uint8(
            np.asarray(preview["rgb"], dtype=np.float32),
            np.asarray(preview.get("opacity"), dtype=np.float32) if "opacity" in preview else None,
        )
        for preview in preview_renders
    ]
    top = np.concatenate(rgb_tiles, axis=1)
    tile_width = rgb_tiles[0].shape[1]
    tile_height = rgb_tiles[0].shape[0]
    opacity_tiles = []
    for preview in preview_renders:
        opacity = np.asarray(preview.get("opacity"), dtype=np.float32) if "opacity" in preview else None
        if opacity is None:
            opacity_img = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
        else:
            opacity_img = cv2.resize(
                _grid_to_heatmap(opacity),
                (tile_width, tile_height),
                interpolation=cv2.INTER_NEAREST,
            )
        opacity_tiles.append(opacity_img)
    return top, np.concatenate(opacity_tiles, axis=1)


def render_panorama_image(
    opacity_grid: np.ndarray,
    low_mask: np.ndarray,
    selected_yaw: Optional[float] = None,
    selected_pitch: Optional[float] = None,
    yaw_grid: Optional[np.ndarray] = None,
    pitch_grid: Optional[np.ndarray] = None,
    upscale: int = 12,
) -> np.ndarray:
    image = _grid_to_heatmap(opacity_grid)
    display_selected_col = None
    if np.any(low_mask):
        overlay_mask = np.asarray(low_mask, dtype=bool)
        tinted = image.astype(np.float32)
        tinted[overlay_mask] = 0.55 * tinted[overlay_mask] + 0.45 * np.asarray([0.0, 0.0, 255.0], dtype=np.float32)
        image = tinted.clip(0.0, 255.0).astype(np.uint8)

    if selected_yaw is not None and selected_pitch is not None and yaw_grid is not None and pitch_grid is not None:
        target_dist = np.square(np.asarray(yaw_grid, dtype=np.float32) - float(selected_yaw)) + np.square(
            np.asarray(pitch_grid, dtype=np.float32) - float(selected_pitch)
        )
        row_idx, col_idx = np.unravel_index(int(np.argmin(target_dist)), target_dist.shape)
        display_selected_col = int(image.shape[1] - 1 - col_idx)

    image = np.ascontiguousarray(image[:, ::-1])

    if display_selected_col is not None:
        image = image.copy()
        cv2.circle(image, (display_selected_col, int(row_idx)), 1, (255, 255, 255), thickness=-1)

    if selected_yaw is not None and selected_pitch is not None:
        image = cv2.copyMakeBorder(image, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return cv2.resize(
        image,
        (max(1, image.shape[1] * int(upscale)), max(1, image.shape[0] * int(upscale))),
        interpolation=cv2.INTER_NEAREST,
    )


def _grid_to_heatmap(grid: np.ndarray) -> np.ndarray:
    values = np.asarray(grid, dtype=np.float32)
    if values.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    finite = np.isfinite(values)
    if not np.any(finite):
        return np.zeros((*values.shape, 3), dtype=np.uint8)
    valid_values = values[finite]
    lo = float(np.min(valid_values))
    hi = float(np.max(valid_values))
    if hi - lo < 1e-6:
        scaled = np.zeros_like(values, dtype=np.float32)
    else:
        scaled = (values - lo) / (hi - lo)
    scaled = np.clip(scaled, 0.0, 1.0)
    gray = (scaled * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)


def _float_rgb_to_uint8(image: np.ndarray) -> np.ndarray:
    rgb = np.asarray(image, dtype=np.float32)
    if rgb.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected RGB image with shape (H, W, 3)")
    finite = np.isfinite(rgb)
    if not np.any(finite):
        return np.zeros(rgb.shape, dtype=np.uint8)
    clipped = np.nan_to_num(rgb.clip(0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
    return (clipped * 255.0).round().astype(np.uint8)


def _preview_rgb_to_uint8(image: np.ndarray, opacity: Optional[np.ndarray]) -> np.ndarray:
    rgb = np.asarray(image, dtype=np.float32)
    if rgb.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    clipped = _auto_expose_preview_rgb(rgb, opacity)

    if opacity is None:
        return _float_rgb_to_uint8(clipped)

    alpha = np.asarray(opacity, dtype=np.float32)
    if alpha.ndim != 2:
        alpha = np.squeeze(alpha)
    alpha = np.nan_to_num(alpha.clip(0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
    alpha = np.maximum(alpha, 0.12)[..., None]

    bg = np.full_like(clipped, 0.18, dtype=np.float32)
    composed = clipped * alpha + bg * (1.0 - alpha)
    return _float_rgb_to_uint8(composed)


def _auto_expose_preview_rgb(image: np.ndarray, opacity: Optional[np.ndarray]) -> np.ndarray:
    rgb = np.nan_to_num(np.asarray(image, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    rgb = rgb.clip(0.0, 1.0)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return rgb

    mask = np.isfinite(rgb).all(axis=2)
    if opacity is not None:
        alpha = np.asarray(opacity, dtype=np.float32)
        if alpha.ndim != 2:
            alpha = np.squeeze(alpha)
        if alpha.shape == rgb.shape[:2]:
            mask &= np.nan_to_num(alpha, nan=0.0) > 0.05
    if not np.any(mask):
        return rgb

    luminance = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    visible_luma = luminance[mask]
    if visible_luma.size == 0:
        return rgb
    p98 = float(np.percentile(visible_luma, 98.0))
    if not np.isfinite(p98) or p98 <= 1e-6:
        return rgb

    exposure = 1.0
    if p98 > 0.82:
        exposure = 0.74 / p98
    elif p98 < 0.24:
        exposure = min(1.8, 0.36 / p98)
    if abs(exposure - 1.0) < 1e-3:
        return rgb
    return (rgb * float(exposure)).clip(0.0, 1.0)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value
