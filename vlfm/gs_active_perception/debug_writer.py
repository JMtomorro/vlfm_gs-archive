"""Debug output helpers for GS active perception."""

from pathlib import Path
from typing import Any, Mapping, Optional
import json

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
        image = _grid_to_heatmap(opacity_grid)
        if np.any(low_mask):
            image[np.asarray(low_mask, dtype=bool)] = [0, 0, 255]
        if selected_yaw is not None and selected_pitch is not None:
            # The separate cluster visualization carries exact axes; this mark is a
            # compact smoke-test visual cue.
            image = cv2.copyMakeBorder(image, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        out = cv2.resize(image, (max(1, image.shape[1] * 16), max(1, image.shape[0] * 16)), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(self.episode_dir(episode_id) / f"opacity_panorama_step_{step_id}.png"), out)
        cv2.imwrite(str(self.episode_dir(episode_id) / f"low_opacity_clusters_step_{step_id}.png"), out)


def _grid_to_heatmap(grid: np.ndarray) -> np.ndarray:
    values = np.asarray(grid, dtype=np.float32)
    if values.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    scaled = np.clip(values, 0.0, 1.0)
    gray = (scaled * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)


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
