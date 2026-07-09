"""RGB history buffer for multi-frame semantic verification."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np


@dataclass
class RGBFrameRecord:
    step_id: int
    rgb: np.ndarray
    robot_xy: np.ndarray
    crop: Optional[np.ndarray] = None
    detector_confidence: float = 0.0


class RGBHistoryBuffer:
    """Keeps recent RGB frames / detection crops for delayed semantic checks."""

    def __init__(self, maxlen: int = 12) -> None:
        self._frames: Deque[RGBFrameRecord] = deque(maxlen=maxlen)

    def reset(self) -> None:
        self._frames.clear()

    def push(
        self,
        *,
        step_id: int,
        rgb: np.ndarray,
        robot_xy: np.ndarray,
        crop: Optional[np.ndarray] = None,
        detector_confidence: float = 0.0,
    ) -> None:
        self._frames.append(
            RGBFrameRecord(
                step_id=step_id,
                rgb=np.ascontiguousarray(rgb),
                robot_xy=np.asarray(robot_xy, dtype=np.float64).copy(),
                crop=None if crop is None else np.ascontiguousarray(crop),
                detector_confidence=float(detector_confidence),
            )
        )

    def __len__(self) -> int:
        return len(self._frames)

    def latest(self) -> Optional[RGBFrameRecord]:
        return self._frames[-1] if self._frames else None

    def recent_crops(self, n: int = 3) -> List[np.ndarray]:
        crops: List[np.ndarray] = []
        for rec in reversed(self._frames):
            img = rec.crop if rec.crop is not None else rec.rgb
            if img is None or img.size == 0:
                continue
            crops.append(img)
            if len(crops) >= n:
                break
        return list(reversed(crops))

    def recent_records(self, n: int = 5) -> List[RGBFrameRecord]:
        return list(self._frames)[-n:]


def crop_from_bbox(
    rgb: np.ndarray,
    bbox_xyxy: np.ndarray,
    *,
    pad_ratio: float = 0.15,
    min_size: int = 64,
) -> np.ndarray:
    """Crop RGB with padding around an xyxy bbox (pixel coords)."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy[:4]]
    bw = max(x1 - x0, 1.0)
    bh = max(y1 - y0, 1.0)
    pad_x = bw * pad_ratio
    pad_y = bh * pad_ratio
    xa = int(max(0, np.floor(x0 - pad_x)))
    ya = int(max(0, np.floor(y0 - pad_y)))
    xb = int(min(w, np.ceil(x1 + pad_x)))
    yb = int(min(h, np.ceil(y1 + pad_y)))
    if xb - xa < min_size:
        cx = (xa + xb) // 2
        xa = max(0, cx - min_size // 2)
        xb = min(w, xa + min_size)
    if yb - ya < min_size:
        cy = (ya + yb) // 2
        ya = max(0, cy - min_size // 2)
        yb = min(h, ya + min_size)
    crop = rgb[ya:yb, xa:xb]
    if crop.size == 0:
        return rgb
    return crop


def center_crop(rgb: np.ndarray, frac: float = 0.6) -> np.ndarray:
    h, w = rgb.shape[:2]
    ch, cw = int(h * frac), int(w * frac)
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    return rgb[y0 : y0 + ch, x0 : x0 + cw]
