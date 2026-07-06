# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch

from habitat_baselines.common.tensor_dict import TensorDict


def safe_batch_obs(
    observations: List[Dict[str, Any]],
    device: Optional[torch.device] = None,
) -> TensorDict:
    """Batch env observations without habitat_baselines' pinned-memory cache.

    The default cache can leave some sensors as NumPy arrays (notably frontier_sensor)
    and then fail on `.to(device)` during eval.
    """
    if len(observations) == 0:
        raise ValueError("Cannot batch empty observations")

    keys = list(observations[0].keys())
    batched: Dict[str, torch.Tensor] = {}
    _float_keys = {"depth", "compass", "gps", "heading", "frontier_sensor"}

    for key in keys:
        arrays = []
        for obs in observations:
            value = obs[key]
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            value = np.asarray(value)
            if key in _float_keys or value.dtype.kind == "f":
                value = np.ascontiguousarray(value, dtype=np.float32)
            else:
                value = np.ascontiguousarray(value)
            arrays.append(value)

        stacked = np.stack(arrays, axis=0) if len(arrays) > 1 else np.expand_dims(arrays[0], 0)
        tensor = torch.as_tensor(stacked)
        if device is not None:
            tensor = tensor.to(device, non_blocking=True)
        batched[key] = tensor

    return TensorDict(batched)
