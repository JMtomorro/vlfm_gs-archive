# Copyright (c) 2023 Boston Dynamics AI Institute LLC. All rights reserved.

import torch


def torch_load(path: str, **kwargs):
    """Load checkpoints saved with torch.save; compatible with PyTorch 1.x and 2.6+."""
    try:
        return torch.load(path, weights_only=False, **kwargs)
    except TypeError:
        return torch.load(path, **kwargs)
