from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from .feature_extractor import FEATURE_NAMES

SEQUENCE_FEATURE_NAMES = [
    "detector_confidence",
    "mask_area_ratio",
    "depth_valid_ratio",
    "point_count",
    "camera_distance",
    "centroid_x",
    "centroid_y",
    "extent_x",
    "extent_y",
    "extent_z",
    "camera_yaw",
]


def prefix_row_key(row: Mapping[str, Any]) -> tuple[str, str, str, int]:
    return (
        str(row.get("scene_id", "")),
        str(row.get("episode_id", "")),
        str(row.get("track_id", "")),
        int(row.get("prefix_observation_count", 0)),
    )


def extract_sequence_step_vector(
    row: Mapping[str, Any],
    feature_names: Sequence[str] | None = None,
) -> np.ndarray:
    names = list(feature_names or SEQUENCE_FEATURE_NAMES)
    return np.asarray(
        [float(row.get(f"recent0_{name}", 0.0) or 0.0) for name in names],
        dtype=np.float32,
    )


def build_prefix_sequence_tensors(
    rows: Sequence[Mapping[str, Any]],
    *,
    summary_feature_names: Sequence[str] | None = None,
    sequence_feature_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    summary_names = list(summary_feature_names or FEATURE_NAMES)
    sequence_names = list(sequence_feature_names or SEQUENCE_FEATURE_NAMES)

    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row.get("scene_id", "")),
                str(row.get("episode_id", "")),
                str(row.get("track_id", "")),
            )
        ].append(row)

    sequence_map: dict[tuple[str, str, str, int], np.ndarray] = {}
    max_length = 1
    for items in grouped.values():
        items = sorted(items, key=lambda item: int(item.get("prefix_observation_count", 0)))
        history: list[np.ndarray] = []
        for item in items:
            history.append(extract_sequence_step_vector(item, sequence_names))
            key = prefix_row_key(item)
            sequence = np.stack(history, axis=0).astype(np.float32)
            sequence_map[key] = sequence
            max_length = max(max_length, int(sequence.shape[0]))

    summary_matrix = np.zeros((len(rows), len(summary_names)), dtype=np.float32)
    sequence_tensor = np.zeros((len(rows), max_length, len(sequence_names)), dtype=np.float32)
    sequence_lengths = np.zeros((len(rows),), dtype=np.int64)
    for idx, row in enumerate(rows):
        summary_matrix[idx, :] = np.asarray(
            [float(row.get(name, 0.0) or 0.0) for name in summary_names],
            dtype=np.float32,
        )
        sequence = sequence_map[prefix_row_key(row)]
        sequence_tensor[idx, : sequence.shape[0], :] = sequence
        sequence_lengths[idx] = int(sequence.shape[0])
    return summary_matrix, sequence_tensor, sequence_lengths


def compute_sequence_normalization(
    sequence_tensor: np.ndarray,
    sequence_lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    valid_steps: list[np.ndarray] = []
    for idx, length in enumerate(sequence_lengths.tolist()):
        if int(length) <= 0:
            continue
        valid_steps.append(sequence_tensor[idx, : int(length), :])
    if not valid_steps:
        raise ValueError("Cannot normalize empty sequence tensor")
    stacked = np.concatenate(valid_steps, axis=0)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std = np.where(np.abs(std) < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_sequence_normalization(
    sequence_tensor: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    return ((sequence_tensor - mean.reshape(1, 1, -1)) / std.reshape(1, 1, -1)).astype(np.float32)


try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover - exercised only when torch missing
    torch = None
    nn = None


if nn is not None:

    class CandidateSequenceGRU(nn.Module):
        def __init__(
            self,
            sequence_input_dim: int,
            summary_input_dim: int,
            *,
            hidden_dim: int = 64,
            mlp_hidden_dim: int = 64,
            output_dim: int = 3,
            auxiliary_outcome_head: bool = False,
        ) -> None:
            super().__init__()
            self.auxiliary_outcome_head = bool(auxiliary_outcome_head)
            self.gru = nn.GRU(
                input_size=sequence_input_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim + summary_input_dim, mlp_hidden_dim),
                nn.ReLU(),
                nn.Linear(mlp_hidden_dim, output_dim),
            )
            self.aux_head = (
                nn.Sequential(
                    nn.Linear(hidden_dim + summary_input_dim, mlp_hidden_dim),
                    nn.ReLU(),
                    nn.Linear(mlp_hidden_dim, 1),
                )
                if self.auxiliary_outcome_head
                else None
            )

        def encode(
            self,
            sequence_x: torch.Tensor,
            sequence_lengths: torch.Tensor,
            summary_x: torch.Tensor,
        ) -> torch.Tensor:
            packed = nn.utils.rnn.pack_padded_sequence(
                sequence_x,
                sequence_lengths.detach().cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            _, hidden = self.gru(packed)
            last_hidden = hidden[-1]
            return torch.cat([last_hidden, summary_x], dim=-1)

        def forward(
            self,
            sequence_x: torch.Tensor,
            sequence_lengths: torch.Tensor,
            summary_x: torch.Tensor,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            fused = self.encode(sequence_x, sequence_lengths, summary_x)
            main_logits = self.head(fused)
            if self.aux_head is None:
                return main_logits
            aux_logits = self.aux_head(fused).squeeze(-1)
            return main_logits, aux_logits

else:

    class CandidateSequenceGRU:  # pragma: no cover - exercised only when torch missing
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("torch is required for CandidateSequenceGRU")
